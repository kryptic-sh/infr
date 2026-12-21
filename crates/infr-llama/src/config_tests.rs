use super::*;

use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};

/// A dense four-key fixture of `arch` with `meta` added, parsed.
fn rope_fixture(tag: &str, arch: &str, meta: Vec<(String, Meta)>) -> Result<Config> {
    let mut model = arch_fixture(
        arch,
        &[
            ("block_count", 1),
            ("embedding_length", 8),
            ("attention.head_count", 2),
            ("feed_forward_length", 16),
        ],
    );
    model.meta.extend(meta);
    config_from_fixture(tag, &model)
}

fn refusal(result: Result<Config>) -> String {
    match result {
        Ok(_) => panic!("the file loaded"),
        Err(err) => err.to_string(),
    }
}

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

/// A gemma3 file declaring `linear` 8 loads and divides the angles of its global layers alone:
/// every sliding-window layer gets no divisor (llama.cpp's `get_rope_freq_scale`), and a file
/// that declares none, `none`, or a unit factor has no divisor anywhere.
#[test]
fn gemma3_linear_scaling_divides_the_global_layers_alone() {
    let gemma3 = |tag: &str, meta: Vec<(String, Meta)>| {
        let mut model = arch_fixture(
            "gemma3",
            &[
                ("block_count", 6),
                ("embedding_length", 8),
                ("attention.head_count", 2),
                ("feed_forward_length", 16),
                ("attention.sliding_window", 4),
                ("attention.sliding_window_pattern", 3),
            ],
        );
        model.meta.extend(meta);
        config_from_fixture(tag, &model).unwrap_or_else(|e| panic!("{tag}: {e}"))
    };
    let scaling = |ty: Option<&str>, factor: f32| {
        let mut meta = vec![("gemma3.rope.scaling.factor".to_string(), Meta::F32(factor))];
        meta.extend(ty.map(|t| ("gemma3.rope.scaling.type".to_string(), Meta::Str(t.into()))));
        meta
    };
    for (tag, ty) in [("g3-linear", Some("linear")), ("g3-bare", None)] {
        let cfg = gemma3(tag, scaling(ty, 8.0));
        assert_eq!(cfg.rope_linear_factor, 8.0, "{tag}");
        assert_eq!(
            cfg.linear_rope_divisors(),
            Some(vec![8.0; cfg.rope_dim / 2])
        );
        let scaled: Vec<bool> = (0..6).map(|l| cfg.layer_linear_rope(l)).collect();
        assert_eq!(scaled, [false, false, true, false, false, true], "{tag}");
        assert!(
            !cfg.rope_scaling_yarn && cfg.yarn_score_gain() == 1.0,
            "linear has no magnitude"
        );
    }
    for (tag, ty, factor) in [
        ("g3-none", Some("none"), 8.0),
        ("g3-unit", Some("linear"), 1.0),
        ("g3-zero", Some("linear"), 0.0),
    ] {
        let cfg = gemma3(tag, scaling(ty, factor));
        assert!(cfg.linear_rope_divisors().is_none(), "{tag}");
        assert!((0..6).all(|l| !cfg.layer_linear_rope(l)), "{tag}");
    }
    let mut ext = scaling(Some("linear"), 8.0);
    ext.push((
        "gemma3.rope.scaling.yarn_ext_factor".to_string(),
        Meta::F32(1.0),
    ));
    let why = refusal(rope_fixture("g3-linear-ext", "gemma3", ext));
    assert!(why.contains("yarn_ext_factor = 1"), "{why:?}");
    let mut attn = scaling(Some("linear"), 8.0);
    attn.push((
        "gemma3.rope.scaling.yarn_attn_factor".to_string(),
        Meta::F32(1.25),
    ));
    let why = refusal(rope_fixture("g3-linear-attn", "gemma3", attn));
    assert!(why.contains("yarn_attn_factor = 1.25"), "{why:?}");
    let mut unit = scaling(Some("linear"), 8.0);
    unit.push((
        "gemma3.rope.scaling.yarn_attn_factor".to_string(),
        Meta::F32(1.0),
    ));
    rope_fixture("g3-linear-attn-1", "gemma3", unit).expect("a unit yarn_attn_factor loads");
}

/// A qwen3 file declaring YaRN loads, and its knobs are read the way `load_hparams` and
/// `llama-context.cpp` read them: the original context from its key (else `context_length`),
/// the ramp corners and `ext_factor` from theirs (else llama.cpp's defaults), the factor from
/// `rope.scaling.factor`.
#[test]
fn a_qwen3_file_declaring_yarn_loads_with_llama_cpps_knobs() {
    let yarn = |extra: Vec<(&str, Meta)>| {
        let mut meta = vec![
            (
                "qwen3.rope.scaling.type".to_string(),
                Meta::Str("yarn".into()),
            ),
            ("qwen3.rope.scaling.factor".to_string(), Meta::F32(4.0)),
            ("qwen3.context_length".to_string(), Meta::U32(40960)),
        ];
        meta.extend(extra.into_iter().map(|(k, v)| (format!("qwen3.{k}"), v)));
        meta
    };
    let cfg = rope_fixture("yarn-default", "qwen3", yarn(vec![])).expect("qwen3 YaRN loads");
    assert!(cfg.rope_scaling_yarn);
    assert_eq!(cfg.rope_scaling_factor, 4.0);
    assert_eq!(
        cfg.rope_scaling_orig_ctx, 40960,
        "the trained context, when none is given"
    );
    assert_eq!((cfg.rope_attn_factor, cfg.rope_yarn_ext_factor), (1.0, 1.0));
    assert_eq!(
        (cfg.rope_yarn_beta_fast, cfg.rope_yarn_beta_slow),
        (32.0, 1.0)
    );
    assert_eq!(
        cfg.yarn_rope_divisors().expect("divisors").len(),
        cfg.rope_dim / 2
    );

    let cfg = rope_fixture(
        "yarn-set",
        "qwen3",
        yarn(vec![
            ("rope.scaling.original_context_length", Meta::U32(8192)),
            ("rope.scaling.yarn_beta_fast", Meta::F32(16.0)),
            ("rope.scaling.yarn_beta_slow", Meta::F32(2.0)),
            ("rope.scaling.yarn_ext_factor", Meta::F32(0.5)),
            ("rope.scaling.attn_factor", Meta::F32(1.25)),
        ]),
    )
    .expect("qwen3 YaRN with every knob loads");
    assert_eq!(cfg.rope_scaling_orig_ctx, 8192);
    assert_eq!(
        (cfg.rope_yarn_beta_fast, cfg.rope_yarn_beta_slow),
        (16.0, 2.0)
    );
    assert_eq!(
        (cfg.rope_yarn_ext_factor, cfg.rope_attn_factor),
        (0.5, 1.25)
    );

    // A negative `ext_factor` is llama.cpp's "not set".
    let cfg = rope_fixture(
        "yarn-ext-unset",
        "qwen3",
        yarn(vec![("rope.scaling.yarn_ext_factor", Meta::F32(-1.0))]),
    )
    .expect("loads");
    assert_eq!(cfg.rope_yarn_ext_factor, 1.0);
}

/// qwen2 applies YaRN on the same path as qwen3; an arch that does not is refused, and so is
/// a rope that covers less than the head, where the score cannot carry the magnitude.
#[test]
fn yarn_applies_on_the_qwen_archs_and_needs_a_rope_over_the_whole_head() {
    for arch in ["qwen2", "qwen3"] {
        let meta = vec![
            (
                format!("{arch}.rope.scaling.type"),
                Meta::Str("yarn".into()),
            ),
            (format!("{arch}.rope.scaling.factor"), Meta::F32(4.0)),
        ];
        let cfg = rope_fixture(&format!("yarn-{arch}"), arch, meta)
            .unwrap_or_else(|e| panic!("{arch}: {e}"));
        assert!(cfg.yarn_rope_divisors().is_some(), "{arch}");
        assert!(cfg.yarn_score_gain() > 1.0, "{arch}");
    }
    let narrow = vec![
        (
            "qwen3.rope.scaling.type".to_string(),
            Meta::Str("yarn".into()),
        ),
        ("qwen3.rope.scaling.factor".to_string(), Meta::F32(4.0)),
        ("qwen3.rope.dimension_count".to_string(), Meta::U32(2)),
    ];
    let why = refusal(rope_fixture("yarn-narrow", "qwen3", narrow));
    assert!(why.contains("rope of 2 dims over heads of 4"), "{why:?}");
}

/// A YaRN file's `rope.scaling.attn_factor` is applied (in the magnitude), while without YaRN
/// it is still refused; a YaRN file of factor 1 and attn_factor 1 is plain RoPE.
#[test]
fn yarn_takes_the_attn_factor_the_plain_rope_refuses() {
    let meta = |attn: f32| {
        vec![
            (
                "qwen3.rope.scaling.type".to_string(),
                Meta::Str("yarn".into()),
            ),
            ("qwen3.rope.scaling.factor".to_string(), Meta::F32(4.0)),
            (
                "qwen3.rope.scaling.attn_factor".to_string(),
                Meta::F32(attn),
            ),
        ]
    };
    let cfg = rope_fixture("yarn-af", "qwen3", meta(1.25)).expect("YaRN applies it");
    assert_eq!(cfg.rope_attn_factor, 1.25);
    let plain = vec![
        (
            "qwen3.rope.scaling.type".to_string(),
            Meta::Str("yarn".into()),
        ),
        ("qwen3.rope.scaling.factor".to_string(), Meta::F32(1.0)),
    ];
    let cfg = rope_fixture("yarn-unit", "qwen3", plain).expect("loads");
    assert!(!cfg.rope_scaling_yarn && cfg.yarn_rope_divisors().is_none());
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

/// The real qwen35 sections put every pair in the first three interleaved M-RoPE streams; a
/// fourth-stream section, or sections out of proportion, leave a pair unrotated.
#[test]
fn imrope_sections_that_leave_a_pair_unrotated_are_found() {
    assert_eq!(imrope_unrotated_pair([11, 11, 10, 0], 32), None);
    assert_eq!(imrope_unrotated_pair([12, 10, 10, 0], 32), Some(31));
    assert_eq!(imrope_unrotated_pair([11, 11, 9, 1], 32), Some(29));
    assert_eq!(imrope_unrotated_pair([0, 0, 0, 0], 32), Some(0));
}

/// The qwen35 refusal through a parse: the real sections load, the two other shapes do not.
#[test]
fn qwen35_rope_sections_with_an_unrotated_pair_are_refused() {
    let with = |tag: &str, sections: Vec<u32>| {
        let mut keys = QWEN35_BASE_KEYS.to_vec();
        keys.retain(|(k, _)| *k != "embedding_length" && *k != "attention.head_count");
        keys.extend([
            ("embedding_length", 128),
            ("attention.head_count", 2),
            ("ssm.conv_kernel", 4),
            ("rope.dimension_count", 64),
        ]);
        let mut model = arch_fixture("qwen35", &keys);
        set_meta(&mut model, "qwen35.rope.dimension_sections", Some(sections));
        config_from_fixture(tag, &model)
    };
    with("rope-q35-real", vec![11, 11, 10, 0]).expect("[11, 11, 10, 0] rotates every pair");
    for (tag, sections, pair) in [
        ("rope-q35-prop", vec![12, 10, 10, 0], 31),
        ("rope-q35-fourth", vec![11, 11, 9, 1], 29),
    ] {
        let why = refusal(with(tag, sections));
        assert!(
            why.contains(&format!("rotary pair {pair} of 32")),
            "{why:?}"
        );
    }
}

/// Replace (or, with `None`, remove) one metadata key of a fixture.
fn set_meta(model: &mut SyntheticModel, key: &str, value: Option<Vec<u32>>) {
    model.meta.retain(|(k, _)| k != key);
    model
        .meta
        .extend(value.map(|v| (key.to_string(), Meta::U32Arr(v))));
}

/// `rope.dimension_sections` is required on qwen35 and holds integers, as llama.cpp's
/// `get_key_or_arr(…, 4, true)` reads it: a missing key, a non-integer entry and a length
/// other than four are refused; one INT32 stands for all four, and a UINT32 scalar is
/// refused, as llama.cpp's scalar read throws on it.
#[test]
fn qwen35_rope_sections_are_read_as_llama_cpp_reads_them() {
    let mut keys = QWEN35_BASE_KEYS.to_vec();
    keys.push(("ssm.conv_kernel", 4));
    let key = "qwen35.rope.dimension_sections";
    let mut model = arch_fixture("qwen35", &keys);
    config_from_fixture("rope-q35-fixture", &model).expect("the fixture's sections load");

    set_meta(&mut model, key, None);
    let why = refusal(config_from_fixture("rope-q35-missing", &model));
    assert!(
        why.contains("qwen35.rope.dimension_sections is missing"),
        "{why:?}"
    );

    model.meta.push((
        key.to_string(),
        Meta::StrArr(vec!["1".into(), "1".into(), "0".into(), "0".into()]),
    ));
    let why = refusal(config_from_fixture("rope-q35-str", &model));
    assert!(
        why.contains("qwen35.rope.dimension_sections[0] = ") && why.contains("not an integer"),
        "{why:?}"
    );

    set_meta(&mut model, key, Some(vec![1, 1, 0]));
    let why = refusal(config_from_fixture("rope-q35-len", &model));
    assert!(why.contains("has 3 entries, not 4"), "{why:?}");

    model.meta.retain(|(k, _)| k != key);
    model.meta.push((key.to_string(), Meta::U32(1)));
    let why = refusal(config_from_fixture("rope-q35-u32", &model));
    assert!(why.contains("neither an integer nor an array"), "{why:?}");

    model.meta.retain(|(k, _)| k != key);
    model.meta.push((key.to_string(), Meta::I32(1)));
    let cfg = config_from_fixture("rope-q35-scalar", &model).expect("one INT32 for all four");
    assert_eq!(cfg.rope_sections, [1, 1, 1, 1]);
}

/// A section outside `0..=i32::MAX` (llama.cpp holds them as `int`) is refused, so the
/// M-RoPE check's arithmetic never sees one; `i32::MAX` itself is read and checked without
/// overflowing.
#[test]
fn rope_sections_outside_the_int32_range_are_refused() {
    let key = "qwen35.rope.dimension_sections";
    let arr = |v: [u64; 4]| MetaValue::Arr(v.map(MetaValue::U64).to_vec());
    let big = i32::MAX as u64;
    for bad in [
        [u64::MAX, 0, 0, 0],
        [big + 1, 0, 0, 0],
        [0, 0, 0, u32::MAX as u64],
    ] {
        let err = rope_sections_from(key, Some(&arr(bad))).expect_err("out of range");
        assert!(
            err.to_string().contains("not an integer in 0..=i32::MAX"),
            "{err}"
        );
    }
    let err = rope_sections_from(key, Some(&MetaValue::I64(big as i64 + 1))).unwrap_err();
    assert!(
        err.to_string().contains("not an integer in 0..=i32::MAX"),
        "{err}"
    );
    let max = rope_sections_from(key, Some(&arr([big; 4]))).expect("i32::MAX is in range");
    assert_eq!(max, [i32::MAX as u32; 4]);
    assert_eq!(imrope_unrotated_pair(max, 32), None);
    assert_eq!(
        imrope_unrotated_pair([i32::MAX as u32, 0, 0, 0], 32),
        Some(1)
    );
}

/// deepseek2 takes its factor where llama.cpp does: `rope.scale_linear` when
/// `rope.scaling.factor` is absent, and zero as no scaling.
#[test]
fn deepseek2_reads_the_rope_factor_where_llama_cpp_does() {
    let parse = |tag: &str, factor: (&str, f32)| {
        let mut model = deepseek2_fixture(DEEPSEEK2_BASE_KEYS);
        model.meta.extend([
            (
                "deepseek2.rope.scaling.type".to_string(),
                Meta::Str("yarn".into()),
            ),
            (format!("deepseek2.{}", factor.0), Meta::F32(factor.1)),
        ]);
        config_from_fixture(tag, &model).expect("a yarn deepseek2 file loads")
    };
    let cfg = parse("rope-ds2-old-key", ("rope.scale_linear", 40.0));
    assert_eq!(cfg.rope_scaling_factor, 40.0);
    let cfg = parse("rope-ds2-zero", ("rope.scaling.factor", 0.0));
    assert_eq!(cfg.rope_scaling_factor, 1.0);
}

/// deepseek2 applies `yarn` and nothing else: a `linear` factor is refused there.
#[test]
fn deepseek2_refuses_a_rope_scaling_other_than_yarn() {
    let mut model = deepseek2_fixture(DEEPSEEK2_BASE_KEYS);
    model.meta.extend([
        (
            "deepseek2.rope.scaling.type".to_string(),
            Meta::Str("linear".into()),
        ),
        ("deepseek2.rope.scaling.factor".to_string(), Meta::F32(4.0)),
    ]);
    let why = refusal(config_from_fixture("rope-ds2-linear", &model));
    assert!(
        why.contains("deepseek2") && why.contains("\"linear\" with factor 4"),
        "{why:?}"
    );
}

/// Minimal `deepseek2` GGUF carrying exactly `keys` (each prefixed with `deepseek2.`) plus a
/// single dummy tensor — enough for `Config::from_gguf` to reach the MLA and MoE parses.
fn deepseek2_fixture(keys: &[(&str, u32)]) -> SyntheticModel {
    arch_fixture("deepseek2", keys)
}

/// Minimal `arch` GGUF carrying exactly `keys` (each prefixed with `{arch}.`) plus a single
/// dummy tensor.
fn arch_fixture(arch: &str, keys: &[(&str, u32)]) -> SyntheticModel {
    let mut meta = vec![("general.architecture".to_string(), Meta::Str(arch.into()))];
    meta.extend(
        keys.iter()
            .map(|(key, value)| (format!("{arch}.{key}"), Meta::U32(*value))),
    );
    if arch == crate::arch::QWEN35 || arch == crate::arch::QWEN35_MOE {
        // The sections llama.cpp requires, rotating every pair of the rope dimension.
        let key = |k: &str| keys.iter().find(|(name, _)| *name == k).map(|&(_, v)| v);
        let rope_dim = key("rope.dimension_count").unwrap_or_else(|| {
            let heads = key("attention.head_count").unwrap_or(1).max(1);
            key("embedding_length").unwrap_or(0) / heads
        });
        meta.push((
            format!("{arch}.rope.dimension_sections"),
            Meta::U32Arr(qwen35_text_sections(rope_dim as usize / 2).to_vec()),
        ));
    }
    SyntheticModel {
        meta,
        tensors: vec![dummy_embd()],
    }
}

/// The one tensor every fixture carries: a zero `token_embd.weight`.
fn dummy_embd() -> TensorSpec {
    TensorSpec::new("token_embd.weight", vec![8, 1], Fill::Exact(vec![0.0; 8]))
}

/// Write a fixture to a uniquely-named temp file, parse it, and clean up.
fn config_from_fixture(name: &str, model: &SyntheticModel) -> Result<Config> {
    let tmp = TempGguf::write(name, model);
    let gguf = Gguf::open(tmp.path()).expect("open GGUF fixture");
    Config::from_gguf(&gguf)
}

fn gemma4_zero_kv_heads_fixture() -> SyntheticModel {
    let mut model = arch_fixture(
        "gemma4",
        &[
            ("block_count", 1),
            ("embedding_length", 8),
            ("attention.head_count", 8),
            ("feed_forward_length", 16),
        ],
    );
    model.meta.push((
        "gemma4.attention.head_count_kv".to_string(),
        Meta::U32Arr(vec![0]),
    ));
    model
}

/// `trained_context` reads the same `<arch>.context_length` `Config::n_ctx_train` does, with
/// the same 8192 default when the file names none.
#[test]
fn trained_context_is_the_files_context_length() {
    let keys = |ctx: Option<u32>| {
        let mut k = vec![
            ("block_count", 1),
            ("embedding_length", 8),
            ("attention.head_count", 2),
            ("feed_forward_length", 16),
        ];
        k.extend(ctx.map(|c| ("context_length", c)));
        k
    };
    for (name, ctx, want) in [("tc-named", Some(40960), 40960), ("tc-absent", None, 8192)] {
        let model = arch_fixture("llama", &keys(ctx));
        let tmp = TempGguf::write(name, &model);
        assert_eq!(trained_context(tmp.path()).unwrap(), want, "{name}");
        let cfg = config_from_fixture(name, &model).expect("fixture parses");
        assert_eq!(cfg.n_ctx_train, want, "{name}: Config agrees");
    }
}

#[test]
fn model_dimensions_must_be_positive() {
    assert!(positive_model_dimension("test.head_count", 0).is_err());
    assert_eq!(positive_model_dimension("test.head_count", 1).unwrap(), 1);
}

#[test]
fn gemma4_array_kv_heads_must_be_positive() {
    let tmp = TempGguf::write("gemma4-zero-kv-heads", &gemma4_zero_kv_heads_fixture());
    let gguf = Gguf::open(tmp.path()).expect("open GGUF fixture");
    drop(tmp);

    let Err(err) = Config::from_gguf(&gguf) else {
        panic!("zero KV heads must fail");
    };
    assert_eq!(
        err.to_string(),
        "gemma4.attention.head_count_kv[0] must be positive"
    );
}

/// A deepseek2 GGUF that parses, with V2-Lite's real MLA geometry. `block_count` is 27 — the
/// depth llama.cpp's heuristic reads as "lite" — while the fixture carries no
/// `blk.0.attn_q.weight`, so `is_lite` must stay false.
const DEEPSEEK2_BASE_KEYS: &[(&str, u32)] = &[
    ("attention.kv_lora_rank", 512),
    ("attention.key_length_mla", 192),
    ("attention.value_length_mla", 128),
    ("rope.dimension_count", 64),
    ("block_count", 27),
    ("embedding_length", 2048),
    ("attention.head_count", 16),
    ("feed_forward_length", 10944),
    ("expert_count", 64),
    ("expert_used_count", 6),
];

fn deepseek2_keys_with(extra: &[(&str, u32)]) -> Vec<(&'static str, u32)> {
    let mut keys = DEEPSEEK2_BASE_KEYS.to_vec();
    for (key, value) in extra {
        match keys.iter_mut().find(|(k, _)| k == key) {
            Some(slot) => slot.1 = *value,
            None => panic!("{key} is not a base key; add it to DEEPSEEK2_BASE_KEYS"),
        }
    }
    keys
}

/// B40: the MLA head dims come from the reference's derivation — `key_length_mla` minus the
/// rope width for the NOPE dim, `value_length_mla` verbatim for V.
#[test]
fn deepseek2_mla_head_dims_match_reference() {
    let cfg = config_from_fixture("ds2-mla-dims", &deepseek2_fixture(DEEPSEEK2_BASE_KEYS))
        .expect("base deepseek2 fixture must parse");
    assert_eq!(cfg.head_k_mla, 192 - 64, "qk_nope = key_length_mla - n_rot");
    assert_eq!(cfg.v_head_dim, 128, "v_head_dim = value_length_mla");
    assert!(!cfg.is_lite, "27 layers alone must not imply lite");
}

#[test]
fn deepseek2_missing_key_length_mla_is_refused() {
    let keys: Vec<_> = DEEPSEEK2_BASE_KEYS
        .iter()
        .filter(|(k, _)| *k != "attention.key_length_mla")
        .copied()
        .collect();
    let Err(err) = config_from_fixture("ds2-no-klen", &deepseek2_fixture(&keys)) else {
        panic!("a deepseek2 GGUF without key_length_mla must fail");
    };
    assert_eq!(
        err.to_string(),
        "deepseek2.attention.key_length_mla missing: deepseek2 MLA head dims cannot be derived"
    );
}

#[test]
fn deepseek2_missing_value_length_mla_is_refused() {
    let keys: Vec<_> = DEEPSEEK2_BASE_KEYS
        .iter()
        .filter(|(k, _)| *k != "attention.value_length_mla")
        .copied()
        .collect();
    let Err(err) = config_from_fixture("ds2-no-vlen", &deepseek2_fixture(&keys)) else {
        panic!("a deepseek2 GGUF without value_length_mla must fail");
    };
    assert_eq!(
        err.to_string(),
        "deepseek2.attention.value_length_mla missing: deepseek2 MLA head dims cannot be derived"
    );
}

/// Mirrors `GGML_ASSERT(n_embd_head_qk_nope >= 1)`: an all-rotary key width leaves no NOPE
/// dim, which the old code clamped to 1 and ran anyway.
#[test]
fn deepseek2_zero_qk_nope_is_refused() {
    let keys = deepseek2_keys_with(&[("attention.key_length_mla", 64)]);
    let Err(err) = config_from_fixture("ds2-zero-nope", &deepseek2_fixture(&keys)) else {
        panic!("key_length_mla == rope.dimension_count must fail");
    };
    assert_eq!(
        err.to_string(),
        "deepseek2 MLA: attention.key_length_mla (64) must exceed rope.dimension_count (64)"
    );
}

#[test]
fn deepseek2_zero_v_head_dim_is_refused() {
    let keys = deepseek2_keys_with(&[("attention.value_length_mla", 0)]);
    let Err(err) = config_from_fixture("ds2-zero-vhd", &deepseek2_fixture(&keys)) else {
        panic!("value_length_mla == 0 must fail");
    };
    assert_eq!(
        err.to_string(),
        "deepseek2 MLA: attention.value_length_mla must be positive"
    );
}

/// B44: gating 3 is softmax-over-selected-weights, which infr has no `MoeGating` for — it
/// must refuse rather than quietly route as plain softmax. 0 (key absent) stays softmax.
#[test]
fn deepseek2_unsupported_expert_gating_func_is_refused() {
    let mut keys = DEEPSEEK2_BASE_KEYS.to_vec();
    keys.push(("expert_gating_func", 3));
    let Err(err) = config_from_fixture("ds2-gating3", &deepseek2_fixture(&keys)) else {
        panic!("expert_gating_func = 3 must fail");
    };
    assert_eq!(
        err.to_string(),
        "deepseek2.expert_gating_func = 3 is not supported"
    );

    let cfg = config_from_fixture("ds2-gating0", &deepseek2_fixture(DEEPSEEK2_BASE_KEYS))
        .expect("absent expert_gating_func must still parse");
    assert_eq!(
        cfg.moe.expect("deepseek2 fixture has experts").gating,
        infr_core::graph::MoeGating::Softmax,
    );
}

/// `deepseek2.cpp::load_arch_hparams` fills an absent `expert_gating_func` with SIGMOID for
/// GLM 4.7 Lite's shape ([`GLM47_LITE_N_LAYER`] trunk layers and a [`GLM47_LITE_N_VOCAB`]
/// vocabulary, its size taken from `{arch}.vocab_size` or else the token list), with softmax
/// for every other shape; a key that is present is used as written.
#[test]
fn deepseek2_absent_gating_follows_the_reference_rule() {
    use infr_core::graph::MoeGating;
    // `vocab` holds `{arch}.vocab_size` (a `U32`) and/or the token list (a `StrArr`).
    let gating = |tag: &str, block_count: u32, vocab: &[Meta], func: Option<u32>| {
        let mut keys = deepseek2_keys_with(&[("block_count", block_count)]);
        if let Some(f) = func {
            keys.push(("expert_gating_func", f));
        }
        let mut model = deepseek2_fixture(&keys);
        for v in vocab {
            let key = match v {
                Meta::U32(_) => "deepseek2.vocab_size",
                _ => "tokenizer.ggml.tokens",
            };
            model.meta.push((key.into(), v.clone()));
        }
        config_from_fixture(tag, &model)
            .unwrap_or_else(|e| panic!("{tag}: {e:#}"))
            .moe
            .expect("deepseek2 fixture has experts")
            .gating
    };
    let tokens = |n: usize| Meta::StrArr((0..n).map(|i| format!("t{i}")).collect());
    let glm = [Meta::U32(154_880)];
    assert_eq!(gating("ds2-glm47", 47, &glm, None), MoeGating::Sigmoid);
    assert_eq!(gating("ds2-glm48", 48, &glm, None), MoeGating::Sigmoid);
    assert_eq!(
        gating("ds2-glm-tokens", 47, &[tokens(154_880)], None),
        MoeGating::Sigmoid
    );
    // `vocab_size` wins over the token list when both are there and disagree.
    assert_eq!(
        gating(
            "ds2-size-wins",
            47,
            &[Meta::U32(154_880), tokens(1000)],
            None
        ),
        MoeGating::Sigmoid
    );
    assert_eq!(
        gating(
            "ds2-size-wins-not",
            47,
            &[Meta::U32(1000), tokens(154_880)],
            None
        ),
        MoeGating::Softmax
    );
    // Any other shape, or no vocabulary size at all, stays softmax.
    assert_eq!(gating("ds2-46", 46, &glm, None), MoeGating::Softmax);
    assert_eq!(
        gating("ds2-vocab", 47, &[Meta::U32(154_881)], None),
        MoeGating::Softmax
    );
    assert_eq!(
        gating("ds2-tokens", 48, &[tokens(1000)], None),
        MoeGating::Softmax
    );
    assert_eq!(gating("ds2-novocab", 47, &[], None), MoeGating::Softmax);
    // The key wins when it is there.
    assert_eq!(
        gating("ds2-glm-key1", 47, &glm, Some(1)),
        MoeGating::Softmax
    );
    assert_eq!(gating("ds2-key2", 27, &[], Some(2)), MoeGating::Sigmoid);
}

/// An explicit `expert_gating_func = 0` names no gating function. `deepseek32.cpp` keeps it
/// and llama.cpp's `build_moe_ffn` then aborts, so the file is refused at load. (`deepseek4`
/// refuses every value but sqrt-softplus: `synthetic_deepseek4_requires_sqrt_softplus_gating`.)
#[test]
fn explicit_zero_gating_is_refused_where_the_reference_cannot_run_it() {
    let keys = deepseek2_keys_with(&[]);
    let mut ds32 = keys.clone();
    ds32.extend([
        ("expert_gating_func", 0),
        ("attention.q_lora_rank", 1536),
        ("attention.indexer.head_count", 64),
        ("attention.indexer.key_length", 128),
        ("attention.indexer.top_k", 2048),
    ]);
    let Err(err) = config_from_fixture("ds32-gating0", &arch_fixture("deepseek32", &ds32)) else {
        panic!("deepseek32 with expert_gating_func = 0 must fail");
    };
    assert_eq!(
        err.to_string(),
        "deepseek32.expert_gating_func = 0 names no gating function (llama.cpp aborts on it)"
    );
}

/// The YaRN knobs: `rope.scaling.attn_factor` is read, while the ramp corners stay at
/// llama.cpp's `llama_hparams` defaults even when the file declares others, because
/// `deepseek2.cpp` and `deepseek32.cpp` never read `rope.scaling.yarn_beta_fast` / `_slow`.
#[test]
fn deepseek2_yarn_knobs_match_the_reference() {
    let cfg = config_from_fixture("ds2-yarn-default", &deepseek2_fixture(DEEPSEEK2_BASE_KEYS))
        .expect("base deepseek2 fixture must parse");
    assert_eq!(cfg.rope_attn_factor, 1.0);
    assert_eq!(cfg.rope_yarn_beta_fast, 32.0);
    assert_eq!(cfg.rope_yarn_beta_slow, 1.0);

    let mut keys = DEEPSEEK2_BASE_KEYS.to_vec();
    keys.push(("rope.scaling.yarn_beta_fast", 16));
    keys.push(("rope.scaling.yarn_beta_slow", 2));
    for arch in ["deepseek2", "deepseek32"] {
        let mut arch_keys = keys.clone();
        if arch == "deepseek32" {
            // deepseek32 requires the keys deepseek2 tolerates the absence of.
            arch_keys.extend([
                ("expert_gating_func", 2),
                ("attention.q_lora_rank", 1536),
                ("attention.indexer.head_count", 64),
                ("attention.indexer.key_length", 128),
                ("attention.indexer.top_k", 2048),
            ]);
        }
        let cfg = config_from_fixture(&format!("{arch}-yarn-set"), &arch_fixture(arch, &arch_keys))
            .unwrap_or_else(|e| panic!("{arch} fixture with YaRN betas must parse: {e:#}"));
        assert_eq!(cfg.rope_yarn_beta_fast, 32.0, "{arch}");
        assert_eq!(cfg.rope_yarn_beta_slow, 1.0, "{arch}");
    }

    // A non-unit `rope.scaling.attn_factor` scales the rotary halves of Q and K
    // (`deepseek2_mla_rope_magnitude_matches_the_reference`).
    keys.push(("rope.scaling.attn_factor", 3));
    let cfg = config_from_fixture("ds2-yarn-af3", &deepseek2_fixture(&keys))
        .expect("rope.scaling.attn_factor = 3 must parse");
    assert_eq!(cfg.rope_attn_factor, 3.0);
    assert_eq!(cfg.mla_rope_magnitude(), 3.0);
}

/// ggml's rope multiplies MLA's `q_pe`/`k_pe` by llama.cpp's `attn_factor_org`, which reaches
/// only the rotary half of the score; the runner applies it (`Config::mla_rope_magnitude`).
/// Every DeepSeek conversion writes `yarn_log_multiplier` with YaRN, which makes it exactly 1
/// on the `deepseek2` string; YaRN WITHOUT the multiplier leaves `1 + 0.1·ln(factor)`.
#[test]
fn deepseek2_mla_rope_magnitude_matches_the_reference() {
    let yarn = |tag: &str, log_mul: Option<f32>| {
        let mut keys = DEEPSEEK2_BASE_KEYS.to_vec();
        keys.push(("rope.scaling.factor", 40));
        keys.push(("rope.scaling.original_context_length", 4096));
        let mut m = deepseek2_fixture(&keys);
        m.meta.push((
            "deepseek2.rope.scaling.type".into(),
            Meta::Str("yarn".into()),
        ));
        if let Some(v) = log_mul {
            m.meta.push((
                "deepseek2.rope.scaling.yarn_log_multiplier".into(),
                Meta::F32(v),
            ));
        }
        config_from_fixture(tag, &m)
    };
    // V2-Lite's own metadata (`0.1 * mscale_all_dim`, mscale_all_dim 0.707).
    let cfg = yarn("ds2-yarn-v2lite", Some(0.0707)).expect("V2-Lite's YaRN must parse");
    assert!(cfg.rope_scaling_yarn && cfg.rope_yarn_log_mul != 0.0);
    assert_eq!(cfg.mla_rope_magnitude(), 1.0);
    let cfg = yarn("ds2-yarn-nolm", None).expect("YaRN without yarn_log_multiplier must parse");
    assert_eq!(
        cfg.mla_rope_magnitude(),
        1.0 + 0.1 * infr_core::math::ln(40.0)
    );

    // The runner applies `m²`: a finite magnitude whose square overflows f32 is refused.
    let mut m = deepseek2_fixture(DEEPSEEK2_BASE_KEYS);
    m.meta
        .push(("deepseek2.rope.scaling.attn_factor".into(), Meta::F32(1e20)));
    let Err(err) = config_from_fixture("ds2-af-square-overflows", &m) else {
        panic!("rope.scaling.attn_factor = 1e20 must fail: its square is not finite");
    };
    assert!(
        err.to_string()
            .starts_with("deepseek2 MLA rope: ggml_rope_ext would scale the rotary halves"),
        "{err}"
    );

    assert_eq!(mla_rope_mscale(false, true, 40.0, 0.707, 1.0), 1.0);
    assert_eq!(
        mla_rope_mscale(false, true, 1.0, 0.0, 1.0),
        1.0,
        "no stretch, no magnitude"
    );
    assert_eq!(mla_rope_mscale(false, false, 40.0, 0.0, 2.0), 2.0);
}

/// `llama-context.cpp`'s YaRN attention factor is keyed on the arch string: its
/// `mscale = mscale_all_dims` special case is `LLM_ARCH_DEEPSEEK2`'s alone, so a `deepseek32`
/// file with a multiplier other than 1 keeps the ratio `get_mscale(f, 1) / get_mscale(f, m)`,
/// in the rope magnitude and in the score scale both. The expected values are that formula in
/// f64; V3.2's own multiplier (1) and the no-stretch case agree with `deepseek2` exactly.
#[test]
fn yarn_mscale_ratio_follows_the_reference_arch_rule() {
    let get_mscale = |f: f64, m: f64| {
        if f <= 1.0 {
            1.0
        } else {
            0.1 * m * f.ln() + 1.0
        }
    };
    let want = get_mscale(40.0, 1.0) / get_mscale(40.0, 0.707);
    let got = yarn_mscale_ratio(true, 40.0, 0.707);
    assert!(
        ((f64::from(got) - want) / want).abs() < 1e-6,
        "deepseek32 at 0.707: {got} against {want}"
    );
    assert!(want > 1.08, "the ratio must be one a test can see: {want}");
    assert_eq!(
        mla_rope_mscale(true, true, 40.0, 0.707, 2.0),
        got * 2.0,
        "the magnitude is the ratio times rope.scaling.attn_factor"
    );

    assert_eq!(yarn_mscale_ratio(false, 40.0, 0.707), 1.0, "deepseek2");
    for deepseek32 in [false, true] {
        assert_eq!(yarn_mscale_ratio(deepseek32, 40.0, 1.0), 1.0, "V3.2's 1");
        assert_eq!(yarn_mscale_ratio(deepseek32, 1.0, 0.707), 1.0, "no stretch");
    }
}

/// deepseek2's `attention.temperature_scale` (Mistral-Large-3) scales Q from
/// `attention.temperature_length` on, which the runner applies, so the context is not capped.
/// A zero scale is the reference's "off", and a scale with no length is refused by name
/// (llama.cpp asserts it).
#[test]
fn deepseek2_attention_temperature_is_read() {
    let with = |extra: &[(&'static str, u32)]| {
        let mut keys = DEEPSEEK2_BASE_KEYS.to_vec();
        keys.extend_from_slice(extra);
        keys
    };
    let off = |cfg: &Config| {
        assert_eq!(cfg.faithful_ctx_limit(), None);
        assert_eq!((cfg.attn_temp_scale, cfg.attn_temp_floor_scale), (0.0, 0));
    };
    let cfg = config_from_fixture("ds2-temp-none", &deepseek2_fixture(&with(&[])))
        .expect("base deepseek2 fixture must parse");
    off(&cfg);

    let cfg = config_from_fixture(
        "ds2-temp-off",
        &deepseek2_fixture(&with(&[("attention.temperature_scale", 0)])),
    )
    .expect("a zero temperature scale must parse");
    off(&cfg);

    let len = 4096;
    let cfg = config_from_fixture(
        "ds2-temp-on",
        &deepseek2_fixture(&with(&[
            ("attention.temperature_scale", 3),
            ("attention.temperature_length", len),
        ])),
    )
    .expect("a temperature with its length must parse");
    assert_eq!(cfg.faithful_ctx_limit(), None, "the temperature is applied");
    assert_eq!((cfg.attn_temp_scale, cfg.attn_temp_floor_scale), (3.0, len));

    let Err(err) = config_from_fixture(
        "ds2-temp-nolen",
        &deepseek2_fixture(&with(&[("attention.temperature_scale", 1)])),
    ) else {
        panic!("a temperature scale without its length must fail");
    };
    assert_eq!(
        err.to_string(),
        "deepseek2.attention.temperature_scale = 1 needs a positive \
         deepseek2.attention.temperature_length (the position the attention temperature \
         starts from); the file has none"
    );
}

/// llama4 shares DeepSeek's reading of `expert_weights_scale`: an explicit 0 is unscaled.
#[test]
fn llama4_zero_expert_weights_scale_is_unscaled() {
    let keys = |scale: u32| {
        [
            ("block_count", 1),
            ("embedding_length", 8),
            ("attention.head_count", 2),
            ("feed_forward_length", 16),
            ("expert_count", 4),
            ("expert_used_count", 1),
            ("expert_weights_scale", scale),
        ]
    };
    let scale = |name: &str, s: u32| {
        config_from_fixture(name, &arch_fixture("llama4", &keys(s)))
            .expect("llama4 fixture must parse")
            .moe
            .expect("llama4 fixture has experts")
            .scale
    };
    assert_eq!(scale("l4-scale-zero", 0), 1.0);
    assert_eq!(scale("l4-scale-two", 2), 2.0);
}

/// llama4's chunked attention and NoPE temperature are unimplemented, so its faithful context
/// stops one position short of where the temperature first leaves 1; an explicit
/// `sliding_window = 0` (the reference's all-rope branch, which has neither) and every other
/// arch have no cap. `n_ctx_train` stays the file's `context_length` throughout — sessions
/// apply the cap (`llama4_session_ctx_resolves_to_the_cap`).
#[test]
fn llama4_context_stops_before_the_attention_chunk() {
    let keys = |sliding: Option<u32>| {
        let mut k = vec![
            ("block_count", 1),
            ("embedding_length", 8),
            ("attention.head_count", 2),
            ("feed_forward_length", 16),
            ("expert_count", 4),
            ("expert_used_count", 1),
            ("context_length", 10_485_760),
        ];
        k.extend(sliding.map(|w| ("attention.sliding_window", w)));
        k
    };
    // The temperature `log(floor((p + 1) / chunk) + 1) * 0.1 + 1` (llama-graph.cpp's
    // `llm_graph_input_attn_temp`) at the last position the capped context reaches, and at
    // the next one.
    let temp = |p: usize| ((((p + 1) / LLAMA4_ATTN_CHUNK) as f64 + 1.0).ln() * 0.1) + 1.0;
    let cfg = config_from_fixture("l4-ctx", &arch_fixture("llama4", &keys(None)))
        .expect("llama4 fixture must parse");
    let limit = cfg.faithful_ctx_limit().expect("chunked llama4 is capped");
    assert_eq!(cfg.n_ctx_train, 10_485_760);
    assert_eq!(
        temp(limit - 1),
        1.0,
        "the last position kept must be untouched"
    );
    assert!(
        temp(limit) > 1.0,
        "the first position cut must be one that differs"
    );

    let cfg = config_from_fixture("l4-ctx-8192", &arch_fixture("llama4", &keys(Some(8192))))
        .expect("llama4 fixture must parse");
    assert_eq!(
        cfg.faithful_ctx_limit(),
        Some(limit),
        "a non-zero window is the chunked branch too"
    );

    let cfg = config_from_fixture("l4-ctx-norope", &arch_fixture("llama4", &keys(Some(0))))
        .expect("llama4 fixture must parse");
    assert_eq!(cfg.faithful_ctx_limit(), None);
    assert_eq!(cfg.n_ctx_train, 10_485_760);

    let cfg = config_from_fixture("llama-ctx", &arch_fixture("llama", &keys(None)[..4]))
        .expect("llama fixture must parse");
    assert_eq!(cfg.faithful_ctx_limit(), None);
}

/// smollm3 takes its NoPE step from the arch (the reference hardcodes it; the file carries no
/// key), so layers 3, 7, … skip rope; that is ALL it takes from llama4's iRoPE — no context
/// cap, no L2-norm, no MoE interleave. The llama arch it otherwise matches ropes every layer.
#[test]
fn smollm3_skips_rope_on_every_fourth_layer() {
    let keys = [
        ("block_count", 8),
        ("embedding_length", 8),
        ("attention.head_count", 2),
        ("feed_forward_length", 16),
    ];
    let cfg = config_from_fixture("smollm3-nope", &arch_fixture("smollm3", &keys))
        .expect("smollm3 fixture must parse");
    assert_eq!(cfg.no_rope_step, SMOLLM3_NO_ROPE_STEP);
    let nope: Vec<usize> = (0..cfg.n_layer).filter(|&l| cfg.is_nope_layer(l)).collect();
    assert_eq!(nope, [3, 7]);
    assert!(!cfg.llama4 && !cfg.kq_l2norm && !cfg.qk_norm);
    assert_eq!(cfg.moe_interleave_step, 0);
    assert_eq!(cfg.faithful_ctx_limit(), None);

    let cfg = config_from_fixture("smollm3-llama", &arch_fixture("llama", &keys))
        .expect("llama fixture must parse");
    assert_eq!(cfg.no_rope_step, 0);
    assert!((0..cfg.n_layer).all(|l| !cfg.is_nope_layer(l)));
}

/// The `ernie4_5-moe` keys of a six-layer fixture: two leading dense layers and an interleave
/// step of 2, so the reference's rule (`il >= lead && (il + 1) % step == 0`) makes layers 3
/// and 5 MoE, where the dense lead alone would give 2–5 and the step alone 1, 3, 5.
const ERNIE_MOE_KEYS: &[(&str, u32)] = &[
    ("block_count", 6),
    ("embedding_length", 8),
    ("attention.head_count", 2),
    ("attention.head_count_kv", 1),
    ("feed_forward_length", 16),
    ("expert_count", 4),
    ("expert_used_count", 2),
    ("expert_feed_forward_length", 8),
    ("expert_shared_feed_forward_length", 8),
    ("leading_dense_block_count", 2),
    ("interleave_moe_layer_step", 2),
];
const ERNIE_MOE_LAYERS: [usize; 2] = [3, 5];

/// The tensor names an `ernie4_5-moe` file with `ERNIE_MOE_KEYS` carries when `moe_layers` are
/// its MoE layers: attention and norms everywhere, the dense trio elsewhere, and the router,
/// expert banks and shared expert on the MoE layers. Listed here rather than derived from the
/// code under test, so the fixture says what the file looks like independently of it.
fn ernie_moe_tensor_names(moe_layers: &[usize]) -> Vec<String> {
    let mut names = vec!["output_norm.weight".to_string()];
    for l in 0..6 {
        let mut layer = vec![
            "attn_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "ffn_norm.weight",
        ];
        if moe_layers.contains(&l) {
            layer.extend([
                "ffn_gate_inp.weight",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
                "ffn_gate_shexp.weight",
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
            ]);
        } else {
            layer.extend(["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"]);
        }
        names.extend(layer.into_iter().map(|n| format!("blk.{l}.{n}")));
    }
    names
}

/// An `ernie4_5-moe` fixture with `keys` and exactly the tensors `names` (plus the dummy
/// embedding every fixture carries). Shapes are placeholders: the parse reads names only.
fn ernie_moe_fixture(keys: &[(&str, u32)], names: &[String]) -> SyntheticModel {
    let mut m = arch_fixture("ernie4_5-moe", keys);
    m.tensors.extend(
        names
            .iter()
            .map(|n| TensorSpec::new(n.clone(), vec![8], Fill::Exact(vec![0.0; 8]))),
    );
    m
}

/// ernie4_5-moe's layer kinds need BOTH of the reference's conditions, and its router is the
/// softmax / renormalized / unscaled one with an optional bias and an ungated shared expert.
#[test]
fn ernie4_5_moe_layer_kind_needs_lead_and_step() {
    let names = ernie_moe_tensor_names(&ERNIE_MOE_LAYERS);
    let cfg = config_from_fixture("ernie-moe", &ernie_moe_fixture(ERNIE_MOE_KEYS, &names))
        .expect("ernie4_5-moe fixture must parse");
    let moe: Vec<usize> = (0..cfg.n_layer).filter(|&l| cfg.is_moe_layer(l)).collect();
    assert_eq!(moe, ERNIE_MOE_LAYERS);
    let mc = cfg.moe.expect("ernie4_5-moe is MoE");
    assert_eq!(mc.gating, infr_core::graph::MoeGating::Softmax);
    assert!(mc.norm_w && !mc.weight_before);
    assert_eq!((mc.scale, mc.n_ff_exp), (1.0, 8));
    assert_eq!((mc.n_expert_groups, mc.n_expert_groups_used), (0, 0));
    assert_eq!((cfg.shexp_ff, cfg.shexp_gated), (8, false));
    assert!(cfg.optional_router_bias);
    assert!(!cfg.deepseek && !cfg.deepseek2 && !cfg.llama4 && !cfg.qk_norm);
    assert!(!cfg.permute_qk_neox && !cfg.qkv_bias);
}

/// Every tensor the layout needs is required and anything else is refused, each by name; the
/// router bias is optional per MoE layer and refused on a dense one.
#[test]
fn ernie4_5_moe_tensors_are_checked_by_name() {
    let names = ernie_moe_tensor_names(&ERNIE_MOE_LAYERS);
    let parse = |tag: &str, names: &[String]| {
        config_from_fixture(tag, &ernie_moe_fixture(ERNIE_MOE_KEYS, names))
    };
    let refused = |tag: &str, names: &[String]| match parse(tag, names) {
        Ok(_) => panic!("{tag}: must be refused"),
        Err(e) => e.to_string(),
    };

    let mut with_bias = names.clone();
    with_bias.push("blk.3.exp_probs_b.bias".into());
    parse("ernie-moe-bias", &with_bias).expect("a router bias on a MoE layer is optional");

    let missing: Vec<String> = names
        .iter()
        .filter(|n| *n != "blk.5.ffn_up_shexp.weight")
        .cloned()
        .collect();
    let err = refused("ernie-moe-missing", &missing);
    assert_eq!(err, "ernie4_5-moe: blk.5.ffn_up_shexp.weight is missing");

    for extra in [
        "blk.2.exp_probs_b.bias",          // a bias on a dense layer
        "blk.1.ffn_gate_inp.weight",       // a router on the step but inside the dense lead
        "blk.4.ffn_gate_inp.weight",       // a router past the dense lead but off the step
        "blk.3.ffn_gate_inp_shexp.weight", // a shared-expert gate this arch never reads
    ] {
        let mut more = names.clone();
        more.push(extra.into());
        let err = refused(&format!("ernie-moe-extra-{extra}"), &more);
        assert!(
            err.starts_with(&format!("ernie4_5-moe: {extra} is not a tensor")),
            "{err}"
        );
    }
}

/// The reference requires `interleave_moe_layer_step` (and asserts it positive) and sizes
/// every layer's experts from the first `expert_feed_forward_length` entry, so infr takes a
/// scalar or a uniform array and refuses the rest.
#[test]
fn ernie4_5_moe_refuses_what_the_reference_cannot_load() {
    let names = ernie_moe_tensor_names(&ERNIE_MOE_LAYERS);
    let keys_without = |drop: &str| -> Vec<(&str, u32)> {
        ERNIE_MOE_KEYS
            .iter()
            .copied()
            .filter(|(k, _)| *k != drop)
            .collect()
    };
    let parse = |tag: &str, m: &SyntheticModel| config_from_fixture(tag, m);

    let m = ernie_moe_fixture(&keys_without("interleave_moe_layer_step"), &names);
    let err = parse("ernie-moe-nostep", &m).expect_err("the step is required");
    assert_eq!(
        err.to_string(),
        "ernie4_5-moe.interleave_moe_layer_step missing"
    );

    let mut zero = keys_without("interleave_moe_layer_step");
    zero.push(("interleave_moe_layer_step", 0));
    let err = parse("ernie-moe-step0", &ernie_moe_fixture(&zero, &names))
        .expect_err("a zero step is refused");
    assert!(err.to_string().ends_with("must be positive"), "{err}");

    let with_widths = |widths: Vec<u32>| {
        let mut m = ernie_moe_fixture(&keys_without("expert_feed_forward_length"), &names);
        m.meta.push((
            "ernie4_5-moe.expert_feed_forward_length".into(),
            Meta::U32Arr(widths),
        ));
        m
    };
    let cfg = parse("ernie-moe-ffarr", &with_widths(vec![8; 6]))
        .expect("a uniform per-layer width parses");
    assert_eq!(cfg.moe.map(|m| m.n_ff_exp), Some(8));
    let err = parse(
        "ernie-moe-ffarr-mixed",
        &with_widths(vec![8, 8, 8, 8, 8, 16]),
    )
    .expect_err("differing per-layer widths are refused");
    assert!(
        err.to_string()
            .starts_with("ernie4_5-moe.expert_feed_forward_length = [8, 8, 8, 8, 8, 16]"),
        "{err}"
    );
}

/// `llama-model.cpp` reads `feed_forward_length` with `get_key_or_arr(.., n_layer_all)`, which
/// throws on an array of any other length than `block_count`, longer or shorter.
#[test]
fn a_per_layer_feed_forward_array_must_have_block_count_entries() {
    let parse = |tag: &str, widths: Vec<u32>| {
        let mut m = arch_fixture(
            "llama",
            &[
                ("block_count", 2),
                ("embedding_length", 8),
                ("attention.head_count", 2),
            ],
        );
        m.meta
            .push(("llama.feed_forward_length".into(), Meta::U32Arr(widths)));
        config_from_fixture(tag, &m)
    };
    let cfg = parse("ff-arr-exact", vec![16, 24]).expect("one width per layer parses");
    assert_eq!(cfg.n_ff_layers, vec![16, 24]);
    for (tag, widths) in [
        ("ff-arr-long", vec![16, 24, 32]),
        ("ff-arr-short", vec![16]),
    ] {
        let err = parse(tag, widths.clone()).expect_err("a wrong-length array is refused");
        assert_eq!(
            err.to_string(),
            format!(
                "llama.feed_forward_length has {} entries; block_count is 2",
                widths.len()
            )
        );
    }
}

/// ernie4_5 is the llama block parsed as written: the head width comes from
/// `attention.key_length` (wider than `n_embd / n_head` in the 0.3B file), Q/K stay in the
/// file's row order (its converter does not permute them and the reference ropes them NORM),
/// and none of the attention extras another arch hangs on this path is switched on.
#[test]
fn ernie4_5_parses_as_the_llama_block() {
    let keys = [
        ("block_count", 2),
        ("embedding_length", 8),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("attention.key_length", 8),
        ("attention.value_length", 8),
        ("feed_forward_length", 16),
    ];
    let cfg = config_from_fixture("ernie4_5", &arch_fixture("ernie4_5", &keys))
        .expect("ernie4_5 fixture must parse");
    assert_eq!(cfg.n_embd / cfg.n_head, 4);
    assert_eq!((cfg.head_dim, cfg.rope_dim), (8, 8));
    assert!(!cfg.permute_qk_neox && !cfg.qkv_bias && !cfg.qk_norm);
    assert!(!cfg.sub_norm && !cfg.llama4 && !cfg.kq_l2norm && !cfg.rope_freq_factors);
    assert!((0..cfg.n_layer).all(|l| !cfg.is_nope_layer(l)));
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

/// B133: llama.cpp defaults `expert_weights_scale` to 0 and skips the multiply for 0, so an
/// absent or zero key routes UNSCALED. Taking the raw 0 zeroed every routed expert.
#[test]
fn deepseek_absent_or_zero_expert_weights_scale_is_unscaled() {
    let scale = |name: &str, keys: &[(&str, u32)]| {
        config_from_fixture(name, &deepseek2_fixture(keys))
            .expect("deepseek2 fixture must parse")
            .moe
            .expect("deepseek2 fixture has experts")
            .scale
    };
    assert_eq!(scale("ds2-scale-absent", DEEPSEEK2_BASE_KEYS), 1.0);
    let mut keys = DEEPSEEK2_BASE_KEYS.to_vec();
    keys.push(("expert_weights_scale", 0));
    assert_eq!(scale("ds2-scale-zero", &keys), 1.0);
    keys.last_mut().unwrap().1 = 2;
    assert_eq!(scale("ds2-scale-two", &keys), 2.0);
}

/// The smallest dense qwen35 geometry `Config::from_gguf` accepts, minus `ssm.conv_kernel`.
const QWEN35_BASE_KEYS: &[(&str, u32)] = &[
    ("block_count", 1),
    ("embedding_length", 8),
    ("attention.head_count", 2),
    ("feed_forward_length", 16),
    ("ssm.state_size", 4),
    ("ssm.inner_size", 8),
    ("ssm.group_count", 1),
    ("ssm.time_step_rank", 2),
];

/// B133: the conv state keeps `ssm_d_conv - 1` past steps, so a zero kernel underflowed in
/// the seam instead of failing here.
#[test]
fn qwen35_zero_conv_kernel_is_refused() {
    let mut keys = QWEN35_BASE_KEYS.to_vec();
    keys.push(("ssm.conv_kernel", 4));
    let cfg = config_from_fixture("q35-conv4", &arch_fixture("qwen35", &keys))
        .expect("qwen35 fixture must parse");
    assert_eq!(cfg.ssm_d_conv, 4);

    keys.last_mut().unwrap().1 = 0;
    let Err(err) = config_from_fixture("q35-conv0", &arch_fixture("qwen35", &keys)) else {
        panic!("ssm.conv_kernel = 0 must fail");
    };
    assert_eq!(err.to_string(), "qwen35.ssm.conv_kernel must be positive");
}

/// qwen35's reference reads `attention.recurrent_layers` before `full_attention_interval`;
/// infr places layers by the interval alone, so the key is accepted only when it says the
/// same thing, and a different layout (or a wrong-length array) is refused by name.
#[test]
fn qwen35_recurrent_layers_must_match_the_interval() {
    let with = |tag: &str, layers: Meta| {
        let mut keys = QWEN35_BASE_KEYS.to_vec();
        keys.retain(|(k, _)| *k != "block_count");
        keys.push(("block_count", 4));
        keys.push(("ssm.conv_kernel", 4));
        keys.push(("full_attention_interval", 2));
        let mut m = arch_fixture("qwen35", &keys);
        m.meta
            .push(("qwen35.attention.recurrent_layers".into(), layers));
        config_from_fixture(tag, &m)
    };
    let cfg = with(
        "q35-recr-periodic",
        Meta::BoolArr(vec![true, false, true, false]),
    )
    .expect("the interval's own layout must parse");
    assert!(cfg.is_qwen35_attn_layer(1) && !cfg.is_qwen35_attn_layer(0));

    let Err(err) = with(
        "q35-recr-other",
        Meta::BoolArr(vec![true, true, false, false]),
    ) else {
        panic!("a non-periodic layout must be refused");
    };
    assert!(
        err.to_string().starts_with(
            "qwen35.attention.recurrent_layers marks block 1 recurrent but infr places"
        ),
        "{err}"
    );
    let Err(err) = with("q35-recr-short", Meta::BoolArr(vec![true, false])) else {
        panic!("a wrong-length array must be refused");
    };
    assert_eq!(
        err.to_string(),
        "qwen35.attention.recurrent_layers has 2 entries; block_count is 4"
    );
    // One scalar for every block: all-recurrent is not the interval's layout.
    assert!(with("q35-recr-scalar", Meta::Bool(true)).is_err());
}

/// A four-block qwen35 fixture with `full_attention_interval = 2` (blocks 1 and 3 attend, 0
/// and 2 are recurrent) and `head_count_kv` set to `kv`.
fn qwen35_kv_fixture(kv: Meta) -> SyntheticModel {
    let mut keys = QWEN35_BASE_KEYS.to_vec();
    keys.retain(|(k, _)| !matches!(*k, "block_count" | "attention.head_count"));
    keys.extend([
        ("block_count", 4),
        ("attention.head_count", 4),
        ("full_attention_interval", 2),
        ("ssm.conv_kernel", 4),
    ]);
    let mut model = arch_fixture("qwen35", &keys);
    model
        .meta
        .push(("qwen35.attention.head_count_kv".into(), kv));
    model
}

/// Some Qwen3.5 files write `head_count_kv` per block, 0 on the recurrent ones; the scalar
/// form stays accepted. A recurrent block's entry is never read, whatever it holds. That
/// array is something only infr accepts: the reference shapes every attention layer's K and V
/// by block 0's entry (`llm_graph_context`'s `n_head_kv`, read at layer 0), which is a
/// recurrent block's 0 in such a file.
#[test]
fn qwen35_kv_heads_read_the_attention_blocks() {
    let n_kv = |tag: &str, kv: Meta| {
        let cfg = config_from_fixture(tag, &qwen35_kv_fixture(kv)).unwrap();
        assert_eq!(cfg.n_head, 4);
        cfg.n_kv
    };
    assert_eq!(n_kv("q35-kv-arr", Meta::U32Arr(vec![0, 2, 0, 2])), 2);
    assert_eq!(n_kv("q35-kv-scalar", Meta::U32(2)), 2);
    assert_eq!(
        n_kv("q35-kv-recr", Meta::U32Arr(vec![7, 2, 4, 2])),
        2,
        "recurrent blocks' entries are not read"
    );
}

/// Every way a per-block `head_count_kv` can fail to give the one count infr builds every
/// attention layer with, refused by name.
#[test]
fn qwen35_kv_heads_refusals() {
    let err = |tag: &str, kv: Meta| {
        let Err(err) = config_from_fixture(tag, &qwen35_kv_fixture(kv)) else {
            panic!("{tag} must be refused");
        };
        err.to_string()
    };
    assert_eq!(
        err("q35-kv-short", Meta::U32Arr(vec![0, 2, 0])),
        "qwen35.attention.head_count_kv has 3 entries; block_count is 4"
    );
    assert_eq!(
        err("q35-kv-disagree", Meta::U32Arr(vec![0, 2, 0, 4])),
        "qwen35.attention.head_count_kv: attention layers with 2 and 4 KV heads are not \
         supported"
    );
    assert_eq!(
        err("q35-kv-zero", Meta::U32Arr(vec![0, 0, 0, 2])),
        "qwen35.attention.head_count_kv[1] must be positive"
    );
    assert_eq!(
        err("q35-kv-float", Meta::F32Arr(vec![0.0, 2.0, 0.0, 2.0])),
        "qwen35.attention.head_count_kv[1] must be an integer"
    );
    assert_eq!(
        err("q35-kv-str", Meta::Str("2".into())),
        "qwen35.attention.head_count_kv must be an integer or per-layer array"
    );

    // One block and the default interval of 4: no block runs attention.
    let mut keys = QWEN35_BASE_KEYS.to_vec();
    keys.push(("ssm.conv_kernel", 4));
    let mut model = arch_fixture("qwen35", &keys);
    model.meta.push((
        "qwen35.attention.head_count_kv".into(),
        Meta::U32Arr(vec![0]),
    ));
    let Err(e) = config_from_fixture("q35-kv-noattn", &model) else {
        panic!("an array with no attention block must be refused");
    };
    assert_eq!(
        e.to_string(),
        "qwen35.attention.head_count_kv: no attention layer"
    );
}

/// A `recurrent_layers` layout infr cannot place is the error a file gets, not the
/// `head_count_kv` zero that layout implies on a block the periodic rule calls attention.
#[test]
fn qwen35_recurrent_layout_is_refused_before_kv_heads() {
    let mut model = qwen35_kv_fixture(Meta::U32Arr(vec![2, 0, 2, 0]));
    model.meta.push((
        "qwen35.attention.recurrent_layers".into(),
        Meta::BoolArr(vec![false, true, false, true]),
    ));
    let Err(err) = config_from_fixture("q35-kv-layout", &model) else {
        panic!("a non-periodic layout must be refused");
    };
    assert!(
        err.to_string()
            .starts_with("qwen35.attention.recurrent_layers marks block 0 full attention"),
        "{err}"
    );
}

/// `qwen35.cpp` places layers by `(i + 1) % full_attention_interval`, so a zero interval
/// places nothing.
#[test]
fn qwen35_zero_full_attention_interval_is_refused() {
    let mut keys = QWEN35_BASE_KEYS.to_vec();
    keys.extend([("ssm.conv_kernel", 4), ("full_attention_interval", 0)]);
    let Err(err) = config_from_fixture("q35-interval0", &arch_fixture("qwen35", &keys)) else {
        panic!("full_attention_interval = 0 must be refused");
    };
    assert_eq!(
        err.to_string(),
        "qwen35.full_attention_interval must be positive"
    );
}

/// Every other arch reads `head_count_kv` as the reference's generic loader does: a scalar,
/// or one entry per block. A uniform array is that one count; a mixed one is refused, since
/// infr builds every layer with one count, where it used to fall back to the query head count.
#[test]
fn generic_kv_heads_accept_a_uniform_array_only() {
    let keys = [
        ("block_count", 2),
        ("embedding_length", 8),
        ("attention.head_count", 4),
        ("feed_forward_length", 16),
    ];
    let with = |tag: &str, kv: Meta| {
        let mut model = arch_fixture("llama", &keys);
        model
            .meta
            .push(("llama.attention.head_count_kv".into(), kv));
        config_from_fixture(tag, &model)
    };
    let cfg = with("llama-kv-uniform", Meta::U32Arr(vec![2, 2])).expect("uniform array");
    assert_eq!((cfg.n_head, cfg.n_kv), (4, 2));
    let cfg = with("llama-kv-scalar", Meta::U32(2)).expect("scalar");
    assert_eq!(cfg.n_kv, 2);
    let Err(err) = with("llama-kv-mixed", Meta::U32Arr(vec![2, 1])) else {
        panic!("a mixed array must be refused");
    };
    assert_eq!(
        err.to_string(),
        "llama.attention.head_count_kv: attention layers with 2 and 1 KV heads are not \
         supported"
    );
    let Err(err) = with("llama-kv-recr", Meta::U32Arr(vec![2, 0])) else {
        panic!("a zero on a layer that runs attention must be refused");
    };
    assert_eq!(
        err.to_string(),
        "llama.attention.head_count_kv[1] must be positive"
    );
}

/// The attention maps query head `h` to KV head `h / (n_head / n_kv)`, so a KV head count
/// above the query head count divides by zero and one that does not divide it reads K and V
/// heads past the cache. The generic reader refuses both by name, as a scalar and per block.
#[test]
fn generic_kv_heads_must_divide_the_head_count() {
    let keys = [
        ("block_count", 2),
        ("embedding_length", 32),
        ("attention.head_count", 4),
        ("feed_forward_length", 16),
    ];
    let with = |tag: &str, kv: Meta| {
        let mut model = arch_fixture("llama", &keys);
        model
            .meta
            .push(("llama.attention.head_count_kv".into(), kv));
        config_from_fixture(tag, &model)
    };
    for kv in [1, 2, 4] {
        let cfg = with("llama-kv-divides", Meta::U32(kv)).expect("a divisor");
        assert_eq!(cfg.n_kv, kv as usize);
    }
    let err = |tag: &str, kv: Meta| {
        let Err(err) = with(tag, kv) else {
            panic!("{tag} must be refused");
        };
        err.to_string()
    };
    assert_eq!(
        err("llama-kv-3", Meta::U32(3)),
        "llama.attention.head_count_kv = 3 does not divide llama.attention.head_count = 4"
    );
    assert_eq!(
        err("llama-kv-8", Meta::U32(8)),
        "llama.attention.head_count_kv = 8 does not divide llama.attention.head_count = 4"
    );
    assert_eq!(
        err("llama-kv-0", Meta::U32(0)),
        "llama.attention.head_count_kv must be positive"
    );
    assert_eq!(
        err("llama-kv-arr-3", Meta::U32Arr(vec![3, 3])),
        "llama.attention.head_count_kv[0] = 3 does not divide llama.attention.head_count = 4"
    );
    assert_eq!(
        err("llama-kv-arr-8", Meta::U32Arr(vec![8, 8])),
        "llama.attention.head_count_kv[0] = 8 does not divide llama.attention.head_count = 4"
    );
}

/// qwen35's per-block array goes through the generic reader with its own block filter: an
/// attention block's entry is held to the query head count too.
#[test]
fn qwen35_kv_heads_must_divide_the_head_count() {
    let Err(err) = config_from_fixture(
        "q35-kv-3",
        &qwen35_kv_fixture(Meta::U32Arr(vec![0, 3, 0, 3])),
    ) else {
        panic!("3 KV heads over 4 query heads must be refused");
    };
    assert_eq!(
        err.to_string(),
        "qwen35.attention.head_count_kv[1] = 3 does not divide qwen35.attention.head_count = 4"
    );
    let Err(err) = config_from_fixture("q35-kv-scalar-8", &qwen35_kv_fixture(Meta::U32(8))) else {
        panic!("8 KV heads over 4 query heads must be refused");
    };
    assert_eq!(
        err.to_string(),
        "qwen35.attention.head_count_kv = 8 does not divide qwen35.attention.head_count = 4"
    );
}

/// A qwen35 file's trailing NextN block is never read for the trunk's KV head count: its
/// entry may hold anything, while a trunk attention block's entry is still checked.
#[test]
fn qwen35_nextn_kv_entries_are_not_read() {
    let with = |tag: &str, kv: Vec<u32>| {
        let mut model = qwen35_kv_fixture(Meta::U32Arr(kv));
        for (key, value) in &mut model.meta {
            if key == "qwen35.block_count" {
                *value = Meta::U32(5);
            }
        }
        model
            .meta
            .push(("qwen35.nextn_predict_layers".into(), Meta::U32(1)));
        config_from_fixture(tag, &model)
    };
    for nextn in [0, 2, 3, 8] {
        let cfg = with("q35-nextn-kv", vec![0, 2, 0, 2, nextn])
            .unwrap_or_else(|e| panic!("NextN entry {nextn}: {e}"));
        assert_eq!((cfg.n_layer, cfg.n_layer_nextn, cfg.n_kv), (4, 1, 2));
    }
    let Err(err) = with("q35-nextn-trunk", vec![0, 2, 0, 3, 2]) else {
        panic!("a trunk attention block's entry is still read");
    };
    assert_eq!(
        err.to_string(),
        "qwen35.attention.head_count_kv[3] = 3 does not divide qwen35.attention.head_count = 4"
    );
    let Err(err) = with("q35-nextn-short", vec![0, 2, 0, 2]) else {
        panic!("the array still has one entry per block, NextN included");
    };
    assert_eq!(
        err.to_string(),
        "qwen35.attention.head_count_kv has 4 entries; block_count is 5"
    );
}

/// The `feed_forward_length` array is sized by `block_count` (`n_layer_all`), NextN block
/// included, not by the trunk's `n_layer`: five entries load for four trunk layers and one
/// NextN block, four and six are refused.
#[test]
fn a_feed_forward_array_counts_the_nextn_block() {
    let with = |tag: &str, len: usize| {
        let mut model = qwen35_kv_fixture(Meta::U32Arr(vec![0, 2, 0, 2, 0]));
        for (key, value) in &mut model.meta {
            if key == "qwen35.block_count" {
                *value = Meta::U32(5);
            }
        }
        model
            .meta
            .retain(|(k, _)| k != "qwen35.feed_forward_length");
        model.meta.push((
            "qwen35.feed_forward_length".into(),
            Meta::U32Arr(vec![16; len]),
        ));
        model
            .meta
            .push(("qwen35.nextn_predict_layers".into(), Meta::U32(1)));
        config_from_fixture(tag, &model)
    };
    let cfg = with("q35-nextn-ff-5", 5).expect("one width per block loads");
    assert_eq!((cfg.n_layer, cfg.n_layer_nextn), (4, 1));
    for len in [4, 6] {
        let Err(err) = with("q35-nextn-ff-bad", len) else {
            panic!("{len} entries for block_count 5 must be refused");
        };
        assert_eq!(
            err.to_string(),
            format!("qwen35.feed_forward_length has {len} entries; block_count is 5")
        );
    }
}

/// LFM3's per-layer array: a zero is a short-convolution layer, and every other entry must
/// divide the query head count.
#[test]
fn lfm3_kv_heads_must_divide_the_head_count() {
    let with = |tag: &str, kv: Vec<u32>| {
        let mut model = arch_fixture(
            "lfm3",
            &[
                ("block_count", 4),
                ("embedding_length", 32),
                ("attention.head_count", 4),
                ("feed_forward_length", 16),
                ("attention.sliding_window", 4),
                ("shortconv.l_cache", 4),
            ],
        );
        model.meta.extend([
            ("lfm3.attention.head_count_kv".into(), Meta::U32Arr(kv)),
            (
                "lfm3.attention.layer_norm_rms_epsilon".into(),
                Meta::F32(1e-5),
            ),
            ("lfm3.rope.freq_base_swa".into(), Meta::F32(1e4)),
            (
                "lfm3.attention.sliding_window_pattern".into(),
                Meta::BoolArr(vec![false, true, false, true]),
            ),
        ]);
        config_from_fixture(tag, &model)
    };
    let cfg = with("lfm3-kv-2", vec![0, 2, 0, 2]).expect("2 divides 4");
    assert_eq!(cfg.n_kv, 2);
    for (kv, want) in [
        (
            vec![0, 3, 0, 3],
            "lfm3.attention.head_count_kv[1] = 3 does not divide lfm3.attention.head_count = 4",
        ),
        (
            vec![0, 8, 0, 8],
            "lfm3.attention.head_count_kv[1] = 8 does not divide lfm3.attention.head_count = 4",
        ),
    ] {
        let Err(err) = with("lfm3-kv-bad", kv) else {
            panic!("{want}");
        };
        assert_eq!(err.to_string(), want);
    }
}

/// A four-layer gemma4 fixture at a window period of 2 (layers 0 and 2 sliding-window, 1 and
/// 3 full attention) with 4 query heads and `head_count_kv` set to `kv`.
fn gemma4_kv_fixture(arch: &str, kv: Meta) -> SyntheticModel {
    let mut keys = vec![
        ("block_count", 4),
        ("embedding_length", 32),
        ("attention.head_count", 4),
        ("feed_forward_length", 16),
        ("attention.sliding_window", 4),
        ("attention.sliding_window_pattern", 2),
    ];
    if arch == "diffusion-gemma" {
        keys.extend([("expert_count", 4), ("expert_used_count", 1)]);
    }
    let mut model = arch_fixture(arch, &keys);
    model
        .meta
        .push((format!("{arch}.attention.head_count_kv"), kv));
    if arch == "diffusion-gemma" {
        model
            .meta
            .push(("diffusion.canvas_length".into(), Meta::U32(8)));
    }
    model
}

/// gemma4 and diffusion-gemma read the whole per-layer array: one count for the
/// sliding-window layers and one for the full-attention layers, every entry held to its
/// layer's kind and to the query head count, and the array to one entry per layer.
#[test]
fn gemma4_kv_heads_read_every_layer() {
    for arch in ["gemma4", "diffusion-gemma"] {
        let parse =
            |kv: Meta| config_from_fixture(&format!("{arch}-kv"), &gemma4_kv_fixture(arch, kv));
        let cfg = parse(Meta::U32Arr(vec![2, 1, 2, 1])).expect("two counts, one per kind");
        assert!(cfg.is_swa_layer(0) && !cfg.is_swa_layer(1));
        assert_eq!((cfg.n_kv_swa, cfg.n_kv), (2, 1));
        assert_eq!(
            (0..4).map(|il| cfg.layer_n_kv(il)).collect::<Vec<_>>(),
            [2, 1, 2, 1]
        );
        let cfg = parse(Meta::U32(2)).expect("a scalar");
        assert_eq!((cfg.n_kv_swa, cfg.n_kv), (2, 2));
        let cfg = config_from_fixture(&format!("{arch}-kv-absent"), &{
            let mut m = gemma4_kv_fixture(arch, Meta::U32(1));
            m.meta.retain(|(k, _)| !k.ends_with("head_count_kv"));
            m
        })
        .expect("absent");
        assert_eq!(
            (cfg.n_kv_swa, cfg.n_kv),
            (4, 4),
            "absent is the query head count"
        );

        let err = |kv: Meta| {
            let Err(err) = parse(kv) else {
                panic!("{arch}: must be refused");
            };
            err.to_string()
        };
        let key = format!("{arch}.attention.head_count_kv");
        assert_eq!(
            err(Meta::U32Arr(vec![2, 1, 2])),
            format!("{key} has 3 entries; block_count is 4")
        );
        assert_eq!(
            err(Meta::U32Arr(vec![2, 1, 2, 1, 1])),
            format!("{key} has 5 entries; block_count is 4")
        );
        assert_eq!(
            err(Meta::U32Arr(vec![2, 1, 1, 1])),
            format!("{key}[2] = 1: sliding-window layers with 2 and 1 KV heads are not supported")
        );
        assert_eq!(
            err(Meta::U32Arr(vec![2, 1, 2, 2])),
            format!("{key}[3] = 2: full-attention layers with 1 and 2 KV heads are not supported")
        );
        assert_eq!(
            err(Meta::U32Arr(vec![2, 1, 2, 3])),
            format!("{key}[3] = 3 does not divide {arch}.attention.head_count = 4")
        );
        assert_eq!(
            err(Meta::U32Arr(vec![8, 1, 8, 1])),
            format!("{key}[0] = 8 does not divide {arch}.attention.head_count = 4")
        );
        assert_eq!(
            err(Meta::U32(3)),
            format!("{key} = 3 does not divide {arch}.attention.head_count = 4")
        );
        assert_eq!(
            err(Meta::U32Arr(vec![2, 0, 2, 1])),
            format!("{key}[1] must be positive")
        );
        assert_eq!(
            err(Meta::F32(2.0)),
            format!("{key} must be an integer or per-layer array")
        );
        assert_eq!(
            err(Meta::F32Arr(vec![2.0, 1.0, 2.0, 1.0])),
            format!("{key}[0] must be an integer")
        );
    }
}

/// The head dimension the attention runs at is never zero: an explicit `key_length` (and
/// gemma4's `key_length_swa`) of 0 is refused, and so is the derived `n_embd / n_head` of a
/// file with fewer embedding columns than heads.
#[test]
fn head_dimension_must_be_positive() {
    let with = |tag: &str, embd: u32, extra: &[(&str, u32)]| {
        let mut keys = vec![
            ("block_count", 1),
            ("embedding_length", embd),
            ("attention.head_count", 4),
            ("feed_forward_length", 16),
        ];
        keys.extend_from_slice(extra);
        config_from_fixture(tag, &arch_fixture("llama", &keys))
    };
    assert_eq!(with("hd-derived", 32, &[]).expect("derived").head_dim, 8);
    let Err(err) = with("hd-derived-0", 2, &[]) else {
        panic!("2 columns over 4 heads must be refused");
    };
    assert_eq!(
        err.to_string(),
        "llama.embedding_length = 2 gives llama.attention.head_count = 4 heads no head \
         dimension (and llama.attention.key_length is absent)"
    );
    let Err(err) = with("hd-key-0", 32, &[("attention.key_length", 0)]) else {
        panic!("key_length 0 must be refused");
    };
    assert_eq!(
        err.to_string(),
        "llama.attention.key_length must be positive"
    );

    let mut model = gemma4_kv_fixture("gemma4", Meta::U32(2));
    model
        .meta
        .push(("gemma4.attention.key_length_swa".into(), Meta::U32(0)));
    let Err(err) = config_from_fixture("hd-swa-0", &model) else {
        panic!("key_length_swa 0 must be refused");
    };
    assert_eq!(
        err.to_string(),
        "gemma4.attention.key_length_swa must be positive"
    );
}

/// The graph's ops carry head counts and head dimensions as `u32`, so a wider value is
/// refused rather than truncated: a head count of 2^33 over a KV head count of 2^32 divides,
/// yet both truncate to 0. The test kit writes no 64-bit integer key, so these call the
/// helpers with the values a GGUF `UINT64` key parses to.
#[test]
fn head_counts_and_dimensions_must_fit_32_bits() {
    assert_eq!(
        positive_model_dimension("k", u64::from(u32::MAX)).unwrap(),
        u32::MAX as usize
    );
    assert_eq!(
        positive_model_dimension("k", 1 << 33)
            .unwrap_err()
            .to_string(),
        "k = 8589934592 does not fit 32 bits"
    );
    assert_eq!(
        kv_heads_dimension("kv", &MetaValue::U64(1 << 32), "an integer", "h", 1 << 33)
            .unwrap_err()
            .to_string(),
        "kv = 4294967296 does not fit 32 bits"
    );
    assert_eq!(
        kv_heads_dimension("kv", &MetaValue::U64(2), "an integer", "h", 4).unwrap(),
        2
    );
}

/// A query row is `head_count x head dimension` wide and carried as `u32`, so a product past
/// 32 bits is refused even when each factor fits.
#[test]
fn head_rows_must_fit_32_bits() {
    let with = |tag: &str, key_length: u32| {
        let keys = [
            ("block_count", 1),
            ("embedding_length", 32),
            ("attention.head_count", 65536),
            ("attention.key_length", key_length),
            ("rope.dimension_count", 64),
            ("feed_forward_length", 16),
        ];
        config_from_fixture(tag, &arch_fixture("llama", &keys))
    };
    let cfg = with("row-fits", 65535).expect("65536 x 65535 fits 32 bits");
    assert_eq!((cfg.n_head, cfg.head_dim), (65536, 65535));
    let Err(err) = with("row-wide", 65536) else {
        panic!("65536 x 65536 is 2^32");
    };
    assert_eq!(
        err.to_string(),
        "llama.attention.head_count = 65536 heads of head dimension 65536 \
         (llama.attention.key_length) make a row that does not fit 32 bits"
    );
}

/// A negative KV head count is refused as not positive, not as a wrong type.
#[test]
fn negative_kv_heads_are_not_positive() {
    let keys = [
        ("block_count", 2),
        ("embedding_length", 32),
        ("attention.head_count", 4),
        ("feed_forward_length", 16),
    ];
    let err = |tag: &str, arch: &str, kv: Meta| {
        let mut model = if arch == "llama" {
            arch_fixture("llama", &keys)
        } else {
            gemma4_kv_fixture(arch, Meta::U32(1))
        };
        model.meta.retain(|(k, _)| !k.ends_with("head_count_kv"));
        model
            .meta
            .push((format!("{arch}.attention.head_count_kv"), kv));
        let Err(err) = config_from_fixture(tag, &model) else {
            panic!("{tag} must be refused");
        };
        err.to_string()
    };
    assert_eq!(
        err("neg-llama", "llama", Meta::I32(-2)),
        "llama.attention.head_count_kv must be positive"
    );
    assert_eq!(
        err("neg-llama-arr", "llama", Meta::I32Arr(vec![2, -2])),
        "llama.attention.head_count_kv[1] must be positive"
    );
    assert_eq!(
        err("neg-gemma4", "gemma4", Meta::I32(-1)),
        "gemma4.attention.head_count_kv must be positive"
    );
    assert_eq!(
        err("neg-gemma4-arr", "gemma4", Meta::I32Arr(vec![2, 1, -2, 1])),
        "gemma4.attention.head_count_kv[2] must be positive"
    );
}

/// infr reads a gemma `sliding_window_pattern` array as a period (one past its first
/// `false`), so an array that is not periodic is refused by that key, at the first entry that
/// breaks the period, before the KV head counts are classified by it.
#[test]
fn gemma4_sliding_window_pattern_must_be_periodic() {
    let with = |tag: &str, pattern: Meta, kv: Meta| {
        let mut model = gemma4_kv_fixture("gemma4", kv);
        model
            .meta
            .retain(|(k, _)| k != "gemma4.attention.sliding_window_pattern");
        model
            .meta
            .push(("gemma4.attention.sliding_window_pattern".into(), pattern));
        config_from_fixture(tag, &model)
    };
    let key = "gemma4.attention.sliding_window_pattern";
    let cfg = with(
        "swa-periodic",
        Meta::BoolArr(vec![true, false, true, false]),
        Meta::U32Arr(vec![2, 1, 2, 1]),
    )
    .expect("a periodic pattern");
    assert_eq!(cfg.swa_pattern, 2);
    // Layer 3 is declared sliding-window; the KV counts agree with that declaration, so the
    // only thing wrong is that infr would build layer 3 as full attention.
    let Err(err) = with(
        "swa-aperiodic",
        Meta::BoolArr(vec![true, false, true, true]),
        Meta::U32Arr(vec![2, 1, 2, 2]),
    ) else {
        panic!("a pattern that is not periodic must be refused");
    };
    assert_eq!(
        err.to_string(),
        format!(
            "{key}[3] = true breaks the period of 2 layers infr reads from the array (its \
             first `false` entry); infr places sliding-window layers by that period only"
        )
    );
    let Err(err) = with("swa-short", Meta::BoolArr(vec![true, false]), Meta::U32(1)) else {
        panic!("a short pattern must be refused");
    };
    assert_eq!(
        err.to_string(),
        format!("{key} has 2 entries; block_count is 4")
    );
}

/// B133: a shared gemma4 layer reads its K/V from an earlier own-KV layer
/// (`kv_src_layer`), so `shared_kv_layers` must leave enough own-KV layers to point at.
#[test]
fn gemma4_shared_kv_layers_must_leave_own_kv_layers() {
    let keys = |shared: u32| {
        [
            ("block_count", 4),
            ("embedding_length", 8),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 1),
            ("feed_forward_length", 16),
            ("attention.sliding_window", 4),
            ("attention.shared_kv_layers", shared),
        ]
    };
    let cfg = config_from_fixture("g4-shared2", &arch_fixture("gemma4", &keys(2)))
        .expect("two own-KV layers must parse");
    assert_eq!(cfg.n_layer_kv_from_start, 2);
    for il in 0..cfg.n_layer {
        assert!(cfg.kv_src_layer(il) < cfg.n_layer_kv_from_start);
    }

    for shared in [3, 4, 5] {
        let name = format!("g4-shared{shared}");
        let Err(err) = config_from_fixture(&name, &arch_fixture("gemma4", &keys(shared))) else {
            panic!("shared_kv_layers = {shared} of 4 must fail");
        };
        assert!(
            err.to_string().starts_with(&format!(
                "gemma4.attention.shared_kv_layers = {shared} leaves"
            )),
            "{err}"
        );
    }
}

/// The compressed-tier rope divisors of a V4-Flash-shaped config (compress base 160000,
/// `n_rot` 64, YaRN factor 16 over an original context of 65536), against ggml's formulas
/// written out here in f64 rather than through `yarn_freq_divisors`:
///
/// - `ggml_rope_yarn_corr_dim(n_dims, n_ctx_orig, beta, base)
///   = n_dims · ln(n_ctx_orig / (2π·beta)) / (2·ln base)`, truncated to
///   `[floor(corr(beta_fast = 32)), ceil(corr(beta_slow = 1))]` = `[15, 25]`
///   (15.45… and 24.70… before truncation).
/// - `rope_yarn_ramp(15, 25, 2p) = 1 − clamp((p − 15) / 10, 0, 1)`, and with `ext_factor = 1`
///   the angle is `θe·(fs·(1 − ramp) + ramp)` with `fs = 1/16`, so the divisor is
///   `1 / (fs + (1 − fs)·ramp)`.
///
/// Pair 0 and the start corner (pair 15) are unscaled (1), the end corner (pair 25) and the
/// last pair are fully interpolated (16), and the ramp's interior is checked at three pairs.
#[test]
fn dsv4_compressed_rope_divisors_match_ggml_yarn_closed_form() {
    let cfg = Config {
        deepseek4: true,
        rope_dim: 64,
        compress_rope_theta: 160000.0,
        rope_theta: 10000.0,
        rope_scaling_yarn: true,
        rope_scaling_factor: 16.0,
        rope_scaling_orig_ctx: 65536,
        rope_yarn_beta_fast: 32.0,
        rope_yarn_beta_slow: 1.0,
        ..Default::default()
    };
    let corr = |beta: f64| {
        64.0 * (65536.0 / (2.0 * std::f64::consts::PI * beta)).ln() / (2.0 * 160000f64.ln())
    };
    assert_eq!((corr(32.0).floor(), corr(1.0).ceil()), (15.0, 25.0));

    let ff = cfg.dsv4_compressed_rope_divisors().expect("deepseek4");
    assert_eq!(ff.len(), 32);
    let fs = 1.0 / 16.0;
    let closed = |p: f64| {
        let ramp = 1.0 - ((p - 15.0) / 10.0).clamp(0.0, 1.0);
        1.0 / (fs + (1.0 - fs) * ramp)
    };
    for (p, want) in [
        (0, 1.0),
        (15, 1.0),
        (16, 1.0 / 0.90625),
        (20, 1.0 / 0.53125),
        (24, 6.4),
        (25, 16.0),
        (31, 16.0),
    ] {
        assert!(
            (closed(p as f64) - want).abs() < 1e-12,
            "closed form at pair {p}"
        );
        let got = ff[p] as f64;
        assert!(
            (got - want).abs() <= 1e-6 * want,
            "pair {p}: got {got}, want {want}"
        );
    }

    // Without YaRN the same config has no ramp: a factor of 1 leaves every pair unscaled, and a
    // "linear" factor divides every pair alike. Neither arch nor base matters to that.
    let plain = Config {
        rope_scaling_yarn: false,
        rope_scaling_factor: 1.0,
        ..cfg.clone()
    };
    assert_eq!(plain.dsv4_compressed_rope_divisors(), Some(vec![1.0; 32]));
    let linear = Config {
        rope_scaling_yarn: false,
        ..cfg.clone()
    };
    assert_eq!(linear.dsv4_compressed_rope_divisors(), Some(vec![16.0; 32]));
    let not_v4 = Config {
        deepseek4: false,
        ..cfg
    };
    assert_eq!(not_v4.dsv4_compressed_rope_divisors(), None);
}

/// The run-time YaRN request the tests below make: factor 4 and, when given, an original
/// context.
fn run_time_yarn(orig_ctx: Option<usize>) -> RopeCfg {
    RopeCfg {
        scaling: infr_core::config::RopeScaling::Yarn,
        scale: Some(4.0),
        yarn_orig_ctx: orig_ctx,
    }
}

/// [`rope_fixture`] with `rope`'s run-time scaling applied.
fn rope_fixture_with(
    tag: &str,
    arch: &str,
    meta: Vec<(String, Meta)>,
    rope: &RopeCfg,
) -> Result<Config> {
    let mut keys = vec![
        ("block_count", 8),
        ("embedding_length", 8),
        ("attention.head_count", 2),
        ("feed_forward_length", 16),
    ];
    if arch == crate::arch::QWEN3_MOE {
        keys.extend([("expert_count", 4), ("expert_used_count", 1)]);
    }
    let mut model = arch_fixture(arch, &keys);
    model.meta.extend(meta);
    let tmp = TempGguf::write(tag, &model);
    let gguf = Gguf::open(tmp.path()).expect("open GGUF fixture");
    Config::from_gguf_with_rope(&gguf, rope)
}

/// The YaRN a file declares for `arch`: factor 4, a trained context of 40960.
fn declared_yarn(arch: &str) -> Vec<(String, Meta)> {
    vec![
        (
            format!("{arch}.rope.scaling.type"),
            Meta::Str("yarn".into()),
        ),
        (format!("{arch}.rope.scaling.factor"), Meta::F32(4.0)),
        (format!("{arch}.context_length"), Meta::U32(40960)),
    ]
}

/// Run-time YaRN resolves as llama.cpp resolves a user-set one, on every arch that takes it
/// through the generic path: the factor is the request's, the original context is the
/// request's else the file's `original_context_length` else the trained context, and the
/// extrapolation mix and ramp corners come from the file's keys (llama.cpp's defaults when
/// absent). `rope.scaling.attn_factor` cannot reach it: a file that sets it without declaring
/// YaRN is refused when it loads. The result is the `Yarn` a file declaring the same factor
/// gets.
#[test]
fn run_time_yarn_resolves_as_llama_cpp_resolves_a_user_set_one() {
    for arch in ["qwen2", "qwen3", "qwen3moe"] {
        let key = |k: &str| format!("{arch}.{k}");
        let trained = vec![(key("context_length"), Meta::U32(40960))];
        let tag = |s: &str| format!("rt-{arch}-{s}");
        let cfg = rope_fixture_with(&tag("default"), arch, trained.clone(), &run_time_yarn(None))
            .unwrap_or_else(|e| panic!("{arch}: {e}"));
        let want = Yarn {
            factor: 4.0,
            orig_ctx: 40960,
            attn_factor: 1.0,
            ext_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        };
        assert!(cfg.rope_scaling_yarn, "{arch}");
        assert_eq!(
            cfg.generic_yarn(),
            Some(want),
            "{arch}: the trained context"
        );
        let declared = rope_fixture_with(
            &tag("declared"),
            arch,
            declared_yarn(arch),
            &RopeCfg::default(),
        )
        .expect("loads");
        assert_eq!(
            cfg.generic_yarn(),
            declared.generic_yarn(),
            "{arch}: as a file's"
        );
        assert_eq!(
            (cfg.yarn_rope_divisors(), cfg.yarn_score_gain()),
            (declared.yarn_rope_divisors(), declared.yarn_score_gain()),
            "{arch}"
        );

        let cfg = rope_fixture_with(
            &tag("orig"),
            arch,
            trained.clone(),
            &run_time_yarn(Some(8192)),
        )
        .expect("loads");
        assert_eq!(cfg.rope_scaling_orig_ctx, 8192, "{arch}: the request's");

        // llama.cpp's `n_ctx_orig_yarn` falls to the file's own key before the trained
        // context.
        let mut filed = trained;
        filed.push((
            key("rope.scaling.original_context_length"),
            Meta::U32(16384),
        ));
        let cfg = rope_fixture_with(&tag("file-orig"), arch, filed.clone(), &run_time_yarn(None))
            .expect("loads");
        assert_eq!(cfg.rope_scaling_orig_ctx, 16384, "{arch}: the file's");
        let cfg = rope_fixture_with(&tag("both"), arch, filed, &run_time_yarn(Some(4096)))
            .expect("loads");
        assert_eq!(cfg.rope_scaling_orig_ctx, 4096, "{arch}: the request wins");
    }
}

/// The file's `yarn_ext_factor` and ramp corners reach a run-time YaRN as llama.cpp reads
/// them whether or not the file declares YaRN, and an `yarn_ext_factor` of 0 (llama.cpp then
/// runs plain `linear` scaling) is refused naming that key.
#[test]
fn run_time_yarn_reads_the_files_ramp_knobs_and_refuses_a_zero_ext_factor() {
    let knob = |k: &str, v: f32| (format!("qwen3.rope.scaling.{k}"), Meta::F32(v));
    let cfg = rope_fixture_with(
        "rt-knobs",
        "qwen3",
        vec![
            knob("yarn_ext_factor", 0.5),
            knob("yarn_beta_fast", 16.0),
            knob("yarn_beta_slow", 2.0),
        ],
        &run_time_yarn(Some(8192)),
    )
    .expect("loads");
    assert_eq!(
        (
            cfg.rope_yarn_ext_factor,
            cfg.rope_yarn_beta_fast,
            cfg.rope_yarn_beta_slow
        ),
        (0.5, 16.0, 2.0)
    );
    let why = refusal(rope_fixture_with(
        "rt-ext0",
        "qwen3",
        vec![knob("yarn_ext_factor", 0.0)],
        &run_time_yarn(Some(8192)),
    ));
    assert!(
        why.contains("qwen3.rope.scaling.yarn_ext_factor"),
        "{why:?}"
    );
}

/// With `rope.scaling = file` the YaRN fields are the file's own, read independently of the
/// opt-in: no YaRN, no gain on any layer and no divisors for a plain file, and exactly what
/// `Yarn::declared` reads for a file declaring it.
#[test]
fn the_default_rope_scaling_leaves_every_config_as_the_file_declares_it() {
    let file = |tag: &str, meta: Vec<(String, Meta)>| {
        let mut model = arch_fixture(
            "qwen3",
            &[
                ("block_count", 2),
                ("embedding_length", 8),
                ("attention.head_count", 2),
                ("feed_forward_length", 16),
            ],
        );
        model.meta.extend(meta);
        let tmp = TempGguf::write(tag, &model);
        let gguf = Gguf::open(tmp.path()).expect("open GGUF fixture");
        let declared = Yarn::declared(&gguf, "qwen3", 40960).expect("declared yarn");
        (
            Config::from_gguf_with_rope(&gguf, &RopeCfg::default()).expect("loads"),
            declared,
        )
    };
    let (plain, declared) = file("rt-file-plain", vec![]);
    assert_eq!(declared, None);
    assert!(!plain.rope_scaling_yarn);
    assert!(plain.yarn_rope_divisors().is_none());
    assert!((0..plain.n_layer).all(|l| plain.yarn_score_gain_for(l) == 1.0));

    // A file with the ramp keys but no YaRN type: the shared knob reader must not leak them
    // into a default load, which keeps the non-YaRN values `from_gguf_file` gives every file.
    let knob = |k: &str, v: f32| (format!("qwen3.rope.scaling.{k}"), Meta::F32(v));
    let (cfg, declared) = file(
        "rt-file-knobs-only",
        vec![
            knob("yarn_ext_factor", 0.5),
            knob("yarn_beta_fast", 16.0),
            knob("yarn_beta_slow", 2.0),
        ],
    );
    assert_eq!(declared, None);
    assert!(!cfg.rope_scaling_yarn);
    assert!(cfg.yarn_rope_divisors().is_none());
    assert!((0..cfg.n_layer).all(|l| cfg.yarn_score_gain_for(l) == 1.0));
    assert_eq!(
        (
            cfg.rope_yarn_ext_factor,
            cfg.rope_yarn_beta_fast,
            cfg.rope_yarn_beta_slow
        ),
        (0.0, YARN_BETA_FAST, YARN_BETA_SLOW)
    );

    let (cfg, declared) = file("rt-file-yarn", declared_yarn("qwen3"));
    let declared = declared.expect("the file declares YaRN");
    assert!(cfg.rope_scaling_yarn);
    assert_eq!(cfg.generic_yarn(), Some(declared));
    assert_eq!(cfg.rope_scaling_orig_ctx, declared.orig_ctx);
}

/// Every way a run-time YaRN request is refused, each error naming what is wrong.
#[test]
fn run_time_yarn_is_refused_where_it_cannot_be_applied_exactly() {
    let load = |tag: &str, arch: &str, meta: Vec<(String, Meta)>, rope: &RopeCfg| {
        refusal(rope_fixture_with(tag, arch, meta, rope))
    };
    let yarn = |scale: Option<f32>| RopeCfg {
        scale,
        ..run_time_yarn(None)
    };
    // An invalid request.
    for (scale, key) in [(None, "rope.scale"), (Some(1.0), "rope.scale")] {
        let why = load("rt-bad", "qwen3", vec![], &yarn(scale));
        assert!(why.contains(key), "{why:?}");
    }
    let why = load(
        "rt-orig-only",
        "qwen3",
        vec![],
        &RopeCfg {
            yarn_orig_ctx: Some(8192),
            ..RopeCfg::default()
        },
    );
    assert!(why.contains("rope.yarn_orig_ctx"), "{why:?}");
    // An arch that does not take it names the arch and the key.
    for arch in ["llama", "gemma3"] {
        let why = load("rt-arch", arch, vec![], &run_time_yarn(None));
        assert!(
            why.contains(arch) && why.contains("rope.scaling"),
            "{arch}: {why:?}"
        );
    }
    let tmp = TempGguf::write("rt-ds2", &deepseek2_fixture(DEEPSEEK2_BASE_KEYS));
    let gguf = Gguf::open(tmp.path()).expect("open GGUF fixture");
    let why = refusal(Config::from_gguf_with_rope(&gguf, &run_time_yarn(None)));
    assert!(
        why.contains("deepseek2") && why.contains("rope.scaling"),
        "{why:?}"
    );
    // A file that already scales: YaRN, or a `linear` factor (refused at load on this arch).
    let why = load(
        "rt-declared",
        "qwen3",
        declared_yarn("qwen3"),
        &run_time_yarn(None),
    );
    assert!(
        why.contains("already declares YaRN") && why.contains("rope.scaling"),
        "{why:?}"
    );
    let linear = vec![
        (
            "qwen3.rope.scaling.type".to_string(),
            Meta::Str("linear".into()),
        ),
        ("qwen3.rope.scaling.factor".to_string(), Meta::F32(2.0)),
    ];
    let why = load("rt-linear", "qwen3", linear, &run_time_yarn(None));
    assert!(
        why.contains("linear") && why.contains("factor 2"),
        "{why:?}"
    );
    // A `rope_freqs` tensor already divides the angles.
    let mut model = arch_fixture(
        "smollm3",
        &[
            ("block_count", 4),
            ("embedding_length", 8),
            ("attention.head_count", 2),
            ("feed_forward_length", 16),
        ],
    );
    model.tensors.push(TensorSpec::new(
        "rope_freqs.weight",
        vec![2],
        Fill::Exact(vec![1.0; 2]),
    ));
    let tmp = TempGguf::write("rt-freqs", &model);
    let gguf = Gguf::open(tmp.path()).expect("open GGUF fixture");
    let why = refusal(Config::from_gguf_with_rope(&gguf, &run_time_yarn(None)));
    assert!(why.contains("rope_freqs.weight"), "{why:?}");
    // A rope narrower than the head.
    let narrow = vec![("qwen3.rope.dimension_count".to_string(), Meta::U32(2))];
    let why = load("rt-narrow", "qwen3", narrow, &run_time_yarn(None));
    assert!(why.contains("whole head"), "{why:?}");
}

/// On smollm3 the YaRN magnitude reaches the score on rope layers only, since llama.cpp ropes
/// a NoPE layer with `n_rot = 0`; the divisors are the one rope's, bound on rope layers.
#[test]
fn run_time_yarn_on_smollm3_gains_the_score_on_rope_layers_only() {
    let cfg = rope_fixture_with("rt-smollm3", "smollm3", vec![], &run_time_yarn(Some(4096)))
        .expect("smollm3 takes run-time YaRN");
    let m = 1.0 + 0.1 * 4f64.ln();
    let nope: Vec<usize> = (0..cfg.n_layer).filter(|&l| cfg.is_nope_layer(l)).collect();
    assert_eq!(nope, [3, 7]);
    for l in 0..cfg.n_layer {
        let gain = cfg.yarn_score_gain_for(l) as f64;
        if nope.contains(&l) {
            assert_eq!(gain, 1.0, "NoPE layer {l}");
        } else {
            assert!((gain - m * m).abs() <= 1e-6, "rope layer {l}: {gain}");
        }
    }
    assert_eq!(
        cfg.yarn_rope_divisors().expect("divisors").len(),
        cfg.rope_dim / 2
    );
}

/// The per-layer gain changes nothing for any arch that applied YaRN before it. What this
/// holds is the two values an arch's runner reads, against independent oracles: on every
/// layer the gain is `(1 + 0.1·ln factor)²` written out in f64 (a `yarn_score_gain_for` that
/// gated any layer of these archs, which have no NoPE layer, would miss it), and the
/// divisors are bit-identical to a direct call of the shared `yarn_freq_divisors`. (That the
/// gain equals `yarn_score_gain()` is not asserted: the one calls the other off NoPE layers,
/// so it could not fail.) DeepSeek and deepseek4 keep their own score scale and ramp: they
/// take no generic gain or divisors on any layer.
#[test]
fn the_per_layer_yarn_gain_is_the_whole_model_gain_on_every_layer_of_the_existing_archs() {
    for arch in ["qwen2", "qwen3", "qwen3moe"] {
        let cfg = rope_fixture_with(
            &format!("rt-same-{arch}"),
            arch,
            declared_yarn(arch),
            &RopeCfg::default(),
        )
        .unwrap_or_else(|e| panic!("{arch}: {e}"));
        let m = 1.0 + 0.1 * 4f64.ln();
        assert!(!(0..cfg.n_layer).any(|l| cfg.is_nope_layer(l)), "{arch}");
        for l in 0..cfg.n_layer {
            assert!(
                (cfg.yarn_score_gain_for(l) as f64 - m * m).abs() <= 1e-6,
                "{arch} layer {l}"
            );
        }
        let want = yarn_freq_divisors(
            cfg.rope_dim,
            cfg.rope_theta,
            cfg.rope_scaling_orig_ctx,
            cfg.rope_scaling_factor,
            YARN_EXT_FACTOR,
            YARN_BETA_FAST,
            YARN_BETA_SLOW,
        );
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&cfg.yarn_rope_divisors().expect("divisors")),
            bits(&want),
            "{arch}"
        );
    }
    let mut model = deepseek2_fixture(DEEPSEEK2_BASE_KEYS);
    model.meta.extend([
        (
            "deepseek2.rope.scaling.type".to_string(),
            Meta::Str("yarn".into()),
        ),
        ("deepseek2.rope.scaling.factor".to_string(), Meta::F32(40.0)),
    ]);
    let cfg = config_from_fixture("rt-same-deepseek2", &model).expect("loads");
    assert!(cfg.rope_scaling_yarn);
    assert!(cfg.yarn_rope_divisors().is_none());
    assert!((0..cfg.n_layer).all(|l| cfg.yarn_score_gain_for(l) == 1.0));
    // deepseek4 is built field by field, as its closed-form divisor test above is.
    let v4 = Config {
        deepseek4: true,
        n_layer: 4,
        rope_scaling_yarn: true,
        rope_scaling_factor: 16.0,
        rope_scaling_orig_ctx: 65536,
        rope_dim: 64,
        rope_theta: 10000.0,
        rope_yarn_ext_factor: 1.0,
        ..Config::default()
    };
    assert!(v4.yarn_rope_divisors().is_none());
    assert!((0..v4.n_layer).all(|l| v4.yarn_score_gain_for(l) == 1.0));
}

/// A metadata key carrying the wrong type (or a negative integer where a non-negative integer
/// is required) is refused naming the key and the mismatch, rather than falling back to its
/// default across every architecture family.
#[test]
fn a_mistyped_metadata_key_is_refused_by_name() {
    let replace = |mut m: SyntheticModel, key: &str, val: Meta| -> SyntheticModel {
        if let Some((_, existing)) = m.meta.iter_mut().find(|(k, _)| k == key) {
            *existing = val;
        } else {
            m.meta.push((key.to_string(), val));
        }
        m
    };
    let check = |tag: &str, base: SyntheticModel, key: &str, val: Meta, needle: &str| {
        let err = refusal(config_from_fixture(tag, &replace(base, key, val)));
        assert!(
            err.contains(key) && err.contains(needle),
            "{tag}: expected {key:?} and {needle:?}, got {err:?}"
        );
    };

    // qwen3
    let qwen3 = || {
        arch_fixture(
            "qwen3",
            &[
                ("block_count", 1),
                ("embedding_length", 8),
                ("attention.head_count", 2),
                ("feed_forward_length", 16),
            ],
        )
    };
    config_from_fixture("mistyped-qwen3-base", &qwen3()).expect("qwen3 base loads");
    check(
        "mistyped-qwen3-ctx-neg",
        qwen3(),
        "qwen3.context_length",
        Meta::I32(-1),
        "negative",
    );
    check(
        "mistyped-qwen3-ctx-str",
        qwen3(),
        "qwen3.context_length",
        Meta::Str("8192".into()),
        "not a",
    );
    check(
        "mistyped-qwen3-keylen",
        qwen3(),
        "qwen3.attention.key_length",
        Meta::Str("4".into()),
        "not a",
    );
    check(
        "mistyped-qwen3-ropedim",
        qwen3(),
        "qwen3.rope.dimension_count",
        Meta::F32(4.0),
        "not a",
    );
    check(
        "mistyped-qwen3-freqbase",
        qwen3(),
        "qwen3.rope.freq_base",
        Meta::Str("10000".into()),
        "not a",
    );
    check(
        "mistyped-qwen3-rmseps",
        qwen3(),
        "qwen3.attention.layer_norm_rms_epsilon",
        Meta::Str("1e-5".into()),
        "not a",
    );
    check(
        "mistyped-qwen3-ffarr",
        qwen3(),
        "qwen3.feed_forward_length",
        Meta::StrArr(vec!["16".into()]),
        "not a",
    );
    check(
        "mistyped-qwen3-ropefactor",
        qwen3(),
        "qwen3.rope.scaling.factor",
        Meta::Str("2.0".into()),
        "not a",
    );
    check(
        "mistyped-qwen3-eos",
        qwen3(),
        "tokenizer.ggml.eos_token_id",
        Meta::Str("2".into()),
        "not a",
    );
    check(
        "mistyped-qwen3-yarn-beta",
        replace(qwen3(), "qwen3.rope.scaling.type", Meta::Str("yarn".into())),
        "qwen3.rope.scaling.yarn_beta_fast",
        Meta::Str("32".into()),
        "not a",
    );

    // gemma3
    let gemma3 = || {
        arch_fixture(
            "gemma3",
            &[
                ("block_count", 2),
                ("embedding_length", 8),
                ("attention.head_count", 2),
                ("feed_forward_length", 16),
                ("attention.sliding_window", 128),
            ],
        )
    };
    config_from_fixture("mistyped-gemma3-base", &gemma3()).expect("gemma3 base loads");
    check(
        "mistyped-gemma3-swa",
        gemma3(),
        "gemma3.attention.sliding_window",
        Meta::Str("128".into()),
        "not a",
    );
    check(
        "mistyped-gemma3-swapat",
        gemma3(),
        "gemma3.attention.sliding_window_pattern",
        Meta::Str("6".into()),
        "not a",
    );
    check(
        "mistyped-gemma3-swafreq",
        gemma3(),
        "gemma3.rope.freq_base_swa",
        Meta::Str("10000".into()),
        "not a",
    );
    check(
        "mistyped-gemma3-linear",
        gemma3(),
        "gemma3.rope.scaling.factor",
        Meta::Str("2.0".into()),
        "not a",
    );

    // qwen35
    let qwen35 = || qwen35_kv_fixture(Meta::U32(2));
    config_from_fixture("mistyped-qwen35-base", &qwen35()).expect("qwen35 base loads");
    check(
        "mistyped-qwen35-interval",
        qwen35(),
        "qwen35.full_attention_interval",
        Meta::Str("4".into()),
        "not a",
    );
    check(
        "mistyped-qwen35-nextn-neg",
        qwen35(),
        "qwen35.nextn_predict_layers",
        Meta::I32(-1),
        "negative",
    );

    // llama4
    let llama4 = || {
        arch_fixture(
            "llama4",
            &[
                ("block_count", 1),
                ("embedding_length", 8),
                ("attention.head_count", 2),
                ("feed_forward_length", 16),
                ("expert_count", 4),
                ("expert_used_count", 1),
            ],
        )
    };
    config_from_fixture("mistyped-llama4-base", &llama4()).expect("llama4 base loads");
    check(
        "mistyped-llama4-step",
        llama4(),
        "llama4.interleave_moe_layer_step",
        Meta::Str("1".into()),
        "not a",
    );
    check(
        "mistyped-llama4-swa",
        llama4(),
        "llama4.attention.sliding_window",
        Meta::Str("8192".into()),
        "not a",
    );
    check(
        "mistyped-llama4-scale",
        llama4(),
        "llama4.expert_weights_scale",
        Meta::Str("1.0".into()),
        "not a",
    );

    // deepseek2
    let ds2 = || deepseek2_fixture(DEEPSEEK2_BASE_KEYS);
    config_from_fixture("mistyped-ds2-base", &ds2()).expect("deepseek2 base loads");
    check(
        "mistyped-ds2-groups",
        ds2(),
        "deepseek2.expert_group_count",
        Meta::Str("4".into()),
        "not a",
    );
    check(
        "mistyped-ds2-gating",
        ds2(),
        "deepseek2.expert_gating_func",
        Meta::Str("2".into()),
        "not a",
    );
    check(
        "mistyped-ds2-norm",
        ds2(),
        "deepseek2.expert_weights_norm",
        Meta::U32(1),
        "not a",
    );
    check(
        "mistyped-ds2-temp",
        ds2(),
        "deepseek2.attention.temperature_scale",
        Meta::Str("0.1".into()),
        "not a",
    );
    check(
        "mistyped-ds2-vocab",
        ds2(),
        "deepseek2.vocab_size",
        Meta::Str("154880".into()),
        "not a",
    );
    check(
        "mistyped-ds2-glm47-tokens",
        ds2(),
        "tokenizer.ggml.tokens",
        Meta::Str("not-an-array".into()),
        "not an array",
    );

    // lfm3
    let lfm3 = || {
        let mut m = arch_fixture(
            "lfm3",
            &[
                ("block_count", 4),
                ("embedding_length", 32),
                ("attention.head_count", 4),
                ("feed_forward_length", 16),
                ("attention.sliding_window", 4),
                ("shortconv.l_cache", 4),
            ],
        );
        m.meta.extend([
            (
                "lfm3.attention.head_count_kv".into(),
                Meta::U32Arr(vec![0, 2, 0, 2]),
            ),
            (
                "lfm3.attention.layer_norm_rms_epsilon".into(),
                Meta::F32(1e-5),
            ),
            ("lfm3.rope.freq_base_swa".into(), Meta::F32(1e4)),
            (
                "lfm3.attention.sliding_window_pattern".into(),
                Meta::BoolArr(vec![false, true, false, true]),
            ),
        ]);
        m
    };
    config_from_fixture("mistyped-lfm3-base", &lfm3()).expect("lfm3 base loads");
    check(
        "mistyped-lfm3-causal",
        lfm3(),
        "lfm3.attention.causal",
        Meta::U32(0),
        "not a",
    );
}

/// Narrowing integer metadata (`eos_token_id`, `mask_token_id`, `expert_gating_func`,
/// `expert_group_count`, `expert_group_used_count`) rejects values above `u32::MAX` /
/// `u8::MAX` with an error naming the key and value instead of silently wrapping.
#[test]
fn narrowing_metadata_integers_refuse_overflow() {
    let expect_err = |tag: &str, mut model: SyntheticModel, key: &str, val: Meta, want: &[&str]| {
        model.meta.retain(|(k, _)| k != key);
        model.meta.push((key.to_string(), val));
        let Err(err) = config_from_fixture(tag, &model) else {
            panic!("{tag}: overflowing {key} must be refused");
        };
        let msg = format!("{err:#}");
        for needle in want {
            assert!(
                msg.contains(needle),
                "{tag}: error for {key} missing {needle:?}: {msg}"
            );
        }
    };

    let over32 = u64::from(u32::MAX) + 1;
    let over32_s = over32.to_string();

    // `tokenizer.ggml.eos_token_id` > u32::MAX.
    let qwen3 = arch_fixture(
        "qwen3",
        &[
            ("block_count", 2),
            ("embedding_length", 8),
            ("attention.head_count", 2),
            ("feed_forward_length", 16),
        ],
    );
    expect_err(
        "overflow-eos",
        qwen3,
        "tokenizer.ggml.eos_token_id",
        Meta::U64(over32),
        &["tokenizer.ggml.eos_token_id", &over32_s, "u32::MAX"],
    );

    // `tokenizer.ggml.mask_token_id` > u32::MAX on diffusion-gemma.
    let dg = gemma4_kv_fixture("diffusion-gemma", Meta::U32Arr(vec![2, 1, 2, 1]));
    expect_err(
        "overflow-mask",
        dg,
        "tokenizer.ggml.mask_token_id",
        Meta::U64(over32),
        &["tokenizer.ggml.mask_token_id", &over32_s, "u32::MAX"],
    );

    // `deepseek2.expert_gating_func` > u8::MAX: 257 used to wrap to 1 (Softmax) and succeed,
    // and 256 wrapped to 0 (absent).
    let ds2 = || deepseek2_fixture(DEEPSEEK2_BASE_KEYS);
    expect_err(
        "overflow-ds2-gating-257",
        ds2(),
        "deepseek2.expert_gating_func",
        Meta::U32(257),
        &["deepseek2.expert_gating_func", "257", "u8::MAX"],
    );
    expect_err(
        "overflow-ds2-gating-256",
        ds2(),
        "deepseek2.expert_gating_func",
        Meta::U32(256),
        &["deepseek2.expert_gating_func", "256", "u8::MAX"],
    );

    // `deepseek32.expert_gating_func` > u8::MAX (258 used to wrap to 2 = Sigmoid).
    let mut ds32_keys = DEEPSEEK2_BASE_KEYS.to_vec();
    ds32_keys.extend([
        ("attention.q_lora_rank", 4),
        ("attention.indexer.head_count", 2),
        ("attention.indexer.key_length", 4),
        ("attention.indexer.top_k", 2),
        ("expert_gating_func", 2),
    ]);
    let ds32 = arch_fixture("deepseek32", &ds32_keys);
    expect_err(
        "overflow-ds32-gating-258",
        ds32,
        "deepseek32.expert_gating_func",
        Meta::U32(258),
        &["deepseek32.expert_gating_func", "258", "u8::MAX"],
    );

    // `deepseek2.expert_group_count` and `expert_group_used_count` > u32::MAX.
    expect_err(
        "overflow-ds2-groups",
        ds2(),
        "deepseek2.expert_group_count",
        Meta::U64(over32),
        &["deepseek2.expert_group_count", &over32_s, "u32::MAX"],
    );
    expect_err(
        "overflow-ds2-groups-used",
        ds2(),
        "deepseek2.expert_group_used_count",
        Meta::U64(over32),
        &["deepseek2.expert_group_used_count", &over32_s, "u32::MAX"],
    );
}

#[test]
fn invalid_rope_dimension_count_is_refused() {
    let check = |tag: &str, mut model: SyntheticModel, key: &str, val: Meta, needle: &str| {
        model.meta.retain(|(k, _)| k != key);
        model.meta.push((key.to_string(), val));
        let Err(err) = config_from_fixture(tag, &model) else {
            panic!("{tag}: {key} must be refused");
        };
        let msg = format!("{err:#}");
        assert!(
            msg.contains(key) && msg.contains(needle),
            "{tag}: unexpected error for {key}: {msg}"
        );
    };

    // Standard arch (head_dim = 8 / 2 = 4): 0, odd, and > head_dim are all refused.
    let qwen3 = || {
        arch_fixture(
            "qwen3",
            &[
                ("block_count", 2),
                ("embedding_length", 8),
                ("attention.head_count", 2),
                ("feed_forward_length", 16),
            ],
        )
    };
    check(
        "rope-zero",
        qwen3(),
        "qwen3.rope.dimension_count",
        Meta::U32(0),
        "positive",
    );
    check(
        "rope-odd",
        qwen3(),
        "qwen3.rope.dimension_count",
        Meta::U32(3),
        "even",
    );
    check(
        "rope-over",
        qwen3(),
        "qwen3.rope.dimension_count",
        Meta::U32(6),
        "exceeds head_dim",
    );

    // DeepSeek2 MLA: 0 and odd rope.dimension_count are refused cleanly.
    let ds2 = || deepseek2_fixture(DEEPSEEK2_BASE_KEYS);
    check(
        "ds2-rope-zero",
        ds2(),
        "deepseek2.rope.dimension_count",
        Meta::U32(0),
        "positive",
    );
    check(
        "ds2-rope-odd",
        ds2(),
        "deepseek2.rope.dimension_count",
        Meta::U32(3),
        "even",
    );

    // Gemma4 SWA rope.dimension_count_swa: 0, odd, and > head_dim_swa are refused.
    let g4 = || {
        let mut m = gemma4_kv_fixture("gemma4", Meta::U32Arr(vec![2, 1, 2, 1]));
        m.meta
            .push(("gemma4.attention.key_length_swa".into(), Meta::U32(4)));
        m
    };
    check(
        "g4-swa-rope-zero",
        g4(),
        "gemma4.rope.dimension_count_swa",
        Meta::U32(0),
        "positive",
    );
    check(
        "g4-swa-rope-odd",
        g4(),
        "gemma4.rope.dimension_count_swa",
        Meta::U32(3),
        "even",
    );
    check(
        "g4-swa-rope-over",
        g4(),
        "gemma4.rope.dimension_count_swa",
        Meta::U32(6),
        "exceeds head_dim",
    );
}

#[test]
fn invalid_moe_expert_and_group_counts_are_refused() {
    let check = |tag: &str, mut model: SyntheticModel, overrides: &[(&str, u32)], needle: &str| {
        for &(k, v) in overrides {
            model.meta.retain(|(mk, _)| mk != k);
            model.meta.push((k.to_string(), Meta::U32(v)));
        }
        let Err(err) = config_from_fixture(tag, &model) else {
            panic!("{tag}: overrides {overrides:?} must be refused");
        };
        let msg = format!("{err:#}");
        assert!(msg.contains(needle), "{tag}: unexpected error: {msg}");
    };

    let q3moe = || {
        arch_fixture(
            "qwen3moe",
            &[
                ("block_count", 2),
                ("embedding_length", 8),
                ("attention.head_count", 2),
                ("feed_forward_length", 16),
                ("expert_count", 4),
                ("expert_used_count", 2),
            ],
        )
    };
    check(
        "moe-zero-experts",
        q3moe(),
        &[("qwen3moe.expert_count", 0)],
        "expert_count must be positive",
    );
    check(
        "moe-zero-used",
        q3moe(),
        &[("qwen3moe.expert_used_count", 0)],
        "expert_used_count must be positive",
    );
    check(
        "moe-used-gt-count",
        q3moe(),
        &[("qwen3moe.expert_used_count", 5)],
        "exceeds qwen3moe.expert_count",
    );

    let ds2 = || deepseek2_fixture(DEEPSEEK2_BASE_KEYS);
    // DEEPSEEK2_BASE_KEYS has expert_count = 64.
    check(
        "ds2-groups-not-divisor",
        ds2(),
        &[
            ("deepseek2.expert_group_count", 3),
            ("deepseek2.expert_group_used_count", 1),
        ],
        "not divisible",
    );
    check(
        "ds2-groups-used-zero",
        ds2(),
        &[
            ("deepseek2.expert_group_count", 4),
            ("deepseek2.expert_group_used_count", 0),
        ],
        "must be in 1..=4",
    );
    check(
        "ds2-groups-used-over",
        ds2(),
        &[
            ("deepseek2.expert_group_count", 4),
            ("deepseek2.expert_group_used_count", 5),
        ],
        "must be in 1..=4",
    );
    check(
        "ds2-groups-used-without-groups",
        ds2(),
        &[
            ("deepseek2.expert_group_count", 0),
            ("deepseek2.expert_group_used_count", 2),
        ],
        "without deepseek2.expert_group_count",
    );

    // Valid group configurations load cleanly: (1, 0), (1, 1), and (8, 4).
    for (tag, g, gu) in [
        ("ds2-groups-1-0", 1u32, 0u32),
        ("ds2-groups-1-1", 1, 1),
        ("ds2-groups-8-4", 8, 4),
    ] {
        let mut m = ds2();
        m.meta
            .push(("deepseek2.expert_group_count".into(), Meta::U32(g)));
        m.meta
            .push(("deepseek2.expert_group_used_count".into(), Meta::U32(gu)));
        let cfg = config_from_fixture(tag, &m).expect("valid group config loads");
        let mc = cfg.moe.expect("moe");
        assert_eq!((mc.n_expert_groups, mc.n_expert_groups_used), (g, gu));
    }
}

#[test]
fn can_truncate_to_depth_admits_only_append_only_kv_configs() {
    // Pure append-only KV models: Llama / Qwen3, DeepSeek V2 MLA, DeepSeek V3.2 indexer.
    let llama = Config {
        n_layer: 4,
        ..Default::default()
    };
    assert!(llama.can_truncate_to_depth());

    let qwen3 = Config {
        n_layer: 4,
        qk_norm: true,
        ..Default::default()
    };
    assert!(qwen3.can_truncate_to_depth());

    let deepseek2 = Config {
        n_layer: 4,
        deepseek2: true,
        kv_lora_rank: 512,
        qk_rope_dim: 64,
        ..Default::default()
    };
    assert!(deepseek2.can_truncate_to_depth());

    let deepseek32 = Config {
        n_layer: 4,
        deepseek2: true,
        deepseek32: true,
        kv_lora_rank: 512,
        qk_rope_dim: 64,
        indexer_head_size: 128,
        ..Default::default()
    };
    assert!(deepseek32.can_truncate_to_depth());

    // SWA / ring KV models (Gemma3/4, Mistral SWA, per-layer SWA flags) must return false.
    let gemma_swa = Config {
        n_layer: 6,
        gemma: true,
        swa_window: 1024,
        swa_pattern: 6,
        ..Default::default()
    };
    assert!(!gemma_swa.can_truncate_to_depth());

    let full_swa = Config {
        n_layer: 4,
        swa_window: 4096,
        ..Default::default()
    };
    assert!(!full_swa.can_truncate_to_depth());

    let per_layer_swa = Config {
        n_layer: 2,
        swa_layers: vec![true, false],
        ..Default::default()
    };
    assert!(!per_layer_swa.can_truncate_to_depth());

    // Recurrent DeltaNet (Qwen3.5) must return false.
    let qwen35 = Config {
        n_layer: 4,
        qwen35: true,
        full_attn_interval: 4,
        ..Default::default()
    };
    assert!(!qwen35.can_truncate_to_depth());

    // Short-convolution (LFM3) must return false, even without SWA.
    let lfm3 = Config {
        n_layer: 2,
        lfm3: true,
        shortconv_layers: vec![true, false],
        ..Default::default()
    };
    assert!(!lfm3.can_truncate_to_depth());

    // DeepSeek V4 (compressed layers or SWA) must return false.
    let deepseek4_comp = Config {
        n_layer: 2,
        deepseek4: true,
        compress_ratios: vec![0, 4],
        ..Default::default()
    };
    assert!(!deepseek4_comp.can_truncate_to_depth());

    // DiffusionGemma must return false.
    let diffusion_gemma = Config {
        n_layer: 2,
        gemma4: true,
        diffusion_gemma: true,
        ..Default::default()
    };
    assert!(!diffusion_gemma.can_truncate_to_depth());
}
