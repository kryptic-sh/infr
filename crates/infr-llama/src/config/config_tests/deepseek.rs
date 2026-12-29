//! `config`'s tests of `deepseek.rs`.

use super::super::deepseek::mla_rope_mscale;
use super::*;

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

/// The MLA head dims come from the reference's derivation — `key_length_mla` minus the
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

/// A `mistral4` file's refusals name its own keys and arch, not `deepseek2`'s.
#[test]
fn mistral4_missing_mla_keys_are_refused_under_their_own_prefix() {
    for key in [
        "attention.kv_lora_rank",
        "attention.key_length_mla",
        "attention.value_length_mla",
    ] {
        let keys: Vec<_> = DEEPSEEK2_BASE_KEYS
            .iter()
            .filter(|(k, _)| *k != key)
            .copied()
            .collect();
        let why = refusal(config_from_fixture(
            "m4-no-mla-key",
            &arch_fixture("mistral4", &keys),
        ));
        assert!(why.contains(&format!("mistral4.{key} missing")), "{why:?}");
        assert!(!why.contains("deepseek2"), "{why:?}");
    }
}

/// llama.cpp reads the YaRN ramp corners for every arch, and `mistral4` takes them from the file.
#[test]
fn mistral4_reads_the_yarn_ramp_corners() {
    let parse = |tag: &str, extra: &[(&'static str, u32)]| {
        let mut keys = DEEPSEEK2_BASE_KEYS.to_vec();
        keys.extend_from_slice(extra);
        config_from_fixture(tag, &arch_fixture("mistral4", &keys)).expect("a mistral4 file loads")
    };
    let cfg = parse("m4-beta-default", &[]);
    assert_eq!(
        (cfg.rope_yarn_beta_fast, cfg.rope_yarn_beta_slow),
        (32.0, 1.0)
    );
    let cfg = parse(
        "m4-beta-set",
        &[
            ("rope.scaling.yarn_beta_fast", 16),
            ("rope.scaling.yarn_beta_slow", 2),
        ],
    );
    assert_eq!(
        (cfg.rope_yarn_beta_fast, cfg.rope_yarn_beta_slow),
        (16.0, 2.0)
    );
}

/// `rope.scaling.yarn_ext_factor` / `yarn_attn_factor` as llama.cpp reads them
/// (`llama-context.cpp`): `mistral4` and `deepseek2` both honour the file's values, and an
/// unset (negative or absent) `yarn_ext_factor` resolves to 1 under `yarn` and 0 otherwise.
#[test]
fn mistral4_reads_the_yarn_extrapolation_and_attention_factors() {
    let parse = |arch: &str, tag: &str, ty: &str, factors: &[(&str, f32)]| {
        let mut f = arch_fixture(arch, DEEPSEEK2_BASE_KEYS);
        f.meta.push((
            format!("{arch}.rope.scaling.type"),
            Meta::Str(ty.to_string()),
        ));
        for &(key, v) in factors {
            f.meta
                .push((format!("{arch}.rope.scaling.{key}"), Meta::F32(v)));
        }
        config_from_fixture(tag, &f)
    };
    let read = |arch: &str, tag: &str, ty: &str, factors: &[(&str, f32)]| {
        let cfg = parse(arch, tag, ty, factors).expect("the file loads");
        (cfg.rope_yarn_ext_factor, cfg.rope_yarn_attn_factor)
    };
    let both = [("yarn_ext_factor", 0.5), ("yarn_attn_factor", 1.5)];
    assert_eq!(
        read("mistral4", "m4-ext-unset-yarn", "yarn", &[]),
        (1.0, 1.0)
    );
    assert_eq!(
        read("mistral4", "m4-ext-unset-none", "none", &[]),
        (0.0, 1.0)
    );
    assert_eq!(read("mistral4", "m4-ext-set", "yarn", &both), (0.5, 1.5));
    let negative = [("yarn_ext_factor", -1.0)];
    assert_eq!(
        read("mistral4", "m4-ext-negative", "yarn", &negative),
        (1.0, 1.0)
    );
    assert_eq!(read("deepseek2", "ds2-ext-set", "yarn", &both), (0.5, 1.5));
    let Err(why) = parse(
        "mistral4",
        "m4-ext-inf",
        "yarn",
        &[("yarn_ext_factor", f32::INFINITY)],
    ) else {
        panic!("an infinite yarn_ext_factor must fail");
    };
    assert!(
        format!("{why:#}").contains("mistral4.rope.scaling.yarn_ext_factor"),
        "{why:#}"
    );
}

/// With `yarn_ext_factor` 0 llama.cpp computes no attention factor of its own: ggml's rope takes
/// `yarn_attn_factor · attn_factor`, with or without YaRN; otherwise the key is unread.
#[test]
fn a_zero_extrapolation_factor_takes_the_files_attention_factor() {
    for yarn in [true, false] {
        assert_eq!(
            mla_rope_mscale(false, yarn, 0.0, 1.5, 40.0, 0.707, 2.0),
            3.0,
            "yarn={yarn}"
        );
    }
    assert_eq!(
        mla_rope_mscale(false, true, 0.5, 1.5, 40.0, 0.707, 2.0),
        mla_rope_mscale(false, true, 1.0, 1.0, 40.0, 0.707, 2.0)
    );
    assert_eq!(
        mla_rope_mscale(false, false, 0.5, 1.5, 40.0, 0.707, 2.0),
        2.0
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

/// Gating 3 is softmax-over-selected-weights, which infr has no `MoeGating` for — it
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

/// The YaRN knobs: `rope.scaling.attn_factor`, the ramp corners (`yarn_beta_fast` / `_slow`),
/// `yarn_ext_factor`, and `yarn_attn_factor` are read from the file for `deepseek2` and
/// `deepseek32`, matching `llama_model_base::load_hparams` and `llama-context.cpp`.
#[test]
fn deepseek2_yarn_knobs_match_the_reference() {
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
        let mut model = arch_fixture(arch, &arch_keys);
        model.meta.extend([
            (
                format!("{arch}.rope.scaling.type"),
                Meta::Str("yarn".into()),
            ),
            (
                format!("{arch}.rope.scaling.yarn_ext_factor"),
                Meta::F32(0.5),
            ),
            (
                format!("{arch}.rope.scaling.yarn_attn_factor"),
                Meta::F32(1.5),
            ),
        ]);
        let cfg = config_from_fixture(&format!("{arch}-yarn-set"), &model)
            .unwrap_or_else(|e| panic!("{arch} fixture with YaRN knobs must parse: {e:#}"));
        assert_eq!(cfg.rope_yarn_beta_fast, 16.0, "{arch}");
        assert_eq!(cfg.rope_yarn_beta_slow, 2.0, "{arch}");
        assert_eq!(cfg.rope_yarn_ext_factor, 0.5, "{arch}");
        assert_eq!(cfg.rope_yarn_attn_factor, 1.5, "{arch}");
    }

    // A non-unit `rope.scaling.attn_factor` scales the rotary halves of Q and K
    // (`deepseek2_mla_rope_magnitude_matches_the_reference`).
    keys.push(("rope.scaling.attn_factor", 3));
    let cfg = config_from_fixture("ds2-yarn-af3", &deepseek2_fixture(&keys))
        .expect("rope.scaling.attn_factor = 3 must parse");
    assert_eq!(cfg.rope_attn_factor, 3.0);
    assert_eq!(cfg.mla_rope_magnitude(), 3.0);
}

/// Mistral-converted `deepseek2` files write `rope.scaling.yarn_beta_fast`, `_slow`,
/// `yarn_ext_factor`, and `yarn_attn_factor`: all four are honoured, and when `yarn_ext_factor`
/// is 0, `yarn_attn_factor` sets the rope's attention magnitude alongside `attn_factor`.
#[test]
fn deepseek2_honors_mistral_converted_yarn_keys() {
    let build = |ext: f32| {
        let mut keys = DEEPSEEK2_BASE_KEYS.to_vec();
        keys.push(("rope.scaling.factor", 40));
        keys.push(("rope.scaling.original_context_length", 4096));
        let mut model = deepseek2_fixture(&keys);
        model.meta.extend([
            (
                "deepseek2.rope.scaling.type".to_string(),
                Meta::Str("yarn".into()),
            ),
            (
                "deepseek2.rope.scaling.yarn_beta_fast".to_string(),
                Meta::F32(16.0),
            ),
            (
                "deepseek2.rope.scaling.yarn_beta_slow".to_string(),
                Meta::F32(2.0),
            ),
            (
                "deepseek2.rope.scaling.yarn_ext_factor".to_string(),
                Meta::F32(ext),
            ),
            (
                "deepseek2.rope.scaling.yarn_attn_factor".to_string(),
                Meta::F32(1.5),
            ),
            (
                "deepseek2.rope.scaling.attn_factor".to_string(),
                Meta::F32(1.25),
            ),
        ]);
        model
    };
    let cfg = config_from_fixture("ds2-mistral-yarn", &build(0.5))
        .expect("Mistral-converted deepseek2 YaRN file must parse");
    assert!(cfg.rope_scaling_yarn);
    assert_eq!(cfg.rope_scaling_factor, 40.0);
    assert_eq!(cfg.rope_scaling_orig_ctx, 4096);
    assert_eq!(cfg.rope_yarn_beta_fast, 16.0);
    assert_eq!(cfg.rope_yarn_beta_slow, 2.0);
    assert_eq!(cfg.rope_yarn_ext_factor, 0.5);
    assert_eq!(cfg.rope_yarn_attn_factor, 1.5);
    assert_eq!(cfg.rope_attn_factor, 1.25);

    let no_ramp = config_from_fixture("ds2-mistral-yarn-ext0", &build(0.0))
        .expect("Mistral-converted deepseek2 YaRN file with ext_factor 0 must parse");
    assert_eq!(no_ramp.rope_yarn_ext_factor, 0.0);
    assert_eq!(no_ramp.mla_rope_magnitude(), 1.5 * 1.25);
}

/// When `rope.scaling.yarn_beta_fast` / `_slow`, `yarn_ext_factor`, `yarn_attn_factor`, and
/// `attn_factor` are omitted on `deepseek2` or `deepseek32`, llama.cpp's defaults stay unchanged.
#[test]
fn deepseek2_omitted_yarn_keys_keep_reference_defaults() {
    for arch in ["deepseek2", "deepseek32"] {
        let mut keys = DEEPSEEK2_BASE_KEYS.to_vec();
        if arch == "deepseek32" {
            keys.extend([
                ("expert_gating_func", 2),
                ("attention.q_lora_rank", 1536),
                ("attention.indexer.head_count", 64),
                ("attention.indexer.key_length", 128),
                ("attention.indexer.top_k", 2048),
            ]);
        }
        let plain = config_from_fixture(
            &format!("{arch}-yarn-omit-plain"),
            &arch_fixture(arch, &keys),
        )
        .unwrap_or_else(|e| panic!("{arch} default fixture must parse: {e:#}"));
        assert!(!plain.rope_scaling_yarn, "{arch}");
        assert_eq!(plain.rope_attn_factor, 1.0, "{arch}");
        assert_eq!(plain.rope_yarn_beta_fast, 32.0, "{arch}");
        assert_eq!(plain.rope_yarn_beta_slow, 1.0, "{arch}");
        assert_eq!(plain.rope_yarn_ext_factor, 0.0, "{arch}");
        assert_eq!(plain.rope_yarn_attn_factor, 1.0, "{arch}");

        let mut yarn_model = arch_fixture(arch, &keys);
        yarn_model.meta.extend([
            (
                format!("{arch}.rope.scaling.type"),
                Meta::Str("yarn".into()),
            ),
            (format!("{arch}.rope.scaling.factor"), Meta::F32(40.0)),
        ]);
        let yarn = config_from_fixture(&format!("{arch}-yarn-omit-yarn"), &yarn_model)
            .unwrap_or_else(|e| panic!("{arch} yarn fixture must parse: {e:#}"));
        assert!(yarn.rope_scaling_yarn, "{arch}");
        assert_eq!(yarn.rope_attn_factor, 1.0, "{arch}");
        assert_eq!(yarn.rope_yarn_beta_fast, 32.0, "{arch}");
        assert_eq!(yarn.rope_yarn_beta_slow, 1.0, "{arch}");
        assert_eq!(yarn.rope_yarn_ext_factor, 1.0, "{arch}");
        assert_eq!(yarn.rope_yarn_attn_factor, 1.0, "{arch}");
    }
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

    assert_eq!(mla_rope_mscale(true, true, 1.0, 1.0, 40.0, 0.707, 1.0), 1.0);
    assert_eq!(
        mla_rope_mscale(true, true, 1.0, 1.0, 1.0, 0.0, 1.0),
        1.0,
        "no stretch, no magnitude"
    );
    assert_eq!(mla_rope_mscale(true, false, 0.0, 1.0, 40.0, 0.0, 2.0), 2.0);
}

/// `llama-context.cpp`'s YaRN attention factor is keyed on the arch string: its
/// `mscale = mscale_all_dims` special case is `LLM_ARCH_DEEPSEEK2`'s alone, so a `deepseek32` or
/// `mistral4` file with a multiplier other than 1 keeps the ratio
/// `get_mscale(f, 1) / get_mscale(f, m)`, in the rope magnitude and in the score scale both. The
/// expected values are that formula in f64; V3.2's own multiplier (1) and the no-stretch case
/// agree with `deepseek2` exactly.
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
    let got = yarn_mscale_ratio(false, 40.0, 0.707);
    assert!(
        ((f64::from(got) - want) / want).abs() < 1e-6,
        "global/generic rule at 0.707: {got} against {want}"
    );
    assert!(want > 1.08, "the ratio must be one a test can see: {want}");
    assert_eq!(
        mla_rope_mscale(false, true, 1.0, 1.0, 40.0, 0.707, 2.0),
        got * 2.0,
        "the magnitude is the ratio times rope.scaling.attn_factor"
    );

    assert_eq!(yarn_mscale_ratio(true, 40.0, 0.707), 1.0, "deepseek2");
    for deepseek2_arch in [false, true] {
        assert_eq!(
            yarn_mscale_ratio(deepseek2_arch, 40.0, 1.0),
            1.0,
            "V3.2's 1"
        );
        assert_eq!(
            yarn_mscale_ratio(deepseek2_arch, 1.0, 0.707),
            1.0,
            "no stretch"
        );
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

/// llama.cpp defaults `expert_weights_scale` to 0 and skips the multiply for 0, so an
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

/// `load_hparams` reads an absent or zero factor as no scaling; a negative or non-finite one has
/// no logarithm to scale the scores by, also with `yarn_ext_factor` 0, where the magnitude
/// never reads it.
#[test]
fn an_mla_rope_factor_that_is_not_finite_and_positive_is_refused_by_name() {
    for arch in ["deepseek2", "mistral4"] {
        for key in ["rope.scaling.factor", "rope.scale_linear"] {
            for (i, v) in [f32::INFINITY, f32::NAN, -4.0, 1e-39]
                .into_iter()
                .enumerate()
            {
                let mut f = arch_fixture(arch, DEEPSEEK2_BASE_KEYS);
                f.meta.extend([
                    (
                        format!("{arch}.rope.scaling.type"),
                        Meta::Str("yarn".into()),
                    ),
                    (
                        format!("{arch}.rope.scaling.yarn_ext_factor"),
                        Meta::F32(0.0),
                    ),
                    (format!("{arch}.{key}"), Meta::F32(v)),
                ]);
                let tag = format!("mla-factor-{arch}-{}-{i}", key.len());
                let why = refusal(config_from_fixture(&tag, &f));
                assert!(
                    why.contains(&format!("{arch}.{key} = ")) && why.contains("finite positive"),
                    "{arch} {key} {v}: {why:?}"
                );
            }
        }
    }
}

/// On the `deepseek2` arch string the magnitude ignores `yarn_log_multiplier`, which the score
/// scale squares.
#[test]
fn an_mla_score_scale_that_overflows_is_refused() {
    let mut f = arch_fixture("deepseek2", DEEPSEEK2_BASE_KEYS);
    f.meta.extend([
        (
            "deepseek2.rope.scaling.type".to_string(),
            Meta::Str("yarn".into()),
        ),
        ("deepseek2.rope.scaling.factor".to_string(), Meta::F32(40.0)),
        (
            "deepseek2.rope.scaling.yarn_log_multiplier".to_string(),
            Meta::F32(1e30),
        ),
    ]);
    let why = refusal(config_from_fixture("mla-score-overflow", &f));
    assert!(
        why.contains("attention scores") && why.contains("yarn_log_multiplier"),
        "{why:?}"
    );
}

/// llama.cpp scales nothing under type `none`, so its factor is not judged; it reads `linear`,
/// and an absent type as `linear`, with the factor.
#[test]
fn an_mla_rope_factor_is_checked_only_where_the_type_uses_it() {
    let parse = |tag: &str, ty: Option<&str>| {
        let mut f = arch_fixture("deepseek2", DEEPSEEK2_BASE_KEYS);
        if let Some(ty) = ty {
            f.meta.push((
                "deepseek2.rope.scaling.type".to_string(),
                Meta::Str(ty.to_string()),
            ));
        }
        f.meta
            .push(("deepseek2.rope.scaling.factor".to_string(), Meta::F32(-4.0)));
        config_from_fixture(tag, &f)
    };
    parse("mla-factor-none", Some("none")).expect("type none never reads the factor");
    for (tag, ty) in [
        ("mla-factor-linear", Some("linear")),
        ("mla-factor-absent", None),
    ] {
        let why = refusal(parse(tag, ty));
        assert!(why.contains("finite positive"), "{ty:?}: {why:?}");
    }
}

/// `deepseek2` splits trailing NextN/MTP blocks off `block_count` (`n_layer = block_count -
/// nextn_predict_layers`), preserves GLM 4.7 Lite's trunk-depth sigmoid rule, and refuses
/// invalid/degenerate counts (`nextn_predict_layers >= block_count` or negative).
#[test]
fn deepseek2_nextn_predict_layers_splits_trunk_and_refuses_invalid() {
    for n_nextn in [1u32, 2] {
        let mut keys = deepseek2_keys_with(&[("block_count", 27 + n_nextn)]);
        keys.push(("nextn_predict_layers", n_nextn));
        let cfg = config_from_fixture(&format!("ds2-nextn-{n_nextn}"), &deepseek2_fixture(&keys))
            .expect("deepseek2 with nextn_predict_layers must parse");
        assert_eq!(cfg.n_layer, 27);
        assert_eq!(cfg.n_layer_nextn, n_nextn as usize);
    }

    // GLM 4.7 Lite shipped with `block_count = 48` and `nextn_predict_layers = 1`: its trunk is
    // 47 layers, so `glm47_lite` still detects Sigmoid routing without `expert_gating_func`.
    let mut glm_keys = deepseek2_keys_with(&[("block_count", 48)]);
    glm_keys.push(("nextn_predict_layers", 1));
    let mut glm_model = deepseek2_fixture(&glm_keys);
    glm_model
        .meta
        .push(("deepseek2.vocab_size".into(), Meta::U32(154_880)));
    let glm_cfg =
        config_from_fixture("ds2-glm47-nextn", &glm_model).expect("GLM 4.7 Lite with MTP parses");
    assert_eq!((glm_cfg.n_layer, glm_cfg.n_layer_nextn), (47, 1));
    assert_eq!(
        glm_cfg.moe.expect("GLM 4.7 Lite has MoE").gating,
        infr_core::graph::MoeGating::Sigmoid
    );

    // Invalid counts: `nextn_predict_layers >= block_count` and negative values are refused.
    for (tag, block_count, nextn) in [
        ("ds2-nextn-eq", 4u32, 4u32),
        ("ds2-nextn-gt", 4, 5),
        ("ds2-nextn-one-eq", 1, 1),
    ] {
        let mut keys = deepseek2_keys_with(&[("block_count", block_count)]);
        keys.push(("nextn_predict_layers", nextn));
        let why = refusal(config_from_fixture(tag, &deepseek2_fixture(&keys)));
        assert!(
            why.contains(&format!(
                "nextn_predict_layers={nextn} must be < block_count={block_count}"
            )),
            "{tag}: {why}"
        );
    }

    let mut neg = deepseek2_fixture(DEEPSEEK2_BASE_KEYS);
    neg.meta
        .push(("deepseek2.nextn_predict_layers".into(), Meta::I32(-1)));
    let why = refusal(config_from_fixture("ds2-nextn-neg", &neg));
    assert!(why.contains("negative"), "{why}");
}

/// Complete minimal `deepseek2` GGUF with `n_trunk = 2` (layer 0 dense, layer 1 MoE + shared
/// expert) and `n_nextn` trailing NextN blocks carrying `blk.{l}.*` and `nextn.*` tensors.
fn deepseek2_with_nextn_gguf(n_nextn: usize) -> SyntheticModel {
    let (ne, nh, qk_nope, qk_rope, kv_lora, v_hd, nff, vocab) = (32, 2, 16, 16, 16, 16, 32, 16);
    let q_hd = qk_nope + qk_rope;
    let n_trunk = 2usize;
    let n_all = n_trunk + n_nextn;
    let (n_expert, n_used, n_ff_exp, n_shared) = (4, 2, 16, 1);

    let mut meta = vec![
        ("general.architecture".into(), Meta::Str("deepseek2".into())),
        ("deepseek2.block_count".into(), Meta::U32(n_all as u32)),
        ("deepseek2.embedding_length".into(), Meta::U32(ne as u32)),
        (
            "deepseek2.feed_forward_length".into(),
            Meta::U32(nff as u32),
        ),
        (
            "deepseek2.attention.head_count".into(),
            Meta::U32(nh as u32),
        ),
        (
            "deepseek2.attention.head_count_kv".into(),
            Meta::U32(nh as u32),
        ),
        (
            "deepseek2.attention.key_length_mla".into(),
            Meta::U32(q_hd as u32),
        ),
        (
            "deepseek2.attention.value_length_mla".into(),
            Meta::U32(v_hd as u32),
        ),
        (
            "deepseek2.attention.kv_lora_rank".into(),
            Meta::U32(kv_lora as u32),
        ),
        (
            "deepseek2.rope.dimension_count".into(),
            Meta::U32(qk_rope as u32),
        ),
        ("deepseek2.context_length".into(), Meta::U32(64)),
        ("deepseek2.leading_dense_block_count".into(), Meta::U32(1)),
        ("deepseek2.expert_count".into(), Meta::U32(n_expert as u32)),
        (
            "deepseek2.expert_used_count".into(),
            Meta::U32(n_used as u32),
        ),
        (
            "deepseek2.expert_feed_forward_length".into(),
            Meta::U32(n_ff_exp as u32),
        ),
        (
            "deepseek2.expert_shared_count".into(),
            Meta::U32(n_shared as u32),
        ),
        ("deepseek2.expert_gating_func".into(), Meta::U32(2)),
        ("deepseek2.expert_weights_norm".into(), Meta::Bool(true)),
        ("deepseek2.expert_weights_scale".into(), Meta::F32(1.0)),
        (
            "deepseek2.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(1e-5),
        ),
        ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
        (
            "tokenizer.ggml.tokens".into(),
            Meta::StrArr((0..vocab).map(|i| format!("t{i}")).collect()),
        ),
        ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
    ];
    if n_nextn > 0 {
        meta.push((
            "deepseek2.nextn_predict_layers".into(),
            Meta::U32(n_nextn as u32),
        ));
    }

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![ne, vocab], Fill::Rand(0.1)),
        TensorSpec::new("output_norm.weight", vec![ne], Fill::Gain),
        TensorSpec::new("output.weight", vec![ne, vocab], Fill::Rand(0.1)),
    ];
    for l in 0..n_trunk {
        let p = |s: &str| format!("blk.{l}.{s}");
        tensors.extend([
            TensorSpec::new(p("attn_norm.weight"), vec![ne], Fill::Gain),
            TensorSpec::new(p("attn_q.weight"), vec![ne, nh * q_hd], Fill::Rand(0.1)),
            TensorSpec::new(
                p("attn_kv_a_mqa.weight"),
                vec![ne, kv_lora + qk_rope],
                Fill::Rand(0.1),
            ),
            TensorSpec::new(p("attn_kv_a_norm.weight"), vec![kv_lora], Fill::Gain),
            TensorSpec::new(
                p("attn_k_b.weight"),
                vec![qk_nope, kv_lora, nh],
                Fill::Rand(0.1),
            ),
            TensorSpec::new(
                p("attn_v_b.weight"),
                vec![kv_lora, v_hd, nh],
                Fill::Rand(0.1),
            ),
            TensorSpec::new(
                p("attn_output.weight"),
                vec![nh * v_hd, ne],
                Fill::Rand(0.1),
            ),
            TensorSpec::new(p("ffn_norm.weight"), vec![ne], Fill::Gain),
        ]);
        if l == 0 {
            tensors.extend([
                TensorSpec::new(p("ffn_gate.weight"), vec![ne, nff], Fill::Rand(0.1)),
                TensorSpec::new(p("ffn_up.weight"), vec![ne, nff], Fill::Rand(0.1)),
                TensorSpec::new(p("ffn_down.weight"), vec![nff, ne], Fill::Rand(0.1)),
            ]);
        } else {
            tensors.extend([
                TensorSpec::new(
                    p("ffn_gate_inp.weight"),
                    vec![ne, n_expert],
                    Fill::Rand(0.1),
                ),
                TensorSpec::new(
                    p("ffn_gate_exps.weight"),
                    vec![ne, n_ff_exp, n_expert],
                    Fill::Rand(0.1),
                ),
                TensorSpec::new(
                    p("ffn_up_exps.weight"),
                    vec![ne, n_ff_exp, n_expert],
                    Fill::Rand(0.1),
                ),
                TensorSpec::new(
                    p("ffn_down_exps.weight"),
                    vec![n_ff_exp, ne, n_expert],
                    Fill::Rand(0.1),
                ),
                TensorSpec::new(
                    p("ffn_gate_shexp.weight"),
                    vec![ne, n_ff_exp * n_shared],
                    Fill::Rand(0.1),
                ),
                TensorSpec::new(
                    p("ffn_up_shexp.weight"),
                    vec![ne, n_ff_exp * n_shared],
                    Fill::Rand(0.1),
                ),
                TensorSpec::new(
                    p("ffn_down_shexp.weight"),
                    vec![n_ff_exp * n_shared, ne],
                    Fill::Rand(0.1),
                ),
                TensorSpec::new(p("exp_probs_b.bias"), vec![n_expert], Fill::Rand(0.05)),
            ]);
        }
    }
    for l in n_trunk..n_all {
        let p = |s: &str| format!("blk.{l}.{s}");
        tensors.extend([
            TensorSpec::new(p("attn_norm.weight"), vec![ne], Fill::Gain),
            TensorSpec::new(
                p("ffn_gate_exps.weight"),
                vec![ne, n_ff_exp, n_expert],
                Fill::Rand(0.1),
            ),
            TensorSpec::new(p("nextn.eh_proj.weight"), vec![2 * ne, ne], Fill::Rand(0.1)),
            TensorSpec::new(p("nextn.enorm.weight"), vec![ne], Fill::Gain),
            TensorSpec::new(p("nextn.hnorm.weight"), vec![ne], Fill::Gain),
            TensorSpec::new(p("nextn.shared_head_norm.weight"), vec![ne], Fill::Gain),
            TensorSpec::new(
                p("nextn.embed_tokens.weight"),
                vec![ne, vocab],
                Fill::Rand(0.1),
            ),
            TensorSpec::new(
                p("nextn.shared_head_head.weight"),
                vec![ne, vocab],
                Fill::Rand(0.1),
            ),
        ]);
    }
    if n_nextn > 0 {
        tensors.push(TensorSpec::new(
            "nextn.embed_tokens.weight",
            vec![ne, vocab],
            Fill::Rand(0.1),
        ));
    }
    SyntheticModel { meta, tensors }
}

/// A `deepseek2` GGUF with `nextn_predict_layers > 0` and trailing NextN tensors parses with
/// `n_layer = block_count - nextn_predict_layers`, loads cleanly, and runs the trunk forward to
/// the exact same logits as the NextN-free baseline.
#[test]
fn deepseek2_nextn_layers_load_and_run_forward_cleanly() {
    let ec = std::sync::Arc::new(crate::EngineConfig::default());
    let prompt = [1u32, 4, 7];

    let base_tmp = TempGguf::write("ds2-nextn-base", &deepseek2_with_nextn_gguf(0));
    let base =
        crate::SeamModel::load_with(base_tmp.path(), None, ec.clone()).expect("base model loads");
    assert_eq!((base.config().n_layer, base.config().n_layer_nextn), (2, 0));
    let base_logits = base
        .prefill_logits_cpu(&prompt)
        .expect("base model CPU prefill");
    assert!(base_logits.iter().all(|v| v.is_finite()));

    for n_nextn in [1usize, 2] {
        let tmp = TempGguf::write(
            &format!("ds2-nextn-run-{n_nextn}"),
            &deepseek2_with_nextn_gguf(n_nextn),
        );
        let model =
            crate::SeamModel::load_with(tmp.path(), None, ec.clone()).expect("nextn model loads");
        assert_eq!(
            (model.config().n_layer, model.config().n_layer_nextn),
            (2, n_nextn)
        );
        let logits = model
            .prefill_logits_cpu(&prompt)
            .expect("nextn model CPU prefill");
        assert_eq!(
            logits, base_logits,
            "nextn_predict_layers={n_nextn} must skip trailing blocks without altering trunk logits"
        );
        let generated = model
            .generate_cpu_ids(&prompt, 1, |_| {})
            .expect("nextn model CPU decode");
        assert_eq!(generated.len(), 1);
    }
}
