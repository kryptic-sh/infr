//! `config`'s tests of `rope.rs`.

use super::*;
use crate::yarn::{YARN_BETA_FAST, YARN_BETA_SLOW, YARN_EXT_FACTOR, yarn_freq_divisors};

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
            log_mul: 0.0,
            attn_override: 1.0,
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

/// llama.cpp's `n_ctx_orig_yarn` falls back to the trained context when the file's
/// `original_context_length` is zero, on every arch that reads it.
#[test]
fn a_zero_original_context_length_is_the_trained_context() {
    let files = [
        ("deepseek2", arch_fixture("deepseek2", DEEPSEEK2_BASE_KEYS)),
        ("mistral4", arch_fixture("mistral4", DEEPSEEK2_BASE_KEYS)),
        ("deepseek4", super::bounds::deepseek4(&[])),
    ];
    for (arch, mut f) in files {
        let keys = [
            format!("{arch}.context_length"),
            format!("{arch}.rope.scaling.original_context_length"),
        ];
        f.meta.retain(|(k, _)| !keys.contains(k));
        let [context, original] = keys;
        f.meta
            .extend([(context, Meta::U32(16384)), (original, Meta::U32(0))]);
        let cfg = config_from_fixture(&format!("orig-zero-{arch}"), &f).expect("loads");
        assert_eq!(cfg.rope_scaling_orig_ctx, 16384, "{arch}");
    }
}

fn replace_meta(model: &mut SyntheticModel, key: &str, value: Meta) {
    model.meta.retain(|(k, _)| k != key);
    model.meta.push((key.to_string(), value));
}

fn gpt_oss_fixture() -> SyntheticModel {
    let mut model = arch_fixture(
        "gpt-oss",
        &[
            ("block_count", 1),
            ("embedding_length", 8),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 1),
            ("feed_forward_length", 16),
            ("expert_count", 4),
            ("expert_used_count", 2),
            ("expert_feed_forward_length", 16),
            ("attention.sliding_window", 4),
        ],
    );
    model.meta.extend([
        (
            "gpt-oss.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(1e-5),
        ),
        ("gpt-oss.rope.freq_base".into(), Meta::F32(150_000.0)),
    ]);
    model.tensors.extend([
        TensorSpec::new("output.weight", vec![8, 1], Fill::Exact(vec![0.0; 8])),
        TensorSpec::new("blk.0.attn_output.bias", vec![8], Fill::Exact(vec![0.0; 8])),
        TensorSpec::new(
            "blk.0.attn_sinks.weight",
            vec![2],
            Fill::Exact(vec![0.0; 2]),
        ),
        TensorSpec::new(
            "blk.0.ffn_gate_inp.bias",
            vec![4],
            Fill::Exact(vec![0.0; 4]),
        ),
        TensorSpec::new(
            "blk.0.ffn_gate_exps.bias",
            vec![16, 4],
            Fill::Exact(vec![0.0; 64]),
        ),
        TensorSpec::new(
            "blk.0.ffn_up_exps.bias",
            vec![16, 4],
            Fill::Exact(vec![0.0; 64]),
        ),
        TensorSpec::new(
            "blk.0.ffn_down_exps.bias",
            vec![8, 4],
            Fill::Exact(vec![0.0; 32]),
        ),
    ]);
    model
}

fn mistral3_fixture() -> SyntheticModel {
    let mut model = arch_fixture(
        "mistral3",
        &[
            ("block_count", 1),
            ("embedding_length", 8),
            ("attention.head_count", 2),
            ("feed_forward_length", 16),
        ],
    );
    model.meta.push((
        "mistral3.attention.layer_norm_rms_epsilon".into(),
        Meta::F32(1e-5),
    ));
    model
}

fn lfm3_fixture() -> SyntheticModel {
    let mut model = arch_fixture(
        "lfm3",
        &[
            ("block_count", 2),
            ("embedding_length", 8),
            ("attention.head_count", 2),
            ("feed_forward_length", 16),
            ("attention.sliding_window", 4),
            ("shortconv.l_cache", 4),
        ],
    );
    model.meta.extend([
        (
            "lfm3.attention.head_count_kv".into(),
            Meta::U32Arr(vec![0, 1]),
        ),
        (
            "lfm3.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(1e-5),
        ),
        ("lfm3.rope.freq_base_swa".into(), Meta::F32(1e4)),
        (
            "lfm3.attention.sliding_window_pattern".into(),
            Meta::BoolArr(vec![false, true]),
        ),
    ]);
    model
}

fn gemma3_fixture() -> SyntheticModel {
    arch_fixture(
        "gemma3",
        &[
            ("block_count", 2),
            ("embedding_length", 8),
            ("attention.head_count", 2),
            ("feed_forward_length", 16),
            ("attention.sliding_window", 4),
        ],
    )
}

fn qwen3_fixture() -> SyntheticModel {
    arch_fixture(
        "qwen3",
        &[
            ("block_count", 1),
            ("embedding_length", 8),
            ("attention.head_count", 2),
            ("feed_forward_length", 16),
        ],
    )
}

/// Every arch that applies a RoPE scaling factor refuses non-finite, negative, or subnormal
/// factors with a non-finite reciprocal by exact key name (`rope.scaling.factor`, else
/// `rope.scale_linear`), while `type = "none"` does not falsely reject unused factors and valid
/// positive factors load.
#[test]
fn a_non_positive_or_non_finite_rope_scaling_factor_is_refused_by_key() {
    type ScaleCase = (&'static str, fn() -> SyntheticModel, Option<&'static str>);
    let cases: &[ScaleCase] = &[
        (
            "qwen2",
            || {
                arch_fixture(
                    "qwen2",
                    &[
                        ("block_count", 1),
                        ("embedding_length", 8),
                        ("attention.head_count", 2),
                        ("feed_forward_length", 16),
                    ],
                )
            },
            Some("yarn"),
        ),
        ("qwen3", qwen3_fixture, Some("yarn")),
        (
            "qwen3moe",
            || {
                arch_fixture(
                    "qwen3moe",
                    &[
                        ("block_count", 1),
                        ("embedding_length", 8),
                        ("attention.head_count", 2),
                        ("feed_forward_length", 16),
                        ("expert_count", 4),
                        ("expert_used_count", 2),
                    ],
                )
            },
            Some("yarn"),
        ),
        ("gpt-oss", gpt_oss_fixture, Some("yarn")),
        ("mistral3", mistral3_fixture, Some("yarn")),
        ("gemma3", gemma3_fixture, Some("linear")),
        ("gemma3", gemma3_fixture, None),
        ("deepseek4", || super::bounds::deepseek4(&[]), Some("yarn")),
        (
            "deepseek4",
            || super::bounds::deepseek4(&[]),
            Some("linear"),
        ),
        ("deepseek4", || super::bounds::deepseek4(&[]), None),
    ];

    let bad_factors: &[(&str, Meta)] = &[
        ("neg", Meta::F32(-4.0)),
        ("nan", Meta::F32(f32::NAN)),
        ("inf", Meta::F32(f32::INFINITY)),
        ("neginf", Meta::F32(f32::NEG_INFINITY)),
        ("subnormal", Meta::F32(1e-39)),
    ];

    for (idx, (arch, make_model, ty)) in cases.iter().enumerate() {
        let valid_tag = format!("scale-valid-{arch}-{idx}");
        let mut valid = make_model();
        if let Some(ty) = ty {
            replace_meta(
                &mut valid,
                &format!("{arch}.rope.scaling.type"),
                Meta::Str((*ty).into()),
            );
        }
        replace_meta(
            &mut valid,
            &format!("{arch}.rope.scaling.factor"),
            Meta::F32(4.0),
        );
        let cfg = config_from_fixture(&valid_tag, &valid)
            .unwrap_or_else(|e| panic!("{valid_tag} valid factor must load: {e:#}"));
        if *arch == "gemma3" {
            assert_eq!(cfg.rope_linear_factor, 4.0);
        } else {
            assert_eq!(cfg.rope_scaling_factor, 4.0);
        }

        // `type = "none"` does not falsely reject an unused factor.
        let mut none_model = make_model();
        replace_meta(
            &mut none_model,
            &format!("{arch}.rope.scaling.type"),
            Meta::Str("none".into()),
        );
        replace_meta(
            &mut none_model,
            &format!("{arch}.rope.scaling.factor"),
            Meta::F32(-4.0),
        );
        config_from_fixture(&format!("scale-none-{arch}-{idx}"), &none_model)
            .unwrap_or_else(|e| panic!("{arch} type=none must ignore unused factor: {e:#}"));

        for key_suffix in ["rope.scaling.factor", "rope.scale_linear"] {
            let full_key = format!("{arch}.{key_suffix}");
            for (bad_name, bad_val) in bad_factors {
                let mut m = make_model();
                if let Some(ty) = ty {
                    replace_meta(
                        &mut m,
                        &format!("{arch}.rope.scaling.type"),
                        Meta::Str((*ty).into()),
                    );
                }
                replace_meta(&mut m, &full_key, bad_val.clone());
                let tag = format!("scale-bad-{arch}-{idx}-{}-{bad_name}", key_suffix.len());
                let why = refusal(config_from_fixture(&tag, &m));
                assert!(
                    why.contains(&full_key) && why.contains("finite positive"),
                    "{tag}: expected {full_key} and finite positive, got {why:?}"
                );
            }
        }
    }
}

/// Every RoPE frequency base key (`rope.freq_base`, `rope.freq_base_swa`, and deepseek4's
/// `attention.compress_rope_freq_base`) refuses zero, negative, NaN, and Inf values by key name,
/// while valid positive bases load.
#[test]
fn a_non_positive_or_non_finite_rope_freq_base_is_refused_by_key() {
    let bad_bases: &[(&str, Meta)] = &[
        ("zero", Meta::F32(0.0)),
        ("neg", Meta::F32(-10_000.0)),
        ("nan", Meta::F32(f32::NAN)),
        ("inf", Meta::F32(f32::INFINITY)),
        ("neginf", Meta::F32(f32::NEG_INFINITY)),
    ];

    type ArchModel = (&'static str, fn() -> SyntheticModel);
    let freq_base_models: &[ArchModel] = &[
        ("qwen3", qwen3_fixture),
        ("gpt-oss", gpt_oss_fixture),
        ("gemma3", gemma3_fixture),
        ("lfm3", lfm3_fixture),
        ("deepseek2", || deepseek2_fixture(DEEPSEEK2_BASE_KEYS)),
        ("deepseek4", || super::bounds::deepseek4(&[])),
    ];

    for (arch, make_model) in freq_base_models {
        let key = format!("{arch}.rope.freq_base");
        let mut valid = make_model();
        replace_meta(&mut valid, &key, Meta::F32(50_000.0));
        let cfg = config_from_fixture(&format!("base-valid-{arch}"), &valid)
            .unwrap_or_else(|e| panic!("{arch} valid freq_base must load: {e:#}"));
        assert_eq!(cfg.rope_theta, 50_000.0);

        for (bad_name, bad_val) in bad_bases {
            let mut m = make_model();
            replace_meta(&mut m, &key, bad_val.clone());
            let tag = format!("base-bad-{arch}-{bad_name}");
            let why = refusal(config_from_fixture(&tag, &m));
            assert!(
                why.contains(&key) && why.contains("finite positive"),
                "{tag}: expected {key} and finite positive, got {why:?}"
            );
        }
    }

    let swa_models: &[ArchModel] = &[
        ("gemma3", gemma3_fixture),
        ("gpt-oss", gpt_oss_fixture),
        ("lfm3", lfm3_fixture),
        ("gemma4", || {
            gemma4_kv_fixture("gemma4", Meta::U32Arr(vec![2, 1, 2, 1]))
        }),
    ];

    for (arch, make_model) in swa_models {
        let key = format!("{arch}.rope.freq_base_swa");
        let mut valid = make_model();
        let valid_swa = if *arch == "gpt-oss" {
            150_000.0
        } else {
            20_000.0
        };
        replace_meta(&mut valid, &key, Meta::F32(valid_swa));
        let cfg = config_from_fixture(&format!("swabase-valid-{arch}"), &valid)
            .unwrap_or_else(|e| panic!("{arch} valid freq_base_swa must load: {e:#}"));
        assert_eq!(cfg.swa_rope_theta, valid_swa);

        for (bad_name, bad_val) in bad_bases {
            let mut m = make_model();
            replace_meta(&mut m, &key, bad_val.clone());
            let tag = format!("swabase-bad-{arch}-{bad_name}");
            let why = refusal(config_from_fixture(&tag, &m));
            assert!(
                why.contains(&key) && why.contains("finite positive"),
                "{tag}: expected {key} and finite positive, got {why:?}"
            );
        }
    }

    let compress_key = "deepseek4.attention.compress_rope_freq_base";
    for (bad_name, bad_val) in bad_bases {
        let mut m = super::bounds::deepseek4(&[]);
        replace_meta(&mut m, compress_key, bad_val.clone());
        let tag = format!("compress-base-bad-{bad_name}");
        let why = refusal(config_from_fixture(&tag, &m));
        assert!(
            why.contains(compress_key) && why.contains("finite positive"),
            "{tag}: expected {compress_key} and finite positive, got {why:?}"
        );
    }
}

/// Every loaded norm epsilon (`attention.layer_norm_rms_epsilon` and
/// `attention.layer_norm_epsilon`) refuses zero, negative, NaN, and Inf values by key name,
/// while valid positive epsilons load.
#[test]
fn a_non_positive_or_non_finite_norm_epsilon_is_refused_by_key() {
    let bad_eps: &[(&str, Meta)] = &[
        ("zero", Meta::F32(0.0)),
        ("neg", Meta::F32(-1e-5)),
        ("nan", Meta::F32(f32::NAN)),
        ("inf", Meta::F32(f32::INFINITY)),
        ("neginf", Meta::F32(f32::NEG_INFINITY)),
    ];

    type ArchModel = (&'static str, fn() -> SyntheticModel);
    let rms_models: &[ArchModel] = &[
        ("qwen3", qwen3_fixture),
        ("gpt-oss", gpt_oss_fixture),
        ("gemma3", gemma3_fixture),
        ("lfm3", lfm3_fixture),
        ("qwen35", || qwen35_kv_fixture(Meta::U32(2))),
        ("deepseek2", || deepseek2_fixture(DEEPSEEK2_BASE_KEYS)),
        ("deepseek4", || super::bounds::deepseek4(&[])),
    ];

    for (arch, make_model) in rms_models {
        let key = format!("{arch}.attention.layer_norm_rms_epsilon");
        let mut valid = make_model();
        replace_meta(&mut valid, &key, Meta::F32(2e-6));
        let cfg = config_from_fixture(&format!("rmseps-valid-{arch}"), &valid)
            .unwrap_or_else(|e| panic!("{arch} valid rms_eps must load: {e:#}"));
        assert_eq!(cfg.rms_eps, 2e-6);

        for (bad_name, bad_val) in bad_eps {
            let mut m = make_model();
            replace_meta(&mut m, &key, bad_val.clone());
            let tag = format!("rmseps-bad-{arch}-{bad_name}");
            let why = refusal(config_from_fixture(&tag, &m));
            assert!(
                why.contains(&key) && why.contains("finite positive"),
                "{tag}: expected {key} and finite positive, got {why:?}"
            );
        }
    }
}
