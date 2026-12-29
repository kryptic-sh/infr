use super::*;
use crate::tests::ScratchDir;
use infr_llama::arch::*;

/// A layer carrying a value the sampler would misread is skipped for that value: the lower
/// layer's stays, and the layer does not count as a contributor.
#[test]
fn a_model_layer_outside_the_sampler_range_leaves_the_earlier_layer() {
    let base = || ResolvedSampling {
        temp: 0.6,
        top_k: 20,
        top_p: 0.95,
        min_p: 0.0,
        repeat_penalty: 1.0,
        repeat_last_n: 64,
        source: "test".to_string(),
    };
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.1, 3.0] {
        let mut cur = base();
        let contributed = fold_sampling_layer(
            "gguf",
            &mut cur,
            DeclaredSampling {
                temp: Some(bad),
                ..Default::default()
            },
        );
        assert_eq!(cur, base(), "temp {bad}");
        assert!(!contributed, "temp {bad}");
    }
    for bad in [f32::NAN, f32::INFINITY, -0.1, 1.5] {
        let mut cur = base();
        let contributed = fold_sampling_layer(
            "gguf",
            &mut cur,
            DeclaredSampling {
                top_p: Some(bad),
                ..Default::default()
            },
        );
        assert_eq!(cur, base(), "top_p {bad}");
        assert!(!contributed, "top_p {bad}");
        let mut cur = base();
        let contributed = fold_sampling_layer(
            "gguf",
            &mut cur,
            DeclaredSampling {
                min_p: Some(bad),
                ..Default::default()
            },
        );
        assert_eq!(cur, base(), "min_p {bad}");
        assert!(!contributed, "min_p {bad}");
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -1.0, 1e-40] {
        let mut cur = base();
        let contributed = fold_sampling_layer(
            "gguf",
            &mut cur,
            DeclaredSampling {
                repeat_penalty: Some(bad),
                ..Default::default()
            },
        );
        assert_eq!(cur, base(), "repeat_penalty {bad}");
        assert!(!contributed, "repeat_penalty {bad}");
    }
    // One bad value does not discard the layer's good ones.
    let mut cur = base();
    let contributed = fold_sampling_layer(
        "gguf",
        &mut cur,
        DeclaredSampling {
            temp: Some(f32::NAN),
            top_k: Some(7),
            min_p: Some(0.05),
            ..Default::default()
        },
    );
    assert_eq!(cur.temp, 0.6);
    assert_eq!(cur.top_k, 7);
    assert_eq!(cur.min_p, 0.05);
    assert!(contributed);
    // In-range values, ends included, are applied.
    let mut cur = base();
    let contributed = fold_sampling_layer(
        "gguf",
        &mut cur,
        DeclaredSampling {
            temp: Some(2.0),
            top_p: Some(0.0),
            min_p: Some(1.0),
            repeat_penalty: Some(1.15),
            repeat_last_n: Some(128),
            ..Default::default()
        },
    );
    assert_eq!(cur.temp, 2.0);
    assert_eq!(cur.top_p, 0.0);
    assert_eq!(cur.min_p, 1.0);
    assert_eq!(cur.repeat_penalty, 1.15);
    assert_eq!(cur.repeat_last_n, 128);
    assert!(contributed);
}

/// A knob a layer specified is never touched by the model's recommendation, in range or not.
#[test]
fn a_specified_sampling_knob_ignores_the_model_recommendation() {
    let path = std::env::temp_dir().join("infr-no-such-model.gguf");
    let mut cfg = Config::default();
    cfg.sampling.temp = 0.3;
    cfg.sampling.top_p = 0.4;
    let specified = infr_core::config::cli::parse_reporting(&ConfigOverrides {
        sets: vec!["sampling.temp=0.3".into(), "sampling.top_p=0.4".into()],
        ..Default::default()
    })
    .expect("valid --set")
    .0;
    let out = apply_model_sampling_defaults(&Arc::new(cfg), &specified, &path);
    assert_eq!((out.sampling.temp, out.sampling.top_p), (0.3, 0.4));
}

#[test]
fn arch_sampling_table_is_family_specific() {
    // Qwen3.x thinking rec; also the fallback for any unknown arch.
    assert_eq!(arch_sampling(QWEN3), (0.6, 20, 0.95));
    assert_eq!(arch_sampling(QWEN3VL), (0.6, 20, 0.95));
    assert_eq!(arch_sampling(QWEN3VLMOE), (0.6, 20, 0.95));
    assert_eq!(arch_sampling(QWEN3TTS), (0.6, 20, 0.95));
    assert_eq!(arch_sampling(QWEN35_MOE), (0.6, 20, 0.95));
    assert_eq!(arch_sampling(MISTRAL3), (0.6, 20, 0.95));
    assert_eq!(arch_sampling(MISTRAL4), (0.6, 20, 0.95));
    assert_eq!(arch_sampling("some-future-arch"), (0.6, 20, 0.95));
    // Qwen2/2.5 runs hotter with a tighter nucleus.
    assert_eq!(arch_sampling(QWEN2), (0.7, 20, 0.8));
    // Gemma: high temp, wide top_k.
    assert_eq!(arch_sampling(GEMMA4), (1.0, 64, 0.95));
    // Llama: top_k off (0 = keep all), top_p 0.9.
    assert_eq!(arch_sampling(LLAMA), (0.6, 0, 0.9));
    // SmolLM3: Llama's top_k off, with its own top_p.
    assert_eq!(arch_sampling(SMOLLM3), (0.6, 0, 0.95));
    // ERNIE 4.5: its generation_config.json's temp and top_p, top_k off.
    assert_eq!(arch_sampling(ERNIE4_5), (0.8, 0, 0.8));
    assert_eq!(arch_sampling(ERNIE4_5_MOE), (0.8, 0, 0.8));
}

/// A `deepseek4` GGUF carrying `extra` metadata, written to `dir/model.gguf` (a directory of
/// its own, so a `generation_config.json` sibling can sit beside it).
fn sampling_fixture(dir: &std::path::Path, extra: Vec<(&str, infr_testkit::gguf::Meta)>) {
    use infr_testkit::gguf::{Meta, SyntheticModel};
    let mut meta = vec![(
        "general.architecture".to_string(),
        Meta::Str(DEEPSEEK4.into()),
    )];
    meta.extend(extra.into_iter().map(|(k, v)| (k.to_string(), v)));
    let model = SyntheticModel {
        meta,
        tensors: Vec::new(),
    };
    std::fs::write(dir.join("model.gguf"), model.to_gguf_bytes()).expect("write gguf");
}

fn sampling_of(gguf: &std::path::Path) -> (f32, usize, f32, String) {
    let header = sampling_header(gguf).unwrap_or_default();
    let r = model_sampling_defaults(gguf, &header);
    (r.temp, r.top_k, r.top_p, r.source)
}

fn sampling_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("infr-cli-sampling-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

/// The model layers override the family table field by field, in the order sidecar
/// `generation_config.json`, then the GGUF's own `general.sampling.*` keys: the GGUF is what
/// actually runs. The first case is the shape of the real DeepSeek-V4 file: temp and top_p
/// declared, top_k left to the table.
#[test]
fn gguf_sampling_overrides_the_arch_table_and_the_sidecar() {
    use infr_testkit::gguf::Meta;
    let dir = sampling_dir("layers");
    let gguf = dir.join("model.gguf");
    let sidecar = dir.join("generation_config.json");
    let (table_t, table_k, table_p) = arch_sampling(DEEPSEEK4);

    sampling_fixture(&dir, Vec::new());
    let bare = sampling_of(&gguf);

    sampling_fixture(
        &dir,
        vec![
            ("general.sampling.temp", Meta::F32(1.0)),
            ("general.sampling.top_p", Meta::F32(1.0)),
        ],
    );
    let v4 = sampling_of(&gguf);

    // gguf-py writes top_k as an INT32, and llama.cpp reads a negative one as "keep all".
    sampling_fixture(&dir, vec![("general.sampling.top_k", Meta::I32(-1))]);
    let gguf_keep_all = sampling_of(&gguf).1;

    sampling_fixture(&dir, vec![("general.sampling.temp", Meta::F32(0.8))]);
    std::fs::write(&sidecar, r#"{"temperature": 0.3, "top_k": -1}"#).expect("write sidecar");
    let both = sampling_of(&gguf);

    std::fs::remove_file(&sidecar).expect("remove sidecar");
    std::fs::remove_file(&gguf).expect("remove gguf");
    std::fs::remove_dir(&dir).expect("remove temp dir");

    assert_eq!(bare, (table_t, table_k, table_p, DEEPSEEK4.to_string()));
    assert_eq!(v4, (1.0, table_k, 1.0, format!("{DEEPSEEK4}+gguf")));
    assert_eq!(gguf_keep_all, 0);
    assert_eq!(
        both,
        (
            0.8,
            0,
            table_p,
            format!("{DEEPSEEK4}+generation_config+gguf")
        ),
        "the GGUF's temp must win over the sidecar's, and the sidecar's top_k -1 means keep all"
    );
}

/// `infr pull` caches `generation_config.json` at the snapshot root, and an unsloth-style repo
/// keeps its GGUF a directory below that: the walk finds it there, prefers one beside the GGUF,
/// and never reaches past the snapshot root into the cache.
#[test]
fn generation_config_is_found_up_to_the_snapshot_root() {
    let base = sampling_dir("gencfg");
    let snap = base.join("models--org--repo/snapshots/c1");
    let gguf = snap.join("UD-Q4_K_XL/m.gguf");
    std::fs::create_dir_all(gguf.parent().unwrap()).expect("snapshot dirs");
    std::fs::write(&gguf, b"").expect("gguf");
    let write = |dir: &std::path::Path, t: f32| {
        std::fs::write(
            dir.join("generation_config.json"),
            format!(r#"{{"temperature": {t}}}"#),
        )
        .expect("write config")
    };

    // Above the snapshot root is the cache, not the model: never read.
    write(&base.join("models--org--repo"), 0.1);
    let above_root = generation_config_sampling(&gguf).temp;
    write(&snap, 0.2);
    let at_root = generation_config_sampling(&gguf).temp;
    write(gguf.parent().unwrap(), 0.3);
    let beside = generation_config_sampling(&gguf).temp;

    // Outside any snapshot only the file beside the GGUF counts.
    let plain = base.join("plain/sub/m.gguf");
    std::fs::create_dir_all(plain.parent().unwrap()).expect("plain dirs");
    write(&base.join("plain"), 0.4);
    let plain_parent = generation_config_path(&plain);

    std::fs::remove_dir_all(&base).expect("remove temp dir");
    assert_eq!(above_root, None);
    assert_eq!(at_root, Some(0.2));
    assert_eq!(beside, Some(0.3));
    assert_eq!(plain_parent, None);
}

/// A Hugging Face model directory is a local model only with its `config.json`, resolves to
/// itself with no tokenizer sidecar, and reads the `generation_config.json` inside it.
#[test]
fn a_model_directory_is_local_and_reads_its_own_generation_config() {
    let base = sampling_dir("hfdir");
    let model = base.join("models--org--repo/snapshots/c1");
    std::fs::create_dir_all(&model).expect("snapshot dir");
    let bare = is_local_hf_dir(&model);
    std::fs::write(model.join("config.json"), b"{}").expect("config");
    std::fs::write(model.join("tokenizer.json"), b"{}").expect("tokenizer");
    std::fs::write(
        model.join("generation_config.json"),
        br#"{"temperature": 0.6}"#,
    )
    .expect("generation config");
    let local = is_local_hf_dir(&model);
    let resolved = resolve(model.to_str().unwrap(), &Config::default()).expect("resolve");
    let temp = generation_config_sampling(&model).temp;
    std::fs::remove_dir_all(&base).expect("remove temp dir");
    assert!(!bare, "a directory without config.json is not a model");
    assert!(local);
    assert_eq!(resolved, (model.clone(), None));
    assert_eq!(temp, Some(0.6));
}

/// A model directory resolves the same sampler as the GGUF llama.cpp's converter makes of it:
/// the converter copies `generation_config.json` into `general.sampling.*`, and the directory
/// load leaves those keys out because the CLI reads the file itself. Holds the pairs in
/// `infr-llama`'s `hf_safetensors.rs` whose twins declare a sampler to that: the locally made
/// Qwen2.5 twin, and LiquidAI's LFM3 upload.
#[test]
#[ignore = "needs the checkouts and their BF16 twins on disk (see hf_safetensors.rs)"]
fn a_model_directory_samples_as_its_converted_gguf_declares() {
    let twins = infr_plat::paths::cache_dir().map(|d| d.join("twins"));
    // `(repo, twin, whether the twin declares top_p)`: LFM3's `generation_config.json` sets
    // no `top_p`, so its twin has none.
    let pairs = [
        (
            "Qwen/Qwen2.5-0.5B-Instruct",
            twins.map(|d| d.join("Qwen2.5-0.5B-Instruct-BF16.gguf")),
            true,
        ),
        (
            "LiquidAI/LFM3-1.7B",
            infr_hub::test_support::cached_file("LiquidAI/LFM3-1.7B-GGUF", "LFM3-1.7B-BF16.gguf"),
            false,
        ),
    ];
    for (repo, twin, top_p) in pairs {
        let dir = infr_hub::test_support::cached_file(repo, "model.safetensors")
            .and_then(|p| p.parent().map(PathBuf::from));
        let both = dir.zip(twin.filter(|p| p.is_file()));
        let what = format!("the {repo} checkout or its twin");
        let Some((dir, twin)) = infr_testkit::required_model(both, &what) else {
            continue;
        };
        let from_dir = generation_config_sampling(&dir);
        let declared = infr_llama::arch::sampling_header(&twin)
            .expect("the header reads")
            .declared;
        assert!(
            declared.temp.is_some()
                && declared.top_k.is_some()
                && declared.top_p.is_some() == top_p,
            "{repo}: the twin declares a sampler: {declared:?}"
        );
        assert_eq!(from_dir, declared, "{repo}");
        let (dt, dk, dp, _) = sampling_of(&dir);
        let (gt, gk, gp, _) = sampling_of(&twin);
        assert_eq!((dt, dk, dp), (gt, gk, gp), "{repo}");
    }
}

/// The load-time warning names every `general.sampling.*` key infr does not apply, and nothing
/// for a file that carries only the applied ones (`temp`, `top_k`, `top_p`, `min_p`,
/// `penalty_repeat`, `penalty_last_n`).
#[test]
fn unapplied_sampling_keys_are_the_ones_infr_ignores() {
    use infr_testkit::gguf::Meta;
    let dir = sampling_dir("unapplied");
    let gguf = dir.join("model.gguf");

    sampling_fixture(
        &dir,
        vec![
            ("general.sampling.temp", Meta::F32(1.0)),
            ("general.sampling.top_k", Meta::I32(40)),
            ("general.sampling.top_p", Meta::F32(0.9)),
            ("general.sampling.min_p", Meta::F32(0.05)),
            ("general.sampling.penalty_repeat", Meta::F32(1.1)),
            ("general.sampling.penalty_last_n", Meta::I32(64)),
        ],
    );
    let applied_only = infr_llama::arch::sampling_header(&gguf)
        .expect("the header reads")
        .unapplied;

    sampling_fixture(
        &dir,
        vec![
            ("general.sampling.temp", Meta::F32(1.5)),
            ("general.sampling.penalty_repeat", Meta::F32(1.1)),
            ("general.sampling.min_p", Meta::F32(0.05)),
            ("general.sampling.mirostat", Meta::I32(2)),
            ("general.sampling.xtc_probability", Meta::F32(0.1)),
            ("general.sampling.sequence", Meta::Str("top_k;min_p".into())),
            ("general.name", Meta::Str("not a sampling key".into())),
        ],
    );
    let mixed = infr_llama::arch::sampling_header(&gguf)
        .expect("the header reads")
        .unapplied;

    std::fs::remove_file(&gguf).expect("remove gguf");
    std::fs::remove_dir(&dir).expect("remove temp dir");

    assert!(applied_only.is_empty(), "{applied_only:?}");
    assert_eq!(
        mixed,
        [
            "general.sampling.mirostat",
            "general.sampling.sequence",
            "general.sampling.xtc_probability",
        ]
    );
}

/// A GGUF carrying `general.sampling.min_p`, `penalty_repeat`, and `penalty_last_n` populates
/// `SamplingCfg` when unspecified, clamps negative `penalty_last_n` to `0`, and yields to user
/// `--set` / `INFR_*` overrides.
#[test]
fn gguf_min_p_and_penalties_apply_unless_user_specified() {
    use infr_testkit::gguf::Meta;
    let dir = sampling_dir("min-p-penalties");
    let gguf = dir.join("model.gguf");

    sampling_fixture(
        &dir,
        vec![
            ("general.sampling.temp", Meta::F32(1.2)),
            ("general.sampling.min_p", Meta::F32(0.08)),
            ("general.sampling.penalty_repeat", Meta::F32(1.15)),
            ("general.sampling.penalty_last_n", Meta::I32(128)),
        ],
    );
    let applied = apply_model_sampling_defaults(
        &Arc::new(Config::default()),
        &PartialConfig::default(),
        &gguf,
    );
    assert_eq!(applied.sampling.temp, 1.2);
    assert_eq!(applied.sampling.min_p, 0.08);
    assert_eq!(applied.sampling.repeat_penalty, 1.15);
    assert_eq!(applied.sampling.repeat_last_n, 128);

    // User-specified `sampling.min_p` and `sampling.repeat_penalty` win over the GGUF.
    let mut user_cfg = Config::default();
    user_cfg.sampling.min_p = 0.02;
    user_cfg.sampling.repeat_penalty = 1.0;
    let specified = infr_core::config::cli::parse_reporting(&ConfigOverrides {
        sets: vec![
            "sampling.min_p=0.02".into(),
            "sampling.repeat_penalty=1.0".into(),
        ],
        ..Default::default()
    })
    .expect("valid --set")
    .0;
    let overridden = apply_model_sampling_defaults(&Arc::new(user_cfg), &specified, &gguf);
    assert_eq!(overridden.sampling.min_p, 0.02);
    assert_eq!(overridden.sampling.repeat_penalty, 1.0);
    assert_eq!(overridden.sampling.repeat_last_n, 128);

    // Negative `general.sampling.penalty_last_n` clamps to `0` (disabled).
    sampling_fixture(
        &dir,
        vec![("general.sampling.penalty_last_n", Meta::I32(-1))],
    );
    let clamped = apply_model_sampling_defaults(
        &Arc::new(Config::default()),
        &PartialConfig::default(),
        &gguf,
    );
    assert_eq!(clamped.sampling.repeat_last_n, 0);

    std::fs::remove_file(&gguf).expect("remove gguf");
    std::fs::remove_dir(&dir).expect("remove temp dir");
}

/// Each model hosted by `infr multi` resolves its own `generation_config.json` defaults from
/// the shared base `Config` and `PartialConfig`, while explicit user overrides win for both.
#[test]
fn per_model_sampling_defaults_stay_independent_across_models() {
    let root = ScratchDir::new("multi-sampling");
    let dir_a = root.0.join("model-a");
    let dir_b = root.0.join("model-b");
    std::fs::create_dir_all(&dir_a).expect("dir a");
    std::fs::create_dir_all(&dir_b).expect("dir b");
    std::fs::write(
        dir_a.join("generation_config.json"),
        r#"{"temperature": 0.2, "top_k": 10, "top_p": 0.8}"#,
    )
    .expect("write config a");
    std::fs::write(
        dir_b.join("generation_config.json"),
        r#"{"temperature": 0.9, "top_k": 50, "top_p": 0.99}"#,
    )
    .expect("write config b");

    let base = Arc::new(Config::default());
    let empty = PartialConfig::default();
    let cfg_a = apply_model_sampling_defaults(&base, &empty, &dir_a);
    let cfg_b = apply_model_sampling_defaults(&base, &empty, &dir_b);

    assert_eq!(cfg_a.sampling.temp, 0.2);
    assert_eq!(cfg_a.sampling.top_k, 10);
    assert_eq!(cfg_a.sampling.top_p, 0.8);

    assert_eq!(cfg_b.sampling.temp, 0.9);
    assert_eq!(cfg_b.sampling.top_k, 50);
    assert_eq!(cfg_b.sampling.top_p, 0.99);

    // User-specified `--temp` overrides both models while unspecified knobs remain per-model.
    let mut user_cfg = Config::default();
    user_cfg.sampling.temp = 0.5;
    let user_cfg = Arc::new(user_cfg);
    let mut user_spec = PartialConfig::default();
    user_spec.sampling.temp = Some(0.5);

    let cfg_a = apply_model_sampling_defaults(&user_cfg, &user_spec, &dir_a);
    let cfg_b = apply_model_sampling_defaults(&user_cfg, &user_spec, &dir_b);
    assert_eq!(cfg_a.sampling.temp, 0.5);
    assert_eq!(cfg_a.sampling.top_k, 10);
    assert_eq!(cfg_b.sampling.temp, 0.5);
    assert_eq!(cfg_b.sampling.top_k, 50);
}

/// A `generation_config.json` that cannot be used is said, with its path, and the defaults stay.
#[test]
fn an_unusable_generation_config_is_logged() {
    let dir = std::env::temp_dir().join(format!("infr-genconfig-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("model directory");
    let gguf = dir.join("m.gguf");
    for (bytes, cause) in [(&b"\xff"[..], "UTF-8"), (&b"{"[..], "EOF")] {
        std::fs::write(dir.join("generation_config.json"), bytes).expect("write the config");
        let log = crate::test_log::logged(|| {
            assert_eq!(
                generation_config_sampling(&gguf),
                DeclaredSampling::default()
            );
        });
        assert!(log.contains("generation_config.json"), "{log}");
        assert!(log.contains(cause), "{log}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// One warning for one file that cannot be read, naming it and the reason once each.
#[test]
fn an_unreadable_model_is_warned_about_once_with_its_cause() {
    let path = std::env::temp_dir().join(format!("infr-unread-{}.gguf", std::process::id()));
    let reason = std::fs::File::open(&path)
        .expect_err("no such file")
        .to_string();
    let log = crate::test_log::logged(|| {
        apply_model_sampling_defaults(
            &Arc::new(Config::default()),
            &PartialConfig::default(),
            &path,
        );
    });
    assert_eq!(log.matches("was not read").count(), 1, "{log}");
    assert_eq!(log.matches(&reason).count(), 1, "{log}");
    assert!(log.contains(&path.display().to_string()), "{log}");
}
