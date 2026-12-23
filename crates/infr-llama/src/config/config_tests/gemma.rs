//! `config`'s tests of `gemma.rs`.

use super::*;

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
