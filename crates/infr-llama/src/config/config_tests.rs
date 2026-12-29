use super::*;

use super::dimensions::{kv_heads_dimension, positive_model_dimension};
use crate::yarn::Yarn;
use anyhow::Result;
use infr_core::config::RopeCfg;
use infr_core::loader::MetaValue;
use infr_gguf::Gguf;
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};

#[path = "config_tests/apertus.rs"]
mod apertus;

#[path = "config_tests/bailingmoe2.rs"]
mod bailingmoe2;

#[path = "config_tests/bailingmoe3.rs"]
mod bailingmoe3;

#[path = "config_tests/bounds.rs"]
mod bounds;

#[path = "config_tests/cohere2.rs"]
mod cohere2;

#[path = "config_tests/deepseek.rs"]
mod deepseek;

#[path = "config_tests/dots3note.rs"]
mod dots3note;

#[path = "config_tests/drafters.rs"]
mod drafters;

#[path = "config_tests/dream_llada.rs"]
mod dream_llada;

#[path = "config_tests/ernie.rs"]
mod ernie;

#[path = "config_tests/falcon_h1.rs"]
mod falcon_h1;

#[path = "config_tests/gemma.rs"]
mod gemma;

#[path = "config_tests/gemma_embed.rs"]
mod gemma_embed;

#[path = "config_tests/gemma3n.rs"]
mod gemma3n;

#[path = "config_tests/glm_dsa.rs"]
mod glm_dsa;

#[path = "config_tests/glm5_next.rs"]
mod glm5_next;

#[path = "config_tests/granite_hybrid.rs"]
mod granite_hybrid;

#[path = "config_tests/hunyuan.rs"]
mod hunyuan;

#[path = "config_tests/hy_v3.rs"]
mod hy_v3;

#[path = "config_tests/hy_v4.rs"]
mod hy_v4;

#[path = "config_tests/hy_v4_flash.rs"]
mod hy_v4_flash;

#[path = "config_tests/jina_bert.rs"]
mod jina_bert;

#[path = "config_tests/kimi_k3.rs"]
mod kimi_k3;

#[path = "config_tests/kimi_linear.rs"]
mod kimi_linear;

#[path = "config_tests/kokoro.rs"]
mod kokoro;

#[path = "config_tests/lfm2.rs"]
mod lfm2;

#[path = "config_tests/lfm3.rs"]
mod lfm3;

#[path = "config_tests/mellum.rs"]
mod mellum;

#[path = "config_tests/mimo2.rs"]
mod mimo2;

#[path = "config_tests/minicpm5_afmoe.rs"]
mod minicpm5_afmoe;

#[path = "config_tests/minimax_m2.rs"]
mod minimax_m2;

#[path = "config_tests/minimax_m3.rs"]
mod minimax_m3;

#[path = "config_tests/mistral3.rs"]
mod mistral3;

#[path = "config_tests/mistral_large4.rs"]
mod mistral_large4;

#[path = "config_tests/modern_bert.rs"]
mod modern_bert;

#[path = "config_tests/moe.rs"]
mod moe;

#[path = "config_tests/moshi_pockettts.rs"]
mod moshi_pockettts;

#[path = "config_tests/nemotron_h.rs"]
mod nemotron_h;

#[path = "config_tests/nomic_bert.rs"]
mod nomic_bert;

#[path = "config_tests/plamo2.rs"]
mod plamo2;

#[path = "config_tests/qwen35.rs"]
mod qwen35;

#[path = "config_tests/qwen3next.rs"]
mod qwen3next;

#[path = "config_tests/qwen3vl.rs"]
mod qwen3vl;

#[path = "config_tests/qwen4exp.rs"]
mod qwen4exp;

#[path = "config_tests/refusals.rs"]
mod refusals;

#[path = "config_tests/rope.rs"]
mod rope;

#[path = "config_tests/seed_oss.rs"]
mod seed_oss;

#[path = "config_tests/step35.rs"]
mod step35;

#[path = "config_tests/vlm_ocr.rs"]
mod vlm_ocr;

#[path = "config_tests/zonos3.rs"]
mod zonos3;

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
    if arch == crate::arch::QWEN35
        || arch == crate::arch::QWEN35_MOE
        || arch == crate::arch::QWEN3VL
        || arch == crate::arch::QWEN3VLMOE
        || arch == crate::arch::QWEN3TTS
    {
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

/// A file that pads every shape to four dimensions still gives the vocabulary from its rows.
#[test]
fn a_padded_token_embedding_gives_its_row_count_as_the_vocabulary() {
    let mut model = arch_fixture(
        "llama",
        &[
            ("block_count", 1),
            ("embedding_length", 8),
            ("attention.head_count", 2),
            ("feed_forward_length", 16),
        ],
    );
    model.tensors = vec![TensorSpec::new(
        "token_embd.weight",
        vec![8, 16, 1, 1],
        Fill::Exact(vec![0.0; 128]),
    )];
    let cfg = config_from_fixture("padded-embd", &model).expect("parse");
    assert_eq!(cfg.vocab, 16);
}

/// Only the archs whose builders window a layer read `attention.sliding_window`: the runner
/// windows whatever [`Config::is_swa_layer`] says, whatever the arch.
#[test]
fn a_stray_window_key_windows_no_llama_or_qwen2_layer() {
    for arch in ["llama", "qwen2"] {
        let key = (format!("{arch}.attention.sliding_window"), Meta::U32(4));
        let cfg = rope_fixture(&format!("{arch}-window"), arch, vec![key]).expect("parse");
        assert_eq!(cfg.swa_window, 0, "{arch}");
        assert!(!cfg.is_swa_layer(0), "{arch}");
    }
}

/// Write a fixture to a uniquely-named temp file, parse it, and clean up.
fn config_from_fixture(name: &str, model: &SyntheticModel) -> Result<Config> {
    let tmp = TempGguf::write(name, model);
    let gguf = Gguf::open(tmp.path()).expect("open GGUF fixture");
    Config::from_gguf(&gguf)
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
fn a_model_that_will_not_open_is_named_once() {
    let tmp = TempGguf::write("not-a-model", &arch_fixture("llama", &[]));
    std::fs::write(tmp.path(), [0u8; 24]).unwrap();
    let e = trained_context(tmp.path()).expect_err("not a GGUF");
    let message = format!("{e:#}");
    let path = tmp.path().display().to_string();
    assert_eq!(message.matches(&path).count(), 1, "{message}");
}

#[test]
fn model_dimensions_must_be_positive() {
    assert!(positive_model_dimension("test.head_count", 0).is_err());
    assert_eq!(positive_model_dimension("test.head_count", 1).unwrap(), 1);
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

/// A GGUF that omits `tokenizer.ggml.eos_token_id` follows llama.cpp's per-tokenizer-model
/// default instead of hardcoding id 2 (which is an ordinary token in byte-level BPE
/// vocabularies), and leaves `eos_ids` empty when the id is `None` or outside `vocab`.
#[test]
fn missing_eos_follows_tokenizer_model_instead_of_hardcoded_2() {
    let parse = |tag: &str, vocab: usize, extra: &[(&str, Meta)]| -> Config {
        let mut model = arch_fixture(
            "llama",
            &[
                ("block_count", 1),
                ("embedding_length", 8),
                ("attention.head_count", 2),
                ("feed_forward_length", 16),
            ],
        );
        model.tensors = vec![TensorSpec::new(
            "token_embd.weight",
            vec![8, vocab],
            Fill::Exact(vec![0.0; 8 * vocab]),
        )];
        model
            .meta
            .extend(extra.iter().map(|(k, v)| ((*k).to_string(), v.clone())));
        config_from_fixture(tag, &model).expect("fixture parses")
    };

    let gpt2 = parse(
        "eos-gpt2",
        16,
        &[("tokenizer.ggml.model", Meta::Str("gpt2".into()))],
    );
    assert_eq!(gpt2.eos, Some(11));
    assert_eq!(gpt2.eos_ids, vec![11]);
    assert!(gpt2.is_eos(11));
    assert!(!gpt2.is_eos(2));

    let llama = parse(
        "eos-llama",
        16,
        &[("tokenizer.ggml.model", Meta::Str("llama".into()))],
    );
    assert_eq!(llama.eos, Some(2));
    assert_eq!(llama.eos_ids, vec![2]);
    assert!(llama.is_eos(2));

    let t5 = parse(
        "eos-t5",
        16,
        &[("tokenizer.ggml.model", Meta::Str("t5".into()))],
    );
    assert_eq!(t5.eos, Some(1));
    assert_eq!(t5.eos_ids, vec![1]);

    let gemma4 = parse(
        "eos-gemma4",
        16,
        &[("tokenizer.ggml.model", Meta::Str("gemma4".into()))],
    );
    assert_eq!(gemma4.eos, None);
    assert!(gemma4.eos_ids.is_empty());
    assert!(!gemma4.is_eos(2));

    let absent = parse("eos-absent", 16, &[]);
    assert_eq!(absent.eos, None);
    assert!(absent.eos_ids.is_empty());

    // Explicit `eos_token_id` overrides the model default.
    let explicit = parse(
        "eos-explicit",
        16,
        &[
            ("tokenizer.ggml.model", Meta::Str("gpt2".into())),
            ("tokenizer.ggml.eos_token_id", Meta::U32(7)),
        ],
    );
    assert_eq!(explicit.eos, Some(7));
    assert_eq!(explicit.eos_ids, vec![7]);

    // An EOS id past `vocab` is not added to `eos_ids`.
    let oob = parse(
        "eos-oob",
        4,
        &[("tokenizer.ggml.model", Meta::Str("gpt2".into()))],
    );
    assert_eq!(oob.eos, Some(11));
    assert!(oob.eos_ids.is_empty());
}

#[test]
fn pooling_type_metadata_parses_all_variants_and_defaults_to_last() {
    use crate::PoolingType;

    let with_pooling = |tag: &str, val: Option<Meta>| {
        let mut model = arch_fixture(
            "qwen3",
            &[
                ("block_count", 2),
                ("embedding_length", 8),
                ("attention.head_count", 2),
                ("feed_forward_length", 16),
            ],
        );
        if let Some(v) = val {
            model.meta.push(("qwen3.pooling_type".into(), v));
        }
        config_from_fixture(tag, &model)
    };

    let absent = with_pooling("pooling-absent", None).expect("absent pooling_type parses");
    assert_eq!(absent.pooling_type, None);
    assert_eq!(absent.effective_pooling_type(), PoolingType::Last);

    for (code, expected) in [
        (0, PoolingType::None),
        (1, PoolingType::Mean),
        (2, PoolingType::Cls),
        (3, PoolingType::Last),
        (4, PoolingType::Rank),
    ] {
        let cfg = with_pooling(&format!("pooling-{code}"), Some(Meta::U32(code)))
            .expect("valid pooling_type parses");
        assert_eq!(cfg.pooling_type, Some(expected));
        assert_eq!(cfg.effective_pooling_type(), expected);
    }

    let err = with_pooling("pooling-bad", Some(Meta::U32(99)))
        .expect_err("unknown pooling_type must fail")
        .to_string();
    assert!(err.contains("qwen3.pooling_type"), "{err}");
}
