//! `config`'s tests of the bounds on the counts and sizes a file states.

use super::*;

const DENSE: &[(&str, u32)] = &[
    ("block_count", 1),
    ("embedding_length", 8),
    ("attention.head_count", 2),
    ("feed_forward_length", 16),
];

const MOE: &[(&str, u32)] = &[
    ("block_count", 1),
    ("embedding_length", 8),
    ("attention.head_count", 2),
    ("feed_forward_length", 16),
    ("expert_count", 4),
    ("expert_used_count", 2),
];

/// `keys` with each of `overrides` set, on `arch`.
fn with(arch: &str, keys: &[(&str, u32)], overrides: &[(&str, Meta)]) -> SyntheticModel {
    let mut model = arch_fixture(arch, keys);
    set(&mut model, arch, overrides);
    model
}

/// Set each of `arch`'s `overrides` in `model`, over any value it holds.
fn set(model: &mut SyntheticModel, arch: &str, overrides: &[(&str, Meta)]) {
    for (key, value) in overrides {
        let key = format!("{arch}.{key}");
        model.meta.retain(|(k, _)| *k != key);
        model.meta.push((key, value.clone()));
    }
}

fn refused(tag: &str, model: &SyntheticModel, needle: &str) {
    let why = refusal(config_from_fixture(tag, model));
    assert!(why.contains(needle), "{tag}: {why}");
}

/// The loader reserves per-block lists by `block_count`, so a count the file's tensors cannot
/// back is refused. The value is small enough to reserve on any machine.
#[test]
fn a_block_count_the_file_cannot_hold_is_refused() {
    let model = with("llama", DENSE, &[("block_count", Meta::U32(1 << 20))]);
    refused("bounds-blocks", &model, "llama.block_count = 1048576");
}

#[test]
fn an_expert_count_the_file_cannot_hold_is_refused() {
    let model = with("qwen3moe", MOE, &[("expert_count", Meta::U32(1 << 20))]);
    refused("bounds-experts", &model, "qwen3moe.expert_count = 1048576");
}

/// The rope divisors are one value per rotary pair.
#[test]
fn a_rope_dimension_the_file_cannot_hold_is_refused() {
    let model = with(
        "llama",
        DENSE,
        &[
            ("attention.key_length", Meta::U32(1 << 20)),
            ("rope.dimension_count", Meta::U32(1 << 20)),
        ],
    );
    refused(
        "bounds-rope",
        &model,
        "llama.rope.dimension_count = 1048576",
    );
}

/// A zero-width embedding holds no bytes at any height, so the file does not bound its
/// vocabulary.
#[test]
fn a_token_embedding_with_a_zero_dimension_is_refused() {
    let mut model = arch_fixture("llama", DENSE);
    model.tensors = vec![TensorSpec::new(
        "token_embd.weight",
        vec![0, 1 << 40],
        Fill::Exact(Vec::new()),
    )];
    refused("bounds-vocab", &model, "token_embd.weight has shape");
}

#[test]
fn an_embedding_length_past_32_bits_is_refused() {
    let model = with("llama", DENSE, &[("embedding_length", Meta::U64(1 << 40))]);
    refused(
        "bounds-embd",
        &model,
        "llama.embedding_length = 1099511627776 does not fit 32 bits",
    );
}

#[test]
fn a_feed_forward_width_past_32_bits_is_refused() {
    let model = with(
        "llama",
        DENSE,
        &[("feed_forward_length", Meta::U64(1 << 40))],
    );
    refused(
        "bounds-ff",
        &model,
        "llama.feed_forward_length = 1099511627776 does not fit 32 bits",
    );
}

#[test]
fn a_shared_expert_width_past_32_bits_is_refused() {
    let model = with(
        "deepseek",
        MOE,
        &[
            ("expert_feed_forward_length", Meta::U32(1 << 20)),
            ("expert_shared_count", Meta::U32(1 << 20)),
        ],
    );
    refused(
        "bounds-shexp",
        &model,
        "deepseek.expert_shared_count x expert_feed_forward_length = 1099511627776",
    );
}

/// A fixture's tag, the keys it sets and what the refusal says.
type SsmCase = (&'static str, &'static [(&'static str, u32)], &'static str);

#[test]
fn ssm_dimensions_whose_products_pass_32_bits_are_refused() {
    let mut keys = QWEN35_BASE_KEYS.to_vec();
    keys.push(("ssm.conv_kernel", 4));
    let cases: [SsmCase; 3] = [
        (
            "bounds-ssm-channels",
            &[("ssm.group_count", u32::MAX), ("ssm.state_size", u32::MAX)],
            "make conv channels that do not fit 32 bits",
        ),
        (
            "bounds-ssm-state",
            &[("ssm.state_size", 1 << 20), ("ssm.inner_size", 1 << 20)],
            "make a recurrent state that does not fit 32 bits",
        ),
        (
            "bounds-ssm-history",
            &[("ssm.conv_kernel", 1 << 20), ("ssm.group_count", 1 << 16)],
            "qwen35.ssm.conv_kernel = 1048576 makes a conv history that does not fit 32 bits",
        ),
    ];
    for (tag, overrides, needle) in cases {
        let overrides: Vec<_> = overrides
            .iter()
            .map(|&(key, value)| (key, Meta::U32(value)))
            .collect();
        refused(tag, &with("qwen35", &keys, &overrides), needle);
    }
}

#[test]
fn a_count_the_engine_loops_over_has_a_ceiling() {
    let sinkhorn = "hyper_connection.sinkhorn_iterations";
    refused(
        "bounds-sinkhorn",
        &deepseek4(&[(sinkhorn, Meta::U32(1 << 20))]),
        "deepseek4.hyper_connection.sinkhorn_iterations = 1048576 is more than",
    );
    let mut model = gemma4_kv_fixture("diffusion-gemma", Meta::U32Arr(vec![2, 1, 2, 1]));
    model
        .meta
        .push(("diffusion.eb_max_steps".into(), Meta::U32(1 << 20)));
    refused(
        "bounds-eb-steps",
        &model,
        "diffusion.eb_max_steps = 1048576 is more than",
    );
}

#[test]
fn a_count_past_32_bits_is_refused_by_its_key() {
    let past = || Meta::U64(1 << 40);
    let mut qwen35 = QWEN35_BASE_KEYS.to_vec();
    qwen35.push(("ssm.conv_kernel", 4));
    let mut canvas = gemma4_kv_fixture("diffusion-gemma", Meta::U32Arr(vec![2, 1, 2, 1]));
    canvas.meta.retain(|(k, _)| k != "diffusion.canvas_length");
    canvas.meta.push(("diffusion.canvas_length".into(), past()));
    for (tag, model, key) in [
        (
            "bounds-ctx",
            with("llama", DENSE, &[("context_length", past())]),
            "llama.context_length",
        ),
        (
            "bounds-kvlr",
            with(
                "deepseek2",
                DEEPSEEK2_BASE_KEYS,
                &[("attention.kv_lora_rank", past())],
            ),
            "deepseek2.attention.kv_lora_rank",
        ),
        (
            "bounds-key-mla",
            with(
                "deepseek2",
                DEEPSEEK2_BASE_KEYS,
                &[("attention.key_length_mla", past())],
            ),
            "deepseek2.attention.key_length_mla",
        ),
        ("bounds-canvas", canvas, "diffusion.canvas_length"),
        (
            "bounds-expert-ff",
            with("qwen3moe", MOE, &[("expert_feed_forward_length", past())]),
            "qwen3moe.expert_feed_forward_length",
        ),
        (
            "bounds-state-size",
            with("qwen35", &qwen35, &[("ssm.state_size", past())]),
            "qwen35.ssm.state_size",
        ),
    ] {
        let needle = format!("{key} = 1099511627776 does not fit 32 bits");
        refused(tag, &model, &needle);
    }
}

#[test]
fn a_token_embedding_with_rows_past_32_bits_is_refused() {
    let why = super::super::parse::token_rows(1 << 40).expect_err("past 32 bits");
    assert!(
        why.to_string()
            .contains("token_embd.weight's row count = 1099511627776 does not fit 32 bits"),
        "{why}"
    );
}

/// The rope width of a file that states none is its head dimension.
#[test]
fn a_rope_width_the_file_cannot_hold_is_named_by_the_key_it_came_from() {
    let model = with(
        "llama",
        DENSE,
        &[("attention.key_length", Meta::U32(1 << 20))],
    );
    refused(
        "bounds-rope-key",
        &model,
        "llama.attention.key_length = 1048576",
    );
}

/// A DeepSeek V3.2 file's keys, at the real indexer and rope widths.
const DEEPSEEK32_KEYS: &[(&str, u32)] = &[
    ("attention.q_lora_rank", 1536),
    ("expert_gating_func", 2),
    ("attention.indexer.head_count", 64),
    ("attention.indexer.key_length", 128),
    ("attention.indexer.top_k", 2048),
];

fn deepseek32(overrides: &[(&str, Meta)]) -> SyntheticModel {
    let mut keys = DEEPSEEK2_BASE_KEYS.to_vec();
    keys.extend(DEEPSEEK32_KEYS);
    with("deepseek32", &keys, overrides)
}

/// A two-layer DeepSeek V4 file, one layer compressing by 4 and one by 128.
pub(super) fn deepseek4(overrides: &[(&str, Meta)]) -> SyntheticModel {
    const KEYS: &[(&str, u32)] = &[
        ("block_count", 2),
        ("embedding_length", 64),
        ("attention.head_count", 4),
        ("attention.key_length", 16),
        ("rope.dimension_count", 8),
        ("feed_forward_length", 128),
        ("expert_count", 4),
        ("expert_used_count", 2),
        ("expert_shared_count", 1),
        ("expert_feed_forward_length", 32),
        ("expert_gating_func", 4),
        ("attention.sliding_window", 8),
        ("attention.q_lora_rank", 16),
        ("attention.output_group_count", 2),
        ("attention.output_lora_rank", 8),
        ("attention.indexer.head_count", 2),
        ("attention.indexer.key_length", 16),
        ("attention.indexer.top_k", 4),
        ("hyper_connection.count", 4),
        ("hyper_connection.sinkhorn_iterations", 3),
        ("hash_layer_count", 0),
    ];
    let mut model = with(
        "deepseek4",
        KEYS,
        &[
            ("attention.compress_ratios", Meta::U32Arr(vec![4, 128])),
            ("attention.compress_rope_freq_base", Meta::F32(1e4)),
            ("attention.layer_norm_rms_epsilon", Meta::F32(1e-6)),
            ("hyper_connection.epsilon", Meta::F32(1e-6)),
            ("swiglu_clamp_exp", Meta::F32(10.0)),
            ("expert_weights_scale", Meta::F32(1.0)),
            ("expert_weights_norm", Meta::Bool(true)),
        ],
    );
    set(&mut model, "deepseek4", overrides);
    model
}

const INDEXER: &str = "attention.indexer.key_length";

#[test]
fn the_fixtures_the_indexer_width_tests_start_from_parse() {
    config_from_fixture("bounds-ds32-ok", &deepseek32(&[])).expect("deepseek32");
    config_from_fixture("bounds-ds4-ok", &deepseek4(&[])).expect("deepseek4");
}

#[test]
fn a_deepseek32_indexer_width_must_be_even_and_exceed_the_rope_width() {
    for (tag, width, needle) in [
        ("bounds-ds32-odd", 129, "key_length = 129 must be even"),
        (
            "bounds-ds32-rope",
            64,
            "key_length = 64 must exceed deepseek32.rope.dimension_count = 64",
        ),
    ] {
        refused(tag, &deepseek32(&[(INDEXER, Meta::U32(width))]), needle);
    }
}

#[test]
fn a_deepseek4_indexer_width_must_be_even_and_carry_the_rope_width() {
    for (tag, width, needle) in [
        ("bounds-ds4-odd", 9, "key_length = 9 must be even"),
        (
            "bounds-ds4-rope",
            6,
            "key_length = 6 is narrower than deepseek4.rope.dimension_count = 8",
        ),
    ] {
        refused(tag, &deepseek4(&[(INDEXER, Meta::U32(width))]), needle);
    }
}

/// Only the indexer of a ratio-4 layer ropes its heads, and a width equal to the rope width
/// carries it.
#[test]
fn a_deepseek4_indexer_width_that_nothing_has_to_rope_past_parses() {
    config_from_fixture("bounds-ds4-equal", &deepseek4(&[(INDEXER, Meta::U32(8))]))
        .expect("as wide as the rope width");
    let model = deepseek4(&[
        (INDEXER, Meta::U32(6)),
        ("attention.compress_ratios", Meta::U32Arr(vec![128, 128])),
    ]);
    config_from_fixture("bounds-ds4-no-ratio-4", &model).expect("no ratio-4 layer");
}

#[test]
fn a_file_whose_indexer_rows_pass_32_bits_is_refused() {
    let model = deepseek32(&[
        ("attention.indexer.head_count", Meta::U32(1 << 20)),
        (INDEXER, Meta::U32(1 << 20)),
    ]);
    refused("bounds-ds32-rows", &model, "does not fit 32 bits");
}

type Set = fn(&mut Config, usize);

/// Widths of one family's largest model each must pass, and each product refuses on its own.
#[test]
fn every_size_product_is_held_to_32_bits() {
    let real = [
        // Llama 3.1 405B.
        Config {
            vocab: 128_256,
            n_embd: 16_384,
            n_head: 128,
            head_dim: 128,
            n_layer: 126,
            ..Default::default()
        },
        // Gemma 3n: the widest vocabulary, with per-layer embeddings.
        Config {
            vocab: 262_400,
            n_embd: 2048,
            n_embd_per_layer: 256,
            n_layer: 35,
            n_head: 8,
            head_dim: 256,
            ..Default::default()
        },
        // Qwen3.5: the gated attention output.
        Config {
            vocab: 248_320,
            n_embd: 4096,
            attn_out_gate: true,
            n_head: 16,
            head_dim: 256,
            ..Default::default()
        },
        // LFM3: the short convolution.
        Config {
            vocab: 65_536,
            n_embd: 2048,
            shortconv_l_cache: 3,
            ..Default::default()
        },
        // DiffusionGemma: the canvas.
        Config {
            vocab: 262_144,
            n_embd: 2816,
            canvas_length: 256,
            ..Default::default()
        },
        // DeepSeek V3.2 and V4.
        Config {
            vocab: 129_280,
            n_embd: 7168,
            n_head: 128,
            v_head_dim: 128,
            kv_lora_rank: 512,
            qk_rope_dim: 64,
            indexer_n_head: 64,
            indexer_head_size: 128,
            o_group_count: 8,
            o_lora_rank: 1024,
            hc_mult: 4,
            ..Default::default()
        },
    ];
    for cfg in &real {
        super::super::dimensions::check_size_products("real", cfg).expect("a real model");
    }
    let big = 1 << 20;
    let past: [(Set, &str); 10] = [
        (
            |c, big| (c.attn_out_gate, c.n_head, c.head_dim) = (true, big, big),
            "attention.head_count = 1048576 and attention.key_length = 1048576",
        ),
        (
            |c, big| (c.n_head, c.v_head_dim) = (big, big),
            "attention.head_count = 1048576 and attention.value_length_mla",
        ),
        (
            |c, big| (c.indexer_n_head, c.indexer_head_size) = (big, big),
            "attention.indexer.head_count = 1048576 and attention.indexer.key_length",
        ),
        (
            |c, big| (c.o_group_count, c.o_lora_rank) = (big, big),
            "attention.output_group_count = 1048576 and attention.output_lora_rank",
        ),
        (
            |c, big| (c.hc_mult, c.n_embd) = (big, big),
            "hyper_connection.count = 1048576 and embedding_length",
        ),
        (
            |c, big| c.hc_mult = big,
            "hyper_connection.count = 1048576 and hyper_connection.count",
        ),
        (
            |c, big| (c.vocab, c.n_embd) = (big, big),
            "token_embd.weight rows = 1048576 and embedding_length",
        ),
        (
            |c, big| (c.vocab, c.canvas_length) = (big, big),
            "token_embd.weight rows = 1048576 and diffusion.canvas_length",
        ),
        (
            |c, big| (c.n_embd_per_layer, c.n_layer) = (big, big),
            "embedding_length_per_layer_input = 1048576 and block_count",
        ),
        (
            |c, big| (c.shortconv_l_cache, c.n_embd) = (big, big),
            "shortconv.l_cache = 1048576 and embedding_length",
        ),
    ];
    for (set, needle) in past {
        let mut cfg = Config::default();
        set(&mut cfg, big);
        let why = super::super::dimensions::check_size_products("past", &cfg)
            .expect_err(needle)
            .to_string();
        assert!(why.contains(needle), "{needle}: {why}");
    }
    let cfg = Config {
        kv_lora_rank: u32::MAX as usize,
        qk_rope_dim: 2,
        ..Default::default()
    };
    let why = super::super::dimensions::check_size_products("past", &cfg)
        .expect_err("the compressed row")
        .to_string();
    assert!(
        why.contains("attention.kv_lora_rank = 4294967295 and rope.dimension_count = 2"),
        "{why}"
    );
}

#[test]
fn a_derived_or_inherited_rope_width_is_named_by_the_keys_behind_it() {
    let derived = with("llama", DENSE, &[("embedding_length", Meta::U32(1 << 20))]);
    refused(
        "bounds-rope-derived",
        &derived,
        "llama.embedding_length / llama.attention.head_count = 524288",
    );
    // Only the window layers' width, inherited from the full layers' head dimension, is past
    // what the file backs.
    let mut inherited = gemma4_kv_fixture("gemma4", Meta::U32Arr(vec![2, 1, 2, 1]));
    set(
        &mut inherited,
        "gemma4",
        &[
            ("attention.key_length", Meta::U32(1 << 20)),
            ("rope.dimension_count", Meta::U32(8)),
        ],
    );
    refused(
        "bounds-rope-inherited",
        &inherited,
        "gemma4.attention.key_length = 1048576",
    );
}

#[test]
fn embedding_length_out_parses_on_non_gemma_models_without_changing_lm_head_shape() {
    let bare = config_from_fixture("bounds-embd-out-bare", &arch_fixture("llama", DENSE))
        .expect("llama without embedding_length_out");
    assert_eq!(bare.n_embd_out, 0);
    assert_eq!(bare.embed_out_dim(), bare.n_embd);

    let mut ds4 = deepseek4(&[("embedding_length_out", Meta::U32(16384))]);
    let cfg = config_from_fixture("bounds-dsv4-embd-out", &ds4).expect("valid deepseek4");
    assert_eq!(cfg.n_embd_out, 16384);
    assert_eq!(cfg.embed_out_dim(), 16384);
    assert_eq!(cfg.lm_head_vocab(), cfg.vocab);
    assert_eq!(cfg.effective_output_vocab(), cfg.vocab);
    assert_eq!(
        crate::seam::wshape::expected_weight_shape(&cfg, "output.weight"),
        Some(vec![cfg.n_embd, cfg.vocab])
    );

    set(
        &mut ds4,
        "deepseek4",
        &[("embedding_length_out", Meta::U64(1 << 32))],
    );
    refused(
        "bounds-dsv4-embd-out-overflow",
        &ds4,
        "deepseek4.embedding_length_out = 4294967296 does not fit 32 bits",
    );

    let dense = with("llama", DENSE, &[("embedding_length_out", Meta::U32(48))]);
    let cfg = config_from_fixture("bounds-llama-embd-out", &dense).expect("valid llama");
    assert_eq!(cfg.n_embd_out, 48);
    assert_eq!(cfg.embed_out_dim(), 48);
    assert_eq!(
        crate::seam::wshape::expected_weight_shape(&cfg, "output.weight"),
        Some(vec![cfg.n_embd, cfg.vocab])
    );
}
