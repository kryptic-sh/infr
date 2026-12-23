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
    for (key, value) in overrides {
        let key = format!("{arch}.{key}");
        model.meta.retain(|(k, _)| *k != key);
        model.meta.push((key, value.clone()));
    }
    model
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
            ("expert_feed_forward_length", Meta::U64(1 << 31)),
            ("expert_shared_count", Meta::U64(1 << 40)),
        ],
    );
    refused("bounds-shexp", &model, "deepseek.expert_shared_count");
}

#[test]
fn ssm_dimensions_that_overflow_the_state_are_refused() {
    let mut keys = QWEN35_BASE_KEYS.to_vec();
    keys.push(("ssm.conv_kernel", 4));
    let model = with(
        "qwen35",
        &keys,
        &[
            ("ssm.group_count", Meta::U32(u32::MAX)),
            ("ssm.state_size", Meta::U32(u32::MAX)),
        ],
    );
    refused("bounds-ssm", &model, "ssm.group_count");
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
fn deepseek4(overrides: &[(&str, Meta)]) -> SyntheticModel {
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
    for (key, value) in overrides {
        let key = format!("deepseek4.{key}");
        model.meta.retain(|(k, _)| *k != key);
        model.meta.push((key, value.clone()));
    }
    model
}

const INDEXER: &str = "attention.indexer.key_length";

#[test]
fn a_deepseek32_or_deepseek4_file_at_real_widths_parses() {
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

#[test]
fn a_file_whose_indexer_rows_pass_32_bits_is_refused() {
    let model = deepseek32(&[
        ("attention.indexer.head_count", Meta::U32(1 << 20)),
        (INDEXER, Meta::U32(1 << 20)),
    ]);
    refused("bounds-ds32-rows", &model, "does not fit 32 bits");
}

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
            attn_out_gate: true,
            n_head: 8,
            head_dim: 256,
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
    let past: [fn(&mut Config, usize); 10] = [
        |c, big| (c.attn_out_gate, c.n_head, c.head_dim) = (true, big, big),
        |c, big| (c.n_head, c.v_head_dim) = (big, big),
        |c, big| (c.indexer_n_head, c.indexer_head_size) = (big, big),
        |c, big| (c.o_group_count, c.o_lora_rank) = (big, big),
        |c, big| (c.hc_mult, c.n_embd) = (big, big),
        |c, big| c.hc_mult = big,
        |c, big| (c.vocab, c.n_embd) = (big, big),
        |c, big| (c.vocab, c.canvas_length) = (big, big),
        |c, big| (c.n_embd_per_layer, c.n_layer) = (big, big),
        |c, big| (c.shortconv_l_cache, c.n_embd) = (big, big),
    ];
    for (i, set) in past.iter().enumerate() {
        let mut cfg = Config::default();
        set(&mut cfg, big);
        let why = super::super::dimensions::check_size_products("past", &cfg);
        assert!(why.is_err(), "product {i}");
    }
    let cfg = Config {
        kv_lora_rank: u32::MAX as usize,
        qk_rope_dim: 2,
        ..Default::default()
    };
    assert!(super::super::dimensions::check_size_products("past", &cfg).is_err());
}
