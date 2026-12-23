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
