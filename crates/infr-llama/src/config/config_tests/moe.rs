//! `config`'s tests of `moe.rs`.

use super::*;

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
