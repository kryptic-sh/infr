//! `config`'s tests of `minimax_m3.rs` and `minimax-m3` parsing/refusals.

use super::*;

/// Minimal valid metadata keys for a 3-layer `minimax-m3` GGUF (1 leading dense layer + 2 MoE
/// layers, defaulting `indexer.types` to `[false, true, true]`).
const MINIMAX_M3_KEYS: &[(&str, u32)] = &[
    ("block_count", 3),
    ("leading_dense_block_count", 1),
    ("embedding_length", 64),
    ("feed_forward_length", 48),
    ("attention.head_count", 4),
    ("attention.head_count_kv", 2),
    ("attention.key_length", 16),
    ("attention.value_length", 16),
    ("rope.dimension_count", 8),
    ("expert_count", 4),
    ("expert_used_count", 2),
    ("expert_feed_forward_length", 32),
    ("expert_shared_count", 1),
    ("expert_gating_func", 2),
    ("attention.indexer.head_count", 2),
    ("attention.indexer.key_length", 16),
    ("attention.indexer.top_k", 2),
    ("attention.indexer.block_size", 4),
    ("attention.indexer.local_blocks", 1),
];

/// Every tensor `minimax-m3.cpp::load_arch_tensors` requires for 3 layers with
/// `leading_dense_block_count = 1` and `indexer_types = [false, true, true]`.
fn minimax_m3_tensor_names(dense_lead: usize, msa_layers: &[bool]) -> Vec<String> {
    let mut names = vec!["output_norm.weight".into(), "output.weight".into()];
    for (l, &is_msa) in msa_layers.iter().enumerate() {
        for n in [
            "attn_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "ffn_norm.weight",
        ] {
            names.push(format!("blk.{l}.{n}"));
        }
        if l < dense_lead {
            for n in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                names.push(format!("blk.{l}.{n}"));
            }
        } else {
            for n in [
                "ffn_gate_inp.weight",
                "exp_probs_b.bias",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
                "ffn_gate_shexp.weight",
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
            ] {
                names.push(format!("blk.{l}.{n}"));
            }
        }
        if is_msa {
            for n in [
                "indexer.q_proj.weight",
                "indexer.k_proj.weight",
                "indexer.q_norm.weight",
                "indexer.k_norm.weight",
            ] {
                names.push(format!("blk.{l}.{n}"));
            }
        }
    }
    names
}

fn minimax_m3_fixture(
    keys: &[(&str, u32)],
    rms_eps: Option<f32>,
    names: &[String],
) -> SyntheticModel {
    let mut m = arch_fixture("minimax-m3", keys);
    if let Some(eps) = rms_eps {
        m.meta.push((
            "minimax-m3.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(eps),
        ));
    }
    m.tensors.extend(
        names
            .iter()
            .map(|n| TensorSpec::new(n.clone(), vec![8], Fill::Exact(vec![0.0; 8]))),
    );
    m
}

#[test]
fn minimax_m3_parses_msa_per_head_qk_norm_swigluoai_and_moe() {
    let names = minimax_m3_tensor_names(1, &[false, true, true]);
    let cfg = config_from_fixture(
        "mm3-parse",
        &minimax_m3_fixture(MINIMAX_M3_KEYS, Some(1e-6), &names),
    )
    .expect("minimax-m3 fixture must parse");
    assert!(cfg.minimax_m3 && cfg.qk_norm && !cfg.full_proj_qk_norm && !cfg.permute_qk_neox);
    assert_eq!(cfg.ffn_act, Some(Activation::SwigluOai));
    assert_eq!((cfg.head_dim, cfg.rope_dim), (16, 8));
    assert_eq!((cfg.n_head, cfg.n_kv), (4, 2));
    assert_eq!(cfg.n_layer_dense_lead, 1);
    assert_eq!(cfg.n_ff, 48);
    assert_eq!(cfg.shexp_ff, 32);
    assert!(!cfg.shexp_gated);
    assert!(!cfg.has_indexer() && !cfg.has_shared_indexer());
    assert!(!cfg.is_msa_layer(0) && cfg.is_msa_layer(1) && cfg.is_msa_layer(2));
    assert_eq!(
        (
            cfg.indexer_n_head,
            cfg.indexer_head_size,
            cfg.indexer_top_k,
            cfg.indexer_block_size,
            cfg.indexer_local_blocks
        ),
        (2, 16, 2, 4, 1)
    );
    assert!(!cfg.is_moe_layer(0) && cfg.is_moe_layer(1) && cfg.is_moe_layer(2));
    assert!(cfg.can_truncate_to_depth());

    let mc = cfg.moe.expect("minimax-m3 has MoE");
    assert_eq!((mc.n_expert, mc.n_used, mc.n_ff_exp), (4, 2, 32));
    assert_eq!(mc.gating, infr_core::graph::MoeGating::Sigmoid);
    assert!(!mc.norm_w && !mc.weight_before);
    assert_eq!(mc.scale, 1.0);

    // Explicit `attention.indexer.types`, `expert_weights_norm`, `expert_weights_scale`, and
    // absent `feed_forward_length` when `leading_dense_block_count == 0`.
    let keys: Vec<(&str, u32)> = MINIMAX_M3_KEYS
        .iter()
        .copied()
        .filter(|(k, _)| *k != "leading_dense_block_count" && *k != "feed_forward_length")
        .collect();
    let names_all_moe = minimax_m3_tensor_names(0, &[true, false, true]);
    let mut m = minimax_m3_fixture(&keys, Some(1e-6), &names_all_moe);
    m.meta.push((
        "minimax-m3.attention.indexer.types".into(),
        Meta::BoolArr(vec![true, false, true]),
    ));
    m.meta
        .push(("minimax-m3.expert_weights_norm".into(), Meta::Bool(true)));
    m.meta
        .push(("minimax-m3.expert_weights_scale".into(), Meta::F32(2.5)));
    let cfg = config_from_fixture("mm3-explicit-types", &m).expect("explicit types parse");
    assert_eq!(cfg.n_layer_dense_lead, 0);
    assert!(cfg.is_msa_layer(0) && !cfg.is_msa_layer(1) && cfg.is_msa_layer(2));
    let mc = cfg.moe.expect("moe");
    assert!(mc.norm_w);
    assert_eq!(mc.scale, 2.5);
}

#[test]
fn minimax_m3_refuses_missing_or_invalid_keys_and_tensors() {
    let names = minimax_m3_tensor_names(1, &[false, true, true]);
    let keys_without = |drop: &str| -> Vec<(&str, u32)> {
        MINIMAX_M3_KEYS
            .iter()
            .copied()
            .filter(|(k, _)| *k != drop)
            .collect()
    };

    // Missing rms_epsilon, expert_gating_func, block_size, local_blocks, expert_shared_count.
    let err = refusal(config_from_fixture(
        "mm3-no-eps",
        &minimax_m3_fixture(MINIMAX_M3_KEYS, None, &names),
    ));
    assert!(err.contains("layer_norm_rms_epsilon missing"), "{err}");

    for required_key in [
        "expert_gating_func",
        "attention.indexer.block_size",
        "attention.indexer.local_blocks",
        "expert_shared_count",
    ] {
        let err = refusal(config_from_fixture(
            "mm3-missing-key",
            &minimax_m3_fixture(&keys_without(required_key), Some(1e-6), &names),
        ));
        assert!(err.contains(&format!("{required_key} missing")), "{err}");
    }

    // `block_size == 0` is refused.
    let mut zero_blk = keys_without("attention.indexer.block_size");
    zero_blk.push(("attention.indexer.block_size", 0));
    let err = refusal(config_from_fixture(
        "mm3-zero-blk",
        &minimax_m3_fixture(&zero_blk, Some(1e-6), &names),
    ));
    assert!(err.contains("attention.indexer.block_size"), "{err}");

    // `indexer.head_count != n_kv` is refused.
    let mut bad_ix_heads = keys_without("attention.indexer.head_count");
    bad_ix_heads.push(("attention.indexer.head_count", 4));
    let err = refusal(config_from_fixture(
        "mm3-ix-heads",
        &minimax_m3_fixture(&bad_ix_heads, Some(1e-6), &names),
    ));
    assert!(err.contains("attention.indexer.head_count = 4"), "{err}");

    // `indexer.key_length < rope_dim` is refused.
    let mut narrow_ix = keys_without("attention.indexer.key_length");
    narrow_ix.push(("attention.indexer.key_length", 4));
    let err = refusal(config_from_fixture(
        "mm3-narrow-ix",
        &minimax_m3_fixture(&narrow_ix, Some(1e-6), &names),
    ));
    assert!(err.contains("attention.indexer.key_length = 4"), "{err}");

    // Missing required tensor and unexpected extra tensor.
    for missing in [
        "output.weight",
        "blk.1.indexer.q_proj.weight",
        "blk.2.ffn_gate_shexp.weight",
    ] {
        let trimmed: Vec<String> = names
            .iter()
            .filter(|n| n.as_str() != missing)
            .cloned()
            .collect();
        let err = refusal(config_from_fixture(
            "mm3-missing-tensor",
            &minimax_m3_fixture(MINIMAX_M3_KEYS, Some(1e-6), &trimmed),
        ));
        assert!(err.contains(&format!("{missing} is missing")), "{err}");
    }

    let mut extra = minimax_m3_fixture(MINIMAX_M3_KEYS, Some(1e-6), &names);
    extra.tensors.push(TensorSpec::new(
        "blk.0.indexer.q_proj.weight",
        vec![8],
        Fill::Exact(vec![0.0; 8]),
    ));
    let err = refusal(config_from_fixture("mm3-extra-tensor", &extra));
    assert!(
        err.contains("blk.0.indexer.q_proj.weight is not a tensor"),
        "{err}"
    );
}
