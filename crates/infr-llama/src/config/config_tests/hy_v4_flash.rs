//! `config`'s tests of `hy_v4_flash.rs` and `hy_v4_flash` parsing/refusals.

use super::*;

const HY_V4_FLASH_KEYS: &[(&str, u32)] = &[
    ("block_count", 3),
    ("embedding_length", 32),
    ("feed_forward_length", 48),
    ("leading_dense_block_count", 1),
    ("attention.q_lora_rank", 16),
    ("attention.kv_lora_rank", 12),
    ("attention.key_length_mla", 14),
    ("attention.value_length_mla", 10),
    ("rope.dimension_count", 6),
    ("attention.sliding_window", 16),
    ("attention.indexer.head_count", 2),
    ("attention.indexer.key_length", 10),
    ("attention.indexer.top_k", 4),
    ("attention.indexer.kpool", 2),
    ("expert_count", 4),
    ("expert_used_count", 2),
    ("expert_feed_forward_length", 20),
    ("expert_shared_count", 2),
    ("expert_gating_func", 2),
    ("hyper_connection.count", 2),
];

fn hy_v4_flash_tensor_names(
    dense_lead: usize,
    swa: &[bool],
    engram_layers: &[usize],
    latent: bool,
    nextn: usize,
) -> Vec<String> {
    let mut names = vec![
        "output_norm.weight".into(),
        "output.weight".into(),
        "output_hc_fn.weight".into(),
        "output_hc_base.weight".into(),
        "output_hc_scale.weight".into(),
    ];
    if !engram_layers.is_empty() {
        names.push("per_layer_token_embd.weight".into());
    }
    for (l, &is_swa) in swa.iter().enumerate() {
        for n in [
            "attn_norm.weight",
            "attn_sinks.weight",
            "attn_q_a.weight",
            "attn_q_a_norm.weight",
            "attn_q_b.weight",
            "attn_kv_a_mqa.weight",
            "attn_kv_a_norm.weight",
            "attn_k_b.weight",
            "attn_v_b.weight",
            "attn_output.weight",
            "attn_gate.weight",
            "post_attention_norm.weight",
            "hc_attn_fn.weight",
            "hc_attn_base.weight",
            "hc_attn_scale.weight",
            "hc_ffn_fn.weight",
            "hc_ffn_base.weight",
            "hc_ffn_scale.weight",
            "ffn_norm.weight",
            "post_ffw_norm.weight",
        ] {
            names.push(format!("blk.{l}.{n}"));
        }
        if !is_swa {
            for n in [
                "indexer.attn_k.weight",
                "indexer.k_norm.weight",
                "indexer_compressor_value.weight",
                "indexer_compressor_gate.weight",
                "indexer_compressor_ape.weight",
                "indexer_compressor_norm.weight",
                "indexer.attn_q_b.weight",
                "indexer.proj.weight",
            ] {
                names.push(format!("blk.{l}.{n}"));
            }
        }
        if engram_layers.contains(&l) {
            for n in [
                "engram_kv.weight",
                "engram_kv_b.weight",
                "engram_gate.weight",
                "engram_lookup_norm.weight",
                "engram_pre_gamma.weight",
                "engram_hc_scale.weight",
            ] {
                names.push(format!("blk.{l}.{n}"));
            }
        }
        if l < dense_lead {
            for n in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                names.push(format!("blk.{l}.{n}"));
            }
        } else {
            for n in [
                "ffn_gate_inp.weight",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
                "ffn_gate_shexp.weight",
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
                "exp_probs_b.bias",
            ] {
                names.push(format!("blk.{l}.{n}"));
            }
            if latent {
                names.push(format!("blk.{l}.ffn_routed_down.weight"));
                names.push(format!("blk.{l}.ffn_routed_up.weight"));
            }
        }
    }
    for n in 0..nextn {
        names.push(format!("blk.{}.attn_norm.weight", swa.len() + n));
    }
    names
}

fn hy_v4_flash_fixture(
    keys: &[(&str, u32)],
    swa_pattern: &[u32],
    head_counts: &[u32],
    indexer_types: &[u32],
    names: &[String],
) -> SyntheticModel {
    let mut m = arch_fixture("hy_v4_flash", keys);
    m.meta.push((
        "hy_v4_flash.attention.layer_norm_rms_epsilon".into(),
        Meta::F32(1e-6),
    ));
    m.meta
        .push(("hy_v4_flash.rope.freq_base".into(), Meta::F32(100_000.0)));
    m.meta
        .push(("hy_v4_flash.rope.freq_base_swa".into(), Meta::F32(10_000.0)));
    m.meta.push((
        "hy_v4_flash.hyper_connection.epsilon".into(),
        Meta::F32(0.05),
    ));
    m.meta.push((
        "hy_v4_flash.hyper_connection.magnitude".into(),
        Meta::F32(1.5),
    ));
    m.meta.push((
        "hy_v4_flash.attention.sliding_window_pattern".into(),
        Meta::U32Arr(swa_pattern.to_vec()),
    ));
    m.meta.push((
        "hy_v4_flash.attention.head_count".into(),
        Meta::U32Arr(head_counts.to_vec()),
    ));
    m.meta
        .push(("hy_v4_flash.attention.head_count_kv".into(), Meta::U32(1)));
    m.meta.push((
        "hy_v4_flash.attention.indexer.types".into(),
        Meta::U32Arr(indexer_types.to_vec()),
    ));
    m.tensors.extend(
        names
            .iter()
            .map(|n| TensorSpec::new(n.clone(), vec![8], Fill::Exact(vec![0.0; 8]))),
    );
    m
}

fn add_engram_meta(m: &mut SyntheticModel, layers: &[u32]) {
    let mk = |k: &str| format!("hy_v4_flash.{k}");
    let n_e = layers.len();
    let n_gram = 3usize;
    let heads_per_ngram = 1usize;
    let n_cols = (n_gram - 1) * heads_per_ngram;
    m.meta
        .push((mk("ple.layers"), Meta::U32Arr(layers.to_vec())));
    m.meta
        .push((mk("ple.ngram_size"), Meta::U32(n_gram as u32)));
    m.meta
        .push((mk("ple.heads_per_ngram"), Meta::U32(heads_per_ngram as u32)));
    m.meta
        .push((mk("embedding_length_per_layer_input"), Meta::U32(8)));
    m.meta.push((
        mk("ple.layer_multipliers"),
        Meta::U64Arr((0..n_e * n_gram).map(|i| (i as u64) * 2 + 3).collect()),
    ));
    m.meta.push((
        mk("ple.head_offsets"),
        Meta::U64Arr((0..n_e * n_cols).map(|i| (i as u64) * 5).collect()),
    ));
    m.meta.push((
        mk("ple.head_vocab_sizes"),
        Meta::U64Arr(vec![5; n_e * n_cols]),
    ));
    m.meta.push((mk("engram.pad_token_id"), Meta::U32(0)));
    m.meta
        .push((mk("engram.token_map"), Meta::I32Arr(vec![0, 1, -1, 2])));
}

#[test]
fn hy_v4_flash_parses_hybrid_swa_kpool_latent_moe_engram_and_mrope() {
    let swa = [true, false, true];
    let names = hy_v4_flash_tensor_names(1, &swa, &[0, 2], true, 1);
    let mut keys = HY_V4_FLASH_KEYS.to_vec();
    keys[0] = ("block_count", 4);
    let mut m = hy_v4_flash_fixture(&keys, &[1, 0, 1, 0], &[4, 2, 4, 2], &[0, 1, 0], &names);
    m.meta
        .push(("hy_v4_flash.nextn_predict_layers".into(), Meta::U32(1)));
    m.meta
        .push(("hy_v4_flash.expert_latent_length".into(), Meta::U32(16)));
    m.meta
        .push(("hy_v4_flash.swiglu_clamp_exp".into(), Meta::F32(6.5)));
    m.meta.push((
        "hy_v4_flash.rope.dimension_sections".into(),
        Meta::I32Arr(vec![1, 1, 1, 0]),
    ));
    m.meta
        .push(("hy_v4_flash.expert_weights_norm".into(), Meta::Bool(true)));
    m.meta
        .push(("hy_v4_flash.expert_weights_scale".into(), Meta::F32(2.5)));
    add_engram_meta(&mut m, &[0, 2]);

    let cfg = config_from_fixture("hyv4flash-ok", &m).expect("hy_v4_flash fixture must parse");
    assert!(cfg.hy_v4_flash && !cfg.hy_v4 && !cfg.deepseek2 && !cfg.deepseek4);
    assert!(cfg.is_hy_v4_core() && cfg.sandwich_norm);
    assert_eq!(
        (cfg.n_layer, cfg.n_layer_nextn, cfg.n_layer_dense_lead),
        (3, 1, 1)
    );
    assert_eq!((cfg.n_head, cfg.n_head_swa, cfg.max_n_head()), (2, 4, 4));
    assert_eq!(
        (
            cfg.layer_n_head(0),
            cfg.layer_n_head(1),
            cfg.layer_n_head(2)
        ),
        (4, 2, 4)
    );
    assert!(cfg.is_swa_layer(0) && !cfg.is_swa_layer(1) && cfg.is_swa_layer(2));
    assert_eq!(cfg.layer_rope_theta(0), 10_000.0);
    assert_eq!(cfg.layer_rope_theta(1), 100_000.0);
    assert_eq!(cfg.expert_latent_length, 16);
    assert_eq!(cfg.indexer_kpool, 2);
    assert!(cfg.indexer_kpool_select_tail);
    assert!(!cfg.is_indexer_full(0) && cfg.is_indexer_full(1) && !cfg.is_indexer_full(2));
    assert!(!cfg.has_shared_indexer() && cfg.has_unrewindable_state());
    assert_eq!(cfg.rope_sections, [1, 1, 1, 0]);
    assert!(cfg.dsv41_engram.is_some());
    assert_eq!(cfg.swiglu_clamp_exp, vec![6.5; 3]);
    let mc = cfg.moe.expect("moe");
    assert_eq!(mc.gating, infr_core::graph::MoeGating::Sigmoid);
    assert!(mc.norm_w && mc.scale == 2.5);
}

#[test]
fn hy_v4_flash_refuses_bad_kpool_swa_indexer_rope_sections_and_extra_tensors() {
    let swa = [true, false, true];
    let base_names = hy_v4_flash_tensor_names(1, &swa, &[], false, 0);

    // Kpool must divide top_k (and reserve tail when kpool_select_tail=true).
    let mut bad_tail = hy_v4_flash_fixture(
        HY_V4_FLASH_KEYS,
        &[1, 0, 1],
        &[4, 2, 4],
        &[0, 1, 0],
        &base_names,
    );
    for (k, val) in &mut bad_tail.meta {
        if k == "hy_v4_flash.attention.indexer.top_k" {
            *val = Meta::U32(2);
        }
    }
    let err = refusal(config_from_fixture("hyv4flash-bad-tail", &bad_tail));
    assert!(err.contains("tail"), "{err}");

    // Disabling kpool_select_tail lets top_k == kpool.
    bad_tail.meta.push((
        "hy_v4_flash.attention.indexer.kpool_select_tail".into(),
        Meta::Bool(false),
    ));
    let cfg = config_from_fixture("hyv4flash-no-tail", &bad_tail).expect("no-tail kpool parses");
    assert!(!cfg.indexer_kpool_select_tail);

    // SWA layer cannot own an indexer.
    let mut swa_ix = hy_v4_flash_fixture(
        HY_V4_FLASH_KEYS,
        &[1, 0, 1],
        &[4, 2, 4],
        &[1, 1, 0],
        &base_names,
    );
    let err = refusal(config_from_fixture("hyv4flash-swa-ix", &swa_ix));
    assert!(err.contains("sliding-window"), "{err}");

    // Active M-RoPE sections must sum to rope_dim / 2.
    for (k, val) in &mut swa_ix.meta {
        if k == "hy_v4_flash.attention.indexer.types" {
            *val = Meta::U32Arr(vec![0, 1, 0]);
        }
    }
    swa_ix.meta.push((
        "hy_v4_flash.rope.dimension_sections".into(),
        Meta::I32Arr(vec![1, 1, 2, 0]),
    ));
    let err = refusal(config_from_fixture("hyv4flash-bad-mrope", &swa_ix));
    assert!(err.contains("rope_dim / 2"), "{err}");

    // Unexpected indexer tensor on SWA layer.
    let mut extra = hy_v4_flash_tensor_names(1, &swa, &[], false, 0);
    extra.push("blk.0.indexer.proj.weight".into());
    let bad_extra =
        hy_v4_flash_fixture(HY_V4_FLASH_KEYS, &[1, 0, 1], &[4, 2, 4], &[0, 1, 0], &extra);
    let err = refusal(config_from_fixture("hyv4flash-extra-ix", &bad_extra));
    assert!(err.contains("blk.0.indexer.proj.weight"), "{err}");
}
