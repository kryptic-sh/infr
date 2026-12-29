//! `config` tests for `dots3note` (`dots3note.rs`): per-layer SWA/full MLA geometry, DSA
//! lightning indexer (`attention.indexer.types` and `norm_eps = 1e-6`), `attn_k_norm`, head-wise
//! `attn_gate`, dense lead + MoE (`exp_probs_b.bias`) + shared expert, optional tied
//! `output.weight`, skipped NextN blocks, and metadata/tensor refusals.

use super::*;
use infr_core::graph::MoeGating;

#[expect(
    clippy::too_many_arguments,
    reason = "dots3note test fixture toggles SWA/full head counts, MoE gating, NextN, and tied output"
)]
fn dots3note_fixture(
    dense_lead: u32,
    head_counts: [u32; 4],
    gating_func: Option<u8>,
    shared_count: u32,
    with_output: bool,
    n_nextn: u32,
    swa_pattern: [bool; 4],
    indexer_types: [bool; 4],
) -> SyntheticModel {
    let n_trunk = 4u32;
    let n_all = n_trunk + n_nextn;
    let mut head_arr: Vec<u32> = head_counts.to_vec();
    head_arr.extend(std::iter::repeat_n(head_counts[0], n_nextn as usize));

    let mut swa_arr: Vec<bool> = swa_pattern.to_vec();
    swa_arr.extend(std::iter::repeat_n(true, n_nextn as usize));

    let mut ix_arr: Vec<bool> = indexer_types.to_vec();
    ix_arr.extend(std::iter::repeat_n(false, n_nextn as usize));

    let mut model = arch_fixture(
        "dots3note",
        &[
            ("block_count", n_all),
            ("embedding_length", 32),
            ("attention.head_count_kv", 1),
            ("attention.q_lora_rank", 12),
            ("attention.kv_lora_rank", 8),
            ("attention.key_length_mla", 14),
            ("attention.value_length_mla", 10),
            ("attention.kv_lora_rank_swa", 6),
            ("attention.key_length_mla_swa", 12),
            ("attention.value_length_mla_swa", 8),
            ("attention.sliding_window", 4),
            ("attention.indexer.head_count", 2),
            ("attention.indexer.key_length", 64),
            ("attention.indexer.top_k", 3),
            ("rope.dimension_count", 4),
            ("feed_forward_length", 48),
            ("leading_dense_block_count", dense_lead),
            ("expert_count", 4),
            ("expert_used_count", 2),
            ("expert_feed_forward_length", 24),
            ("expert_shared_count", shared_count),
        ],
    );
    model.meta.extend([
        (
            "dots3note.attention.head_count".into(),
            Meta::U32Arr(head_arr),
        ),
        (
            "dots3note.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(1e-6),
        ),
        ("dots3note.rope.freq_base".into(), Meta::F32(1e6)),
        ("dots3note.rope.freq_base_swa".into(), Meta::F32(1e4)),
        (
            "dots3note.attention.sliding_window_pattern".into(),
            Meta::BoolArr(swa_arr),
        ),
        (
            "dots3note.attention.indexer.types".into(),
            Meta::BoolArr(ix_arr),
        ),
    ]);
    if let Some(gf) = gating_func {
        model.meta.push((
            "dots3note.expert_gating_func".into(),
            Meta::U32(u32::from(gf)),
        ));
    }
    if n_nextn > 0 {
        model
            .meta
            .push(("dots3note.nextn_predict_layers".into(), Meta::U32(n_nextn)));
    }

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![32, 16], Fill::Rand(0.1)),
        TensorSpec::new("output_norm.weight", vec![32], Fill::Gain),
    ];
    if with_output {
        tensors.push(TensorSpec::new(
            "output.weight",
            vec![32, 16],
            Fill::Rand(0.1),
        ));
    }

    for l in 0..n_trunk as usize {
        let p = |n: &str| format!("blk.{l}.{n}");
        let is_swa = swa_pattern[l];
        let nh = head_counts[l] as usize;
        let kv_lora = if is_swa { 6 } else { 8 };
        let k_mla = if is_swa { 12 } else { 14 };
        let k_nope = k_mla - 4;
        let v_mla = if is_swa { 8 } else { 10 };

        for (name, shape, fill) in [
            ("attn_norm.weight", vec![32], Fill::Gain),
            ("ffn_norm.weight", vec![32], Fill::Gain),
            ("attn_q_a.weight", vec![32, 12], Fill::Rand(0.1)),
            ("attn_q_a_norm.weight", vec![12], Fill::Gain),
            ("attn_q_b.weight", vec![12, nh * k_mla], Fill::Rand(0.1)),
            (
                "attn_kv_a_mqa.weight",
                vec![32, kv_lora + 4],
                Fill::Rand(0.1),
            ),
            ("attn_kv_a_norm.weight", vec![kv_lora], Fill::Gain),
            ("attn_k_norm.weight", vec![4], Fill::Gain),
            (
                "attn_k_b.weight",
                vec![k_nope, kv_lora, nh],
                Fill::Rand(0.1),
            ),
            ("attn_v_b.weight", vec![kv_lora, v_mla, nh], Fill::Rand(0.1)),
            ("attn_output.weight", vec![nh * v_mla, 32], Fill::Rand(0.1)),
            ("attn_gate.weight", vec![32, nh], Fill::Rand(0.1)),
        ] {
            tensors.push(TensorSpec::new(p(name), shape, fill));
        }

        if indexer_types[l] {
            for (name, shape, fill) in [
                ("indexer.k_norm.weight", vec![64], Fill::Gain),
                ("indexer.k_norm.bias", vec![64], Fill::Rand(0.05)),
                ("indexer.proj.weight", vec![32, 2], Fill::Rand(0.1)),
                ("indexer.attn_k.weight", vec![32, 64], Fill::Rand(0.1)),
                ("indexer.attn_q_b.weight", vec![12, 2 * 64], Fill::Rand(0.1)),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, fill));
            }
        }

        if l < dense_lead as usize {
            for (name, shape) in [
                ("ffn_gate.weight", vec![32, 48]),
                ("ffn_up.weight", vec![32, 48]),
                ("ffn_down.weight", vec![48, 32]),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, Fill::Rand(0.1)));
            }
        } else {
            let sff = (24 * shared_count.max(1)) as usize;
            for (name, shape) in [
                ("ffn_gate_inp.weight", vec![32, 4]),
                ("exp_probs_b.bias", vec![4]),
                ("ffn_gate_exps.weight", vec![32, 24, 4]),
                ("ffn_up_exps.weight", vec![32, 24, 4]),
                ("ffn_down_exps.weight", vec![24, 32, 4]),
                ("ffn_gate_shexp.weight", vec![32, sff]),
                ("ffn_up_shexp.weight", vec![32, sff]),
                ("ffn_down_shexp.weight", vec![sff, 32]),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, Fill::Rand(0.1)));
            }
        }
    }

    for l in n_trunk..n_all {
        tensors.push(TensorSpec::new(
            format!("blk.{l}.nextn.eh_proj.weight"),
            vec![64, 32],
            Fill::Rand(0.1),
        ));
    }

    model.tensors = tensors;
    model
}

#[test]
fn dots3note_parses_swa_full_mla_dsa_moe_and_nextn() {
    let model = dots3note_fixture(
        1,
        [4, 2, 4, 2],
        Some(2),
        1,
        true,
        1,
        [true, false, true, false],
        [false, true, false, true],
    );
    let cfg = config_from_fixture("dots3note-ok", &model).expect("dots3note parses");
    assert!(cfg.dots3note && cfg.has_mla() && cfg.has_indexer() && !cfg.is_lite);
    assert!(!cfg.qk_norm && !cfg.permute_qk_neox);
    assert_eq!(cfg.norm_eps, 1e-6);
    assert_eq!((cfg.n_head, cfg.n_head_swa, cfg.max_n_head()), (2, 4, 4));
    assert_eq!((cfg.kv_lora_rank, cfg.kv_lora_rank_swa), (8, 6));
    assert_eq!((cfg.head_k_mla, cfg.head_k_mla_swa), (10, 8));
    assert_eq!((cfg.v_head_dim, cfg.v_head_dim_swa), (10, 8));
    assert_eq!(cfg.layer_kv_lora_rank(0), 6);
    assert_eq!(cfg.layer_kv_lora_rank(1), 8);
    assert_eq!(cfg.layer_head_k_mla(0), 8);
    assert_eq!(cfg.layer_head_k_mla(1), 10);
    assert_eq!(cfg.layer_v_head_dim(0), 8);
    assert_eq!(cfg.layer_v_head_dim(1), 10);
    assert_eq!(cfg.swa_window, 4);
    assert_eq!((cfg.rope_theta, cfg.swa_rope_theta), (1e6, 1e4));
    assert!(cfg.is_swa_layer(0) && !cfg.is_swa_layer(1));
    assert!(!cfg.has_full_indexer(0) && cfg.has_full_indexer(1));
    assert_eq!(cfg.n_layer, 4);
    assert_eq!(cfg.n_layer_nextn, 1);
    assert_eq!(cfg.shexp_ff, 24);
    assert_eq!(cfg.moe.expect("MoE").gating, MoeGating::Sigmoid);

    // Tied output.weight and all-MoE without feed_forward_length.
    let mut tied = dots3note_fixture(
        0,
        [4, 4, 4, 4],
        Some(1),
        2,
        false,
        0,
        [true, false, true, false],
        [false, true, false, true],
    );
    tied.meta
        .retain(|(k, _)| k != "dots3note.feed_forward_length");
    let cfg_tied = config_from_fixture("dots3note-tied", &tied).expect("tied dots3note parses");
    assert_eq!(cfg_tied.shexp_ff, 48);
    assert_eq!(cfg_tied.moe.expect("MoE").gating, MoeGating::Softmax);
}

#[test]
fn dots3note_refuses_invalid_metadata_and_mismatched_tensors() {
    // Missing `rope.freq_base_swa`.
    let mut no_swa_base = dots3note_fixture(
        1,
        [4, 4, 4, 4],
        Some(2),
        1,
        true,
        0,
        [true, false, true, false],
        [false, true, false, true],
    );
    no_swa_base
        .meta
        .retain(|(k, _)| k != "dots3note.rope.freq_base_swa");
    let err_sb = config_from_fixture("d3n-no-swa-base", &no_swa_base)
        .expect_err("missing rope.freq_base_swa must fail")
        .to_string();
    assert!(err_sb.contains("rope.freq_base_swa"), "{err_sb}");

    // Mismatched `indexer.types` vs `sliding_window_pattern`.
    let mismatch = dots3note_fixture(
        1,
        [4, 4, 4, 4],
        Some(2),
        1,
        true,
        0,
        [true, false, true, false],
        [true, true, false, true],
    );
    let err_ix = config_from_fixture("d3n-ix-mismatch", &mismatch)
        .expect_err("indexer on SWA layer must fail")
        .to_string();
    assert!(err_ix.contains("SWA layer 0"), "{err_ix}");

    // Missing `attn_k_norm.weight`.
    let mut no_knorm = dots3note_fixture(
        1,
        [4, 4, 4, 4],
        Some(2),
        1,
        true,
        0,
        [true, false, true, false],
        [false, true, false, true],
    );
    no_knorm
        .tensors
        .retain(|t| t.name != "blk.0.attn_k_norm.weight");
    let err_kn = config_from_fixture("d3n-no-knorm", &no_knorm)
        .expect_err("missing attn_k_norm.weight must fail")
        .to_string();
    assert!(err_kn.contains("blk.0.attn_k_norm.weight"), "{err_kn}");

    // Missing `attn_gate.weight`.
    let mut no_gate = dots3note_fixture(
        1,
        [4, 4, 4, 4],
        Some(2),
        1,
        true,
        0,
        [true, false, true, false],
        [false, true, false, true],
    );
    no_gate
        .tensors
        .retain(|t| t.name != "blk.1.attn_gate.weight");
    let err_gate = config_from_fixture("d3n-no-gate", &no_gate)
        .expect_err("missing attn_gate.weight must fail")
        .to_string();
    assert!(err_gate.contains("blk.1.attn_gate.weight"), "{err_gate}");
}
