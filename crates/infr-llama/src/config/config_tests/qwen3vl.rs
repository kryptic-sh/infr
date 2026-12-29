//! `config`'s tests of `qwen3vl.rs` and `qwen3vl` / `qwen3vlmoe` parsing, shape checks, and
//! refusals.

use super::*;
use crate::seam::wshape::check_weight_shape;

const QWEN3VL_DENSE_KEYS: &[(&str, u32)] = &[
    ("block_count", 2),
    ("embedding_length", 64),
    ("feed_forward_length", 96),
    ("attention.head_count", 4),
    ("attention.head_count_kv", 2),
    ("attention.key_length", 16),
    ("attention.value_length", 16),
    ("rope.dimension_count", 16),
];

const QWEN3VL_MOE_KEYS: &[(&str, u32)] = &[
    ("block_count", 2),
    ("embedding_length", 64),
    ("feed_forward_length", 32),
    ("attention.head_count", 4),
    ("attention.head_count_kv", 2),
    ("attention.key_length", 16),
    ("attention.value_length", 16),
    ("rope.dimension_count", 16),
    ("expert_count", 4),
    ("expert_used_count", 2),
    ("expert_feed_forward_length", 32),
];

fn qwen3vl_dense_tensor_names(with_output: bool, fused_qkv: bool) -> Vec<String> {
    let mut names = vec!["output_norm.weight".into()];
    if with_output {
        names.push("output.weight".into());
    }
    for l in 0..2 {
        names.push(format!("blk.{l}.attn_norm.weight"));
        if fused_qkv {
            names.push(format!("blk.{l}.attn_qkv.weight"));
        } else {
            names.push(format!("blk.{l}.attn_q.weight"));
            names.push(format!("blk.{l}.attn_k.weight"));
            names.push(format!("blk.{l}.attn_v.weight"));
        }
        for n in [
            "attn_output.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "ffn_norm.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ] {
            names.push(format!("blk.{l}.{n}"));
        }
    }
    names
}

fn qwen3vl_moe_tensor_names(with_output: bool, fused_qkv: bool) -> Vec<String> {
    let mut names = vec!["output_norm.weight".into()];
    if with_output {
        names.push("output.weight".into());
    }
    for l in 0..2 {
        names.push(format!("blk.{l}.attn_norm.weight"));
        if fused_qkv {
            names.push(format!("blk.{l}.attn_qkv.weight"));
        } else {
            names.push(format!("blk.{l}.attn_q.weight"));
            names.push(format!("blk.{l}.attn_k.weight"));
            names.push(format!("blk.{l}.attn_v.weight"));
        }
        for n in [
            "attn_output.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "ffn_norm.weight",
            "ffn_gate_inp.weight",
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ] {
            names.push(format!("blk.{l}.{n}"));
        }
    }
    names
}

fn qwen3vl_fixture(
    arch: &str,
    keys: &[(&str, u32)],
    rms_eps: Option<f32>,
    names: &[String],
) -> SyntheticModel {
    let mut m = arch_fixture(arch, keys);
    if let Some(eps) = rms_eps {
        m.meta.push((
            format!("{arch}.attention.layer_norm_rms_epsilon"),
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
fn qwen3vl_dense_parses_imrope_sections_deepstack_and_tied_output() {
    let names = qwen3vl_dense_tensor_names(false, false);
    let mut m = qwen3vl_fixture("qwen3vl", QWEN3VL_DENSE_KEYS, Some(1e-6), &names);
    m.meta
        .push(("qwen3vl.n_deepstack_layers".into(), Meta::U32(3)));
    let cfg = config_from_fixture("q3vl-dense-parse", &m).expect("qwen3vl dense parses");
    assert!(
        cfg.qwen3vl
            && cfg.qk_norm
            && !cfg.permute_qk_neox
            && !cfg.full_proj_qk_norm
            && !cfg.post_rope_qk_norm
    );
    assert!(cfg.moe.is_none());
    assert_eq!(cfg.n_deepstack_layers, 3);
    assert_eq!(cfg.rope_sections, [3, 3, 2, 0]);
    assert_eq!((cfg.n_layer, cfg.n_embd, cfg.n_ff), (2, 64, 96));
    assert_eq!(
        (cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rope_dim),
        (4, 2, 16, 16)
    );
}

#[test]
fn qwen3vlmoe_parses_imrope_deepstack_scalar_and_array_expert_ff() {
    let names = qwen3vl_moe_tensor_names(true, true);
    let mut m = qwen3vl_fixture("qwen3vlmoe", QWEN3VL_MOE_KEYS, Some(1e-6), &names);
    m.meta
        .push(("qwen3vlmoe.n_deepstack_layers".into(), Meta::U32(3)));
    let cfg = config_from_fixture("q3vl-moe-scalar", &m).expect("qwen3vlmoe scalar parses");
    assert!(cfg.qwen3vl && cfg.qk_norm);
    assert_eq!(cfg.n_deepstack_layers, 3);
    assert_eq!(cfg.rope_sections, [3, 3, 2, 0]);
    let mc = cfg.moe.expect("qwen3vlmoe has MoeConfig");
    assert_eq!((mc.n_expert, mc.n_used, mc.n_ff_exp), (4, 2, 32));
    assert_eq!(mc.gating, infr_core::graph::MoeGating::Softmax);
    assert!(mc.norm_w && !mc.weight_before);

    // Array `expert_feed_forward_length` and omitted `feed_forward_length` both work as in
    // `qwen3vlmoe.cpp`.
    m.meta.retain(|(k, _)| {
        k != "qwen3vlmoe.expert_feed_forward_length" && k != "qwen3vlmoe.feed_forward_length"
    });
    m.meta.push((
        "qwen3vlmoe.expert_feed_forward_length".into(),
        Meta::U32Arr(vec![24, 24]),
    ));
    let cfg_arr = config_from_fixture("q3vl-moe-arr", &m).expect("qwen3vlmoe array parses");
    assert_eq!(cfg_arr.moe.expect("moe").n_ff_exp, 24);
}

#[test]
fn qwen3vl_requires_rope_sections_and_refuses_unrotated_pairs() {
    let names = qwen3vl_dense_tensor_names(true, false);
    let mut missing = qwen3vl_fixture("qwen3vl", QWEN3VL_DENSE_KEYS, Some(1e-6), &names);
    missing
        .meta
        .retain(|(k, _)| k != "qwen3vl.rope.dimension_sections");
    let why = refusal(config_from_fixture("q3vl-missing-sec", &missing));
    assert!(
        why.contains("qwen3vl.rope.dimension_sections is missing"),
        "{why}"
    );

    let mut unrot = qwen3vl_fixture("qwen3vl", QWEN3VL_DENSE_KEYS, Some(1e-6), &names);
    unrot
        .meta
        .retain(|(k, _)| k != "qwen3vl.rope.dimension_sections");
    // Over 8 pairs (head_dim = 16), [4, 2, 2, 0] sends pair 7 (%3 == 1 >= 3*2) to stream 3.
    unrot.meta.push((
        "qwen3vl.rope.dimension_sections".into(),
        Meta::U32Arr(vec![4, 2, 2, 0]),
    ));
    let why = refusal(config_from_fixture("q3vl-unrot-sec", &unrot));
    assert!(why.contains("rotary pair 7 of 8"), "{why}");
}

#[test]
fn qwen3vl_refuses_invalid_hparams_and_tensors() {
    let dense_names = qwen3vl_dense_tensor_names(true, false);

    // Non-causal attention refused.
    let mut non_causal = qwen3vl_fixture("qwen3vl", QWEN3VL_DENSE_KEYS, Some(1e-6), &dense_names);
    non_causal
        .meta
        .push(("qwen3vl.attention.causal".into(), Meta::Bool(false)));
    assert!(
        refusal(config_from_fixture("q3vl-noncausal", &non_causal)).contains("non-causal"),
        "expected non-causal refusal"
    );

    // value_length != head_dim refused.
    let mut bad_val: Vec<(&str, u32)> = QWEN3VL_DENSE_KEYS
        .iter()
        .copied()
        .filter(|(k, _)| *k != "attention.value_length")
        .collect();
    bad_val.push(("attention.value_length", 8));
    let m = qwen3vl_fixture("qwen3vl", &bad_val, Some(1e-6), &dense_names);
    assert!(
        refusal(config_from_fixture("q3vl-bad-val", &m)).contains("differs from key width"),
        "expected value_length refusal"
    );

    // Partial RoPE (rope_dim != head_dim) refused.
    let mut partial: Vec<(&str, u32)> = QWEN3VL_DENSE_KEYS
        .iter()
        .copied()
        .filter(|(k, _)| *k != "rope.dimension_count")
        .collect();
    partial.push(("rope.dimension_count", 8));
    let m = qwen3vl_fixture("qwen3vl", &partial, Some(1e-6), &dense_names);
    assert!(
        refusal(config_from_fixture("q3vl-partial-rope", &m)).contains("must equal head_dim"),
        "expected partial rope refusal"
    );

    // Dense arch with expert_count > 0 refused.
    let mut dense_with_exps =
        qwen3vl_fixture("qwen3vl", QWEN3VL_DENSE_KEYS, Some(1e-6), &dense_names);
    dense_with_exps
        .meta
        .push(("qwen3vl.expert_count".into(), Meta::U32(4)));
    assert!(
        refusal(config_from_fixture("q3vl-dense-exps", &dense_with_exps)).contains("qwen3vlmoe"),
        "expected dense-only refusal"
    );

    // Missing tensor refused.
    let mut missing_tensor = dense_names.clone();
    missing_tensor.retain(|n| n != "blk.1.attn_q_norm.weight");
    let m = qwen3vl_fixture("qwen3vl", QWEN3VL_DENSE_KEYS, Some(1e-6), &missing_tensor);
    assert!(
        refusal(config_from_fixture("q3vl-missing-t", &m)).contains("blk.1.attn_q_norm.weight"),
        "expected missing tensor refusal"
    );

    // Unexpected extra tensor refused.
    let mut extra_tensor = dense_names;
    extra_tensor.push("blk.0.unexpected_vision_tap.weight".into());
    let m = qwen3vl_fixture("qwen3vl", QWEN3VL_DENSE_KEYS, Some(1e-6), &extra_tensor);
    assert!(
        refusal(config_from_fixture("q3vl-extra-t", &m)).contains("unexpected_vision_tap.weight"),
        "expected extra tensor refusal"
    );
}

#[test]
fn qwen3vlmoe_refuses_unsupported_moe_routing_and_checks_wshapes() {
    let moe_names = qwen3vl_moe_tensor_names(false, false);

    // Group-limited routing refused.
    let mut grouped = qwen3vl_fixture("qwen3vlmoe", QWEN3VL_MOE_KEYS, Some(1e-6), &moe_names);
    grouped
        .meta
        .push(("qwen3vlmoe.expert_group_count".into(), Meta::U32(2)));
    assert!(
        refusal(config_from_fixture("q3vl-moe-grp", &grouped)).contains("group-limited routing"),
        "expected group-limited refusal"
    );

    // Non-softmax gating refused.
    let mut sigmoid = qwen3vl_fixture("qwen3vlmoe", QWEN3VL_MOE_KEYS, Some(1e-6), &moe_names);
    sigmoid
        .meta
        .push(("qwen3vlmoe.expert_gating_func".into(), Meta::U32(2)));
    assert!(
        refusal(config_from_fixture("q3vl-moe-sig", &sigmoid)).contains("only softmax gating"),
        "expected gating refusal"
    );

    // Unnormalized weights refused.
    let mut unnorm = qwen3vl_fixture("qwen3vlmoe", QWEN3VL_MOE_KEYS, Some(1e-6), &moe_names);
    unnorm
        .meta
        .push(("qwen3vlmoe.expert_weights_norm".into(), Meta::Bool(false)));
    assert!(
        refusal(config_from_fixture("q3vl-moe-unnorm", &unnorm))
            .contains("always renormalizes selected top-k"),
        "expected unnormalized refusal"
    );

    // Tensor shape validation via `check_weight_shape`.
    let base = qwen3vl_fixture("qwen3vlmoe", QWEN3VL_MOE_KEYS, Some(1e-6), &moe_names);
    let cfg = config_from_fixture("q3vl-moe-wshape", &base).expect("parses");
    check_weight_shape(&cfg, "token_embd.weight", &[64, 1]).expect("token_embd shape");
    check_weight_shape(&cfg, "blk.0.attn_q_norm.weight", &[16]).expect("q_norm shape");
    check_weight_shape(&cfg, "blk.0.ffn_gate_inp.weight", &[64, 4]).expect("router shape");
    check_weight_shape(&cfg, "blk.0.ffn_gate_exps.weight", &[64, 32, 4]).expect("gate_exps");
    check_weight_shape(&cfg, "blk.0.ffn_down_exps.weight", &[32, 64, 4]).expect("down_exps");
    assert!(
        check_weight_shape(&cfg, "blk.0.ffn_gate_exps.weight", &[64, 16, 4]).is_err(),
        "mismatched expert bank shape must fail"
    );
}

#[test]
fn qwen3tts_parses_smaller_output_head_and_refuses_small_tied_vocab() {
    let names = qwen3vl_dense_tensor_names(true, false);
    let mut small_head = qwen3vl_fixture("qwen3tts", QWEN3VL_DENSE_KEYS, Some(1e-6), &names);
    for t in &mut small_head.tensors {
        if t.name == "token_embd.weight" {
            t.shape = vec![64, 16];
            t.fill = Fill::Exact(vec![0.0; 64 * 16]);
        } else if t.name == "output.weight" {
            t.shape = vec![64, 8];
            t.fill = Fill::Exact(vec![0.0; 64 * 8]);
        }
    }
    let cfg = config_from_fixture("q3tts-small-head", &small_head).expect("qwen3tts small head");
    assert!(cfg.qwen3vl && cfg.qwen3tts && cfg.qk_norm && cfg.moe.is_none());
    assert_eq!(cfg.vocab, 16);
    assert_eq!(cfg.output_vocab, 8);
    assert_eq!(cfg.effective_output_vocab(), 16);
    assert_eq!(cfg.lm_head_vocab(), 8);
    check_weight_shape(&cfg, "output.weight", &[64, 8]).expect("small output.weight matches");
    assert!(check_weight_shape(&cfg, "output.weight", &[64, 16]).is_err());

    // `output.weight` rows > `vocab` refused.
    let mut oversize = qwen3vl_fixture("qwen3tts", QWEN3VL_DENSE_KEYS, Some(1e-6), &names);
    for t in &mut oversize.tensors {
        if t.name == "token_embd.weight" {
            t.shape = vec![64, 16];
            t.fill = Fill::Exact(vec![0.0; 64 * 16]);
        } else if t.name == "output.weight" {
            t.shape = vec![64, 32];
            t.fill = Fill::Exact(vec![0.0; 64 * 32]);
        }
    }
    assert!(
        refusal(config_from_fixture("q3tts-oversize-head", &oversize))
            .contains("invalid head size 32"),
        "expected oversize output head refusal"
    );

    // Absent `output.weight` defaults head size to 3072 in `qwen3vl.cpp`, so `vocab < 3072` fails
    // while `vocab >= 3072` ties cleanly.
    let tied_names = qwen3vl_dense_tensor_names(false, false);
    let mut tied_small = qwen3vl_fixture("qwen3tts", QWEN3VL_DENSE_KEYS, Some(1e-6), &tied_names);
    for t in &mut tied_small.tensors {
        if t.name == "token_embd.weight" {
            t.shape = vec![64, 16];
            t.fill = Fill::Exact(vec![0.0; 64 * 16]);
        }
    }
    assert!(
        refusal(config_from_fixture("q3tts-tied-small", &tied_small))
            .contains("default head size 3072"),
        "expected vocab < 3072 refusal for tied qwen3tts"
    );

    let mut tied_ok = tied_small;
    for t in &mut tied_ok.tensors {
        if t.name == "token_embd.weight" {
            t.shape = vec![64, 3072];
            t.fill = Fill::Exact(vec![0.0; 64 * 3072]);
        }
    }
    let cfg_tied = config_from_fixture("q3tts-tied-ok", &tied_ok).expect("tied qwen3tts >= 3072");
    assert_eq!((cfg_tied.vocab, cfg_tied.output_vocab), (3072, 0));
    assert_eq!(cfg_tied.lm_head_vocab(), 3072);

    // Dense-only check refuses expert_count > 0 without naming qwen3vlmoe.
    let mut with_exps = small_head;
    with_exps
        .meta
        .push(("qwen3tts.expert_count".into(), Meta::U32(4)));
    let err = refusal(config_from_fixture("q3tts-exps", &with_exps));
    assert!(
        err.contains("dense-only") && !err.contains("qwen3vlmoe"),
        "{err}"
    );
}
