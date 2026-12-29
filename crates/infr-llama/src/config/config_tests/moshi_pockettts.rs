//! `config`'s tests of `moshi_pockettts.rs`: `moshi` and `pockettts` metadata invariants,
//! sliding-window/output-vocab configuration, LayerNorm epsilon checks, and tensor inventory
//! checks.

use super::*;

fn moshi_tensors(
    n_layer: usize,
    fused_qkv: bool,
    qkv_bias: bool,
    n_vocab_out: usize,
) -> Vec<(String, Vec<usize>)> {
    let mut specs = vec![
        ("output_norm.weight".into(), vec![16]),
        ("output.weight".into(), vec![16, n_vocab_out]),
    ];
    for l in 0..n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        specs.push((p("attn_norm.weight"), vec![16]));
        if fused_qkv {
            specs.push((p("attn_qkv.weight"), vec![16, 32]));
        } else {
            specs.push((p("attn_q.weight"), vec![16, 16]));
            specs.push((p("attn_k.weight"), vec![16, 8]));
            specs.push((p("attn_v.weight"), vec![16, 8]));
        }
        if qkv_bias {
            specs.push((p("attn_q.bias"), vec![16]));
            specs.push((p("attn_k.bias"), vec![8]));
            specs.push((p("attn_v.bias"), vec![8]));
        }
        specs.extend([
            (p("attn_output.weight"), vec![16, 16]),
            (p("ffn_norm.weight"), vec![16]),
            (p("ffn_gate.weight"), vec![16, 32]),
            (p("ffn_up.weight"), vec![16, 32]),
            (p("ffn_down.weight"), vec![32, 16]),
        ]);
    }
    specs
}

fn moshi_fixture(
    rms_eps: Option<f32>,
    swa: Option<u32>,
    rope_theta: f32,
    vocab: usize,
    tensors: &[(String, Vec<usize>)],
) -> SyntheticModel {
    let mut keys = vec![
        ("block_count", 2),
        ("embedding_length", 16),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("feed_forward_length", 32),
    ];
    if let Some(w) = swa {
        keys.push(("attention.sliding_window", w));
    }
    let mut m = arch_fixture("moshi", &keys);
    m.meta
        .push(("moshi.rope.freq_base".into(), Meta::F32(rope_theta)));
    if let Some(eps) = rms_eps {
        m.meta.push((
            "moshi.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(eps),
        ));
    }
    m.tensors = vec![TensorSpec::new(
        "token_embd.weight",
        vec![16, vocab],
        Fill::Exact(vec![0.0; 16 * vocab]),
    )];
    m.tensors.extend(tensors.iter().map(|(n, shape)| {
        let numel: usize = shape.iter().product();
        TensorSpec::new(n.clone(), shape.clone(), Fill::Exact(vec![0.0; numel]))
    }));
    m
}

fn pockettts_tensors(n_layer: usize, fused_qkv: bool, qkv_bias: bool) -> Vec<(String, Vec<usize>)> {
    let mut specs = vec![
        ("output_norm.weight".into(), vec![16]),
        ("output_norm.bias".into(), vec![16]),
    ];
    for l in 0..n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        specs.push((p("attn_norm.weight"), vec![16]));
        specs.push((p("attn_norm.bias"), vec![16]));
        if fused_qkv {
            specs.push((p("attn_qkv.weight"), vec![16, 32]));
        } else {
            specs.push((p("attn_q.weight"), vec![16, 16]));
            specs.push((p("attn_k.weight"), vec![16, 8]));
            specs.push((p("attn_v.weight"), vec![16, 8]));
        }
        if qkv_bias {
            specs.push((p("attn_qkv.bias"), vec![32]));
        }
        specs.extend([
            (p("attn_output.weight"), vec![16, 16]),
            (p("ffn_norm.weight"), vec![16]),
            (p("ffn_norm.bias"), vec![16]),
            (p("ffn_up.weight"), vec![16, 32]),
            (p("ffn_down.weight"), vec![32, 16]),
        ]);
    }
    specs
}

fn pockettts_fixture(norm_eps: Option<f32>, tensors: &[(String, Vec<usize>)]) -> SyntheticModel {
    let mut m = arch_fixture(
        "pockettts",
        &[
            ("block_count", 2),
            ("embedding_length", 16),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 1),
            ("feed_forward_length", 32),
        ],
    );
    if let Some(eps) = norm_eps {
        m.meta.push((
            "pockettts.attention.layer_norm_epsilon".into(),
            Meta::F32(eps),
        ));
    }
    m.tensors = vec![TensorSpec::new(
        "token_embd.weight",
        vec![16, 12],
        Fill::Exact(vec![0.0; 16 * 12]),
    )];
    m.tensors.extend(tensors.iter().map(|(n, shape)| {
        let numel: usize = shape.iter().product();
        TensorSpec::new(n.clone(), shape.clone(), Fill::Exact(vec![0.0; numel]))
    }));
    m
}

#[test]
fn moshi_parses_swa_and_truncated_output_vocab_and_refuses_bad_files() {
    let tensors = moshi_tensors(2, false, true, 9);
    let cfg = config_from_fixture(
        "moshi-ok",
        &moshi_fixture(Some(1e-5), Some(8), 50_000.0, 12, &tensors),
    )
    .expect("moshi fixture must parse");
    assert!(cfg.moshi && !cfg.qk_norm && !cfg.permute_qk_neox && !cfg.layer_norm);
    assert!(cfg.qkv_bias);
    assert_eq!(cfg.vocab, 12);
    assert_eq!(cfg.output_vocab, 9);
    assert_eq!(cfg.effective_output_vocab(), 9);
    assert_eq!(cfg.swa_window, 8);
    assert_eq!(cfg.swa_pattern, 0);
    assert!(cfg.is_swa_layer(0) && cfg.is_swa_layer(1));
    assert_eq!(cfg.layer_rope_theta(0), 50_000.0);
    assert_eq!(cfg.layer_rope_theta(1), 50_000.0);
    assert_eq!(cfg.ffn_act, Some(Activation::Silu));

    let err = refusal(config_from_fixture(
        "moshi-no-eps",
        &moshi_fixture(None, Some(8), 10_000.0, 12, &tensors),
    ));
    assert!(
        err.contains("moshi.attention.layer_norm_rms_epsilon"),
        "{err}"
    );

    let err = refusal(config_from_fixture(
        "moshi-no-swa",
        &moshi_fixture(Some(1e-5), None, 10_000.0, 12, &tensors),
    ));
    assert!(err.contains("moshi.attention.sliding_window"), "{err}");

    let bad_head = moshi_tensors(2, true, false, 15);
    let err = refusal(config_from_fixture(
        "moshi-bad-head",
        &moshi_fixture(Some(1e-5), Some(8), 10_000.0, 12, &bad_head),
    ));
    assert!(err.contains("invalid head size"), "{err}");

    let mut missing_out = moshi_tensors(2, true, false, 12);
    missing_out.retain(|(n, _)| n != "output.weight");
    let err = refusal(config_from_fixture(
        "moshi-no-out",
        &moshi_fixture(Some(1e-5), Some(8), 10_000.0, 12, &missing_out),
    ));
    assert!(err.contains("output.weight"), "{err}");

    let mut extra = moshi_tensors(2, true, false, 12);
    extra.push(("blk.0.attn_output.bias".into(), vec![16]));
    let err = refusal(config_from_fixture(
        "moshi-extra",
        &moshi_fixture(Some(1e-5), Some(8), 10_000.0, 12, &extra),
    ));
    assert!(err.contains("blk.0.attn_output.bias"), "{err}");
}

#[test]
fn pockettts_parses_layer_norm_ungated_gelu_and_refuses_bad_files() {
    let tensors = pockettts_tensors(2, true, true);
    let cfg = config_from_fixture("pockettts-ok", &pockettts_fixture(Some(1e-5), &tensors))
        .expect("pockettts fixture must parse");
    assert!(cfg.pockettts && cfg.layer_norm && !cfg.qk_norm && !cfg.permute_qk_neox);
    assert!(cfg.qkv_bias);
    assert_eq!(cfg.norm_eps, 1e-5);
    assert_eq!(cfg.vocab, 12);
    assert_eq!(cfg.effective_output_vocab(), 12);
    assert_eq!(cfg.ffn_act, Some(Activation::Gelu));

    let err = refusal(config_from_fixture(
        "pockettts-no-eps",
        &pockettts_fixture(None, &tensors),
    ));
    assert!(
        err.contains("pockettts.attention.layer_norm_epsilon"),
        "{err}"
    );

    let err = refusal(config_from_fixture(
        "pockettts-neg-eps",
        &pockettts_fixture(Some(-1e-5), &tensors),
    ));
    assert!(err.contains("finite and non-negative"), "{err}");

    let mut no_out_norm_b = pockettts_tensors(2, false, false);
    no_out_norm_b.retain(|(n, _)| n != "output_norm.bias");
    let err = refusal(config_from_fixture(
        "pockettts-no-out-b",
        &pockettts_fixture(Some(1e-5), &no_out_norm_b),
    ));
    assert!(err.contains("output_norm.bias"), "{err}");

    let mut no_attn_b = pockettts_tensors(2, false, false);
    no_attn_b.retain(|(n, _)| n != "blk.1.attn_norm.bias");
    let err = refusal(config_from_fixture(
        "pockettts-no-attn-b",
        &pockettts_fixture(Some(1e-5), &no_attn_b),
    ));
    assert!(err.contains("blk.1.attn_norm.bias"), "{err}");

    let mut with_gate = pockettts_tensors(2, false, false);
    with_gate.push(("blk.0.ffn_gate.weight".into(), vec![16, 32]));
    let err = refusal(config_from_fixture(
        "pockettts-with-gate",
        &pockettts_fixture(Some(1e-5), &with_gate),
    ));
    assert!(err.contains("blk.0.ffn_gate.weight"), "{err}");

    let mut with_output = pockettts_tensors(2, false, false);
    with_output.push(("output.weight".into(), vec![16, 12]));
    let err = refusal(config_from_fixture(
        "pockettts-with-output",
        &pockettts_fixture(Some(1e-5), &with_output),
    ));
    assert!(err.contains("output.weight"), "{err}");
}
