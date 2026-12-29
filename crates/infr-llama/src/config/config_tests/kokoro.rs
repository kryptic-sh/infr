//! `config`'s tests of `kokoro.rs`: `kokoro` metadata parsing, `n_embd_tok` bottleneck width,
//! weight-tied `blk.0.*` tensor inventory checks, QKV bias forms, and refusals.

use super::*;
use crate::PoolingType;

#[derive(Clone, Copy)]
struct KokoroSpec {
    n_layer: usize,
    n_ctx_train: usize,
    n_embd: usize,
    n_embd_tok: usize,
    n_head: usize,
    n_kv: usize,
    fused_qkv: bool,
    with_qkv_bias: bool,
    with_split_qkv_bias: bool,
    pooling_type: Option<u32>,
}

impl Default for KokoroSpec {
    fn default() -> Self {
        Self {
            n_layer: 2,
            n_ctx_train: 64,
            n_embd: 32,
            n_embd_tok: 16,
            n_head: 4,
            n_kv: 4,
            fused_qkv: false,
            with_qkv_bias: false,
            with_split_qkv_bias: false,
            pooling_type: None,
        }
    }
}

fn kokoro_fixture(spec: KokoroSpec) -> SyntheticModel {
    let arch = crate::arch::KOKORO;
    let ne = spec.n_embd;
    let nt = spec.n_embd_tok;
    let hd = ne / spec.n_head;
    let n_ff = 48usize;
    let pairs = [
        ("block_count", spec.n_layer as u32),
        ("context_length", spec.n_ctx_train as u32),
        ("embedding_length", ne as u32),
        ("attention.head_count", spec.n_head as u32),
        ("attention.head_count_kv", spec.n_kv as u32),
        ("attention.key_length", hd as u32),
        ("attention.value_length", hd as u32),
        ("feed_forward_length", n_ff as u32),
    ];
    let mut model = arch_fixture(arch, &pairs);
    model.meta.extend([
        (
            format!("{arch}.attention.layer_norm_epsilon"),
            Meta::F32(1e-12),
        ),
        (format!("{arch}.attention.causal"), Meta::Bool(false)),
    ]);
    if let Some(p) = spec.pooling_type {
        model
            .meta
            .push((format!("{arch}.pooling_type"), Meta::U32(p)));
    }

    let qrow = spec.n_head * hd;
    let kvrow = spec.n_kv * hd;
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![ne, 16], Fill::Rand(0.1)),
        TensorSpec::new(
            "position_embd.weight",
            vec![nt, spec.n_ctx_train],
            Fill::Rand(0.05),
        ),
        TensorSpec::new("token_embd_norm.weight", vec![nt], Fill::Gain),
        TensorSpec::new("token_embd_norm.bias", vec![nt], Fill::Rand(0.05)),
        TensorSpec::new("token_embd_proj.weight", vec![nt, ne], Fill::Rand(0.1)),
        TensorSpec::new("token_embd_proj.bias", vec![ne], Fill::Rand(0.05)),
        TensorSpec::new("blk.0.attn_output.weight", vec![qrow, ne], Fill::Rand(0.1)),
        TensorSpec::new("blk.0.attn_output.bias", vec![ne], Fill::Rand(0.05)),
        TensorSpec::new("blk.0.attn_output_norm.weight", vec![ne], Fill::Gain),
        TensorSpec::new("blk.0.attn_output_norm.bias", vec![ne], Fill::Rand(0.05)),
        TensorSpec::new("blk.0.ffn_up.weight", vec![ne, n_ff], Fill::Rand(0.1)),
        TensorSpec::new("blk.0.ffn_up.bias", vec![n_ff], Fill::Rand(0.05)),
        TensorSpec::new("blk.0.ffn_down.weight", vec![n_ff, ne], Fill::Rand(0.1)),
        TensorSpec::new("blk.0.ffn_down.bias", vec![ne], Fill::Rand(0.05)),
        TensorSpec::new("blk.0.layer_output_norm.weight", vec![ne], Fill::Gain),
        TensorSpec::new("blk.0.layer_output_norm.bias", vec![ne], Fill::Rand(0.05)),
    ];
    if spec.fused_qkv {
        tensors.push(TensorSpec::new(
            "blk.0.attn_qkv.weight",
            vec![ne, qrow + 2 * kvrow],
            Fill::Rand(0.1),
        ));
        if spec.with_qkv_bias {
            tensors.push(TensorSpec::new(
                "blk.0.attn_qkv.bias",
                vec![qrow + 2 * kvrow],
                Fill::Rand(0.05),
            ));
        }
    } else {
        tensors.push(TensorSpec::new(
            "blk.0.attn_q.weight",
            vec![ne, qrow],
            Fill::Rand(0.1),
        ));
        tensors.push(TensorSpec::new(
            "blk.0.attn_k.weight",
            vec![ne, kvrow],
            Fill::Rand(0.1),
        ));
        tensors.push(TensorSpec::new(
            "blk.0.attn_v.weight",
            vec![ne, kvrow],
            Fill::Rand(0.1),
        ));
    }
    if spec.with_split_qkv_bias {
        tensors.push(TensorSpec::new(
            "blk.0.attn_q.bias",
            vec![qrow],
            Fill::Rand(0.05),
        ));
        tensors.push(TensorSpec::new(
            "blk.0.attn_k.bias",
            vec![kvrow],
            Fill::Rand(0.05),
        ));
        tensors.push(TensorSpec::new(
            "blk.0.attn_v.bias",
            vec![kvrow],
            Fill::Rand(0.05),
        ));
    }
    model.tensors = tensors;
    model
}

#[test]
fn kokoro_parses_bottleneck_and_full_width_and_bias_variants() {
    let bottleneck =
        config_from_fixture("kokoro-bottleneck", &kokoro_fixture(KokoroSpec::default()))
            .expect("bottleneck kokoro parses");
    assert!(bottleneck.kokoro && bottleneck.is_bert_encoder() && bottleneck.non_causal);
    assert!(bottleneck.is_embedding_only() && bottleneck.layer_norm && !bottleneck.qk_norm);
    assert!(bottleneck.is_nope_layer(0) && bottleneck.is_nope_layer(1));
    assert_eq!(bottleneck.n_embd, 32);
    assert_eq!(bottleneck.n_embd_tok, 16);
    assert_eq!(bottleneck.n_layer, 2);
    assert!(!bottleneck.qkv_bias);
    assert_eq!(bottleneck.effective_pooling_type(), PoolingType::Mean);

    let full_fused = config_from_fixture(
        "kokoro-full-fused",
        &kokoro_fixture(KokoroSpec {
            n_layer: 4,
            n_embd_tok: 32,
            fused_qkv: true,
            with_qkv_bias: true,
            pooling_type: Some(2),
            ..Default::default()
        }),
    )
    .expect("full-width fused kokoro parses");
    assert_eq!(full_fused.n_embd_tok, 32);
    assert_eq!(full_fused.n_layer, 4);
    assert!(full_fused.qkv_bias);
    assert_eq!(full_fused.effective_pooling_type(), PoolingType::Cls);

    let split_bias = config_from_fixture(
        "kokoro-split-bias",
        &kokoro_fixture(KokoroSpec {
            with_split_qkv_bias: true,
            pooling_type: Some(0),
            ..Default::default()
        }),
    )
    .expect("split-bias kokoro parses");
    assert!(split_bias.qkv_bias);
    assert_eq!(split_bias.effective_pooling_type(), PoolingType::None);
}

#[test]
fn kokoro_refuses_bad_metadata_and_unexpected_or_missing_tensors() {
    let mut m_causal = kokoro_fixture(KokoroSpec::default());
    m_causal
        .meta
        .retain(|(k, _)| k != "kokoro.attention.causal");
    m_causal
        .meta
        .push(("kokoro.attention.causal".into(), Meta::Bool(true)));
    let err = refusal(config_from_fixture("kokoro-causal", &m_causal));
    assert!(err.contains("kokoro.attention.causal"), "{err}");

    let mut m_no_eps = kokoro_fixture(KokoroSpec::default());
    m_no_eps
        .meta
        .retain(|(k, _)| k != "kokoro.attention.layer_norm_epsilon");
    let err = refusal(config_from_fixture("kokoro-no-eps", &m_no_eps));
    assert!(err.contains("kokoro.attention.layer_norm_epsilon"), "{err}");

    for (tag, bad) in [("kokoro-zero-eps", 0.0), ("kokoro-neg-eps", -1e-5)] {
        let mut m_bad_eps = kokoro_fixture(KokoroSpec::default());
        m_bad_eps
            .meta
            .retain(|(k, _)| k != "kokoro.attention.layer_norm_epsilon");
        m_bad_eps
            .meta
            .push(("kokoro.attention.layer_norm_epsilon".into(), Meta::F32(bad)));
        let err = refusal(config_from_fixture(tag, &m_bad_eps));
        assert!(err.contains("finite positive"), "{tag}: {err}");
    }

    let mut m_val_diff = kokoro_fixture(KokoroSpec::default());
    m_val_diff
        .meta
        .retain(|(k, _)| k != "kokoro.attention.value_length");
    m_val_diff
        .meta
        .push(("kokoro.attention.value_length".into(), Meta::U32(4)));
    let err = refusal(config_from_fixture("kokoro-val-diff", &m_val_diff));
    assert!(err.contains("value_length"), "{err}");

    let mut m_wide_tok = kokoro_fixture(KokoroSpec::default());
    m_wide_tok
        .tensors
        .retain(|t| t.name != "position_embd.weight");
    m_wide_tok.tensors.push(TensorSpec::new(
        "position_embd.weight",
        vec![40, 64],
        Fill::Rand(0.05),
    ));
    let err = refusal(config_from_fixture("kokoro-wide-tok", &m_wide_tok));
    assert!(err.contains("position_embd.weight"), "{err}");

    let mut m_bad_ctx = kokoro_fixture(KokoroSpec::default());
    m_bad_ctx
        .tensors
        .retain(|t| t.name != "position_embd.weight");
    m_bad_ctx.tensors.push(TensorSpec::new(
        "position_embd.weight",
        vec![16, 32],
        Fill::Rand(0.05),
    ));
    let err = refusal(config_from_fixture("kokoro-bad-ctx", &m_bad_ctx));
    assert!(err.contains("context_length"), "{err}");

    let mut m_no_proj = kokoro_fixture(KokoroSpec::default());
    m_no_proj
        .tensors
        .retain(|t| t.name != "token_embd_proj.weight");
    let err = refusal(config_from_fixture("kokoro-no-proj", &m_no_proj));
    assert!(err.contains("token_embd_proj.weight"), "{err}");

    let mut m_no_out_b = kokoro_fixture(KokoroSpec::default());
    m_no_out_b
        .tensors
        .retain(|t| t.name != "blk.0.attn_output.bias");
    let err = refusal(config_from_fixture("kokoro-no-out-b", &m_no_out_b));
    assert!(err.contains("blk.0.attn_output.bias"), "{err}");

    let mut m_blk1 = kokoro_fixture(KokoroSpec::default());
    m_blk1.tensors.push(TensorSpec::new(
        "blk.1.attn_q.weight",
        vec![32, 32],
        Fill::Rand(0.1),
    ));
    let err = refusal(config_from_fixture("kokoro-blk1", &m_blk1));
    assert!(err.contains("blk.1.attn_q.weight"), "{err}");

    let mut m_extra_out = kokoro_fixture(KokoroSpec::default());
    m_extra_out.tensors.push(TensorSpec::new(
        "output.weight",
        vec![32, 16],
        Fill::Rand(0.1),
    ));
    let err = refusal(config_from_fixture("kokoro-extra-out", &m_extra_out));
    assert!(err.contains("output.weight"), "{err}");
}
