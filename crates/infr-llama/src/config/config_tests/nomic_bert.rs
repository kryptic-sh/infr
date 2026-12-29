//! `config`'s tests of `nomic_bert.rs`: `nomic-bert` and `nomic-bert-moe` metadata parsing,
//! odd-layer `moe_every_n_layers` interleaving, pooling defaults, QKV bias forms, and tensor
//! inventory refusals.

use super::*;
use crate::PoolingType;

#[derive(Clone, Copy)]
struct NomicSpec {
    moe: bool,
    n_layer: usize,
    moe_every_n_layers: usize,
    n_head: usize,
    n_kv: usize,
    fused_qkv: bool,
    with_qkv_bias: bool,
    with_split_qkv_bias: bool,
    with_out_bias: bool,
    with_ffn_bias: bool,
    with_type_embd: bool,
    pooling_type: Option<u32>,
}

impl Default for NomicSpec {
    fn default() -> Self {
        Self {
            moe: false,
            n_layer: 2,
            moe_every_n_layers: 0,
            n_head: 4,
            n_kv: 2,
            fused_qkv: false,
            with_qkv_bias: false,
            with_split_qkv_bias: false,
            with_out_bias: false,
            with_ffn_bias: false,
            with_type_embd: true,
            pooling_type: None,
        }
    }
}

fn nomic_fixture(spec: NomicSpec) -> SyntheticModel {
    let arch = if spec.moe {
        crate::arch::NOMIC_BERT_MOE
    } else {
        crate::arch::NOMIC_BERT
    };
    let ne = 32usize;
    let hd = ne / spec.n_head;
    let n_ff = 48usize;
    let pairs = [
        ("block_count", spec.n_layer as u32),
        ("embedding_length", ne as u32),
        ("attention.head_count", spec.n_head as u32),
        ("attention.head_count_kv", spec.n_kv as u32),
        ("attention.key_length", hd as u32),
        ("attention.value_length", hd as u32),
        ("rope.dimension_count", hd as u32),
        ("feed_forward_length", n_ff as u32),
    ];
    let mut model = arch_fixture(arch, &pairs);
    model.meta.extend([
        (
            format!("{arch}.attention.layer_norm_epsilon"),
            Meta::F32(1e-12),
        ),
        (format!("{arch}.attention.causal"), Meta::Bool(false)),
        (format!("{arch}.rope.freq_base"), Meta::F32(10000.0)),
        ("tokenizer.ggml.token_type_count".into(), Meta::U32(2)),
    ]);
    if let Some(p) = spec.pooling_type {
        model
            .meta
            .push((format!("{arch}.pooling_type"), Meta::U32(p)));
    }
    if spec.moe {
        model.meta.extend([
            (format!("{arch}.expert_count"), Meta::U32(4)),
            (format!("{arch}.expert_used_count"), Meta::U32(2)),
            (
                format!("{arch}.moe_every_n_layers"),
                Meta::U32(spec.moe_every_n_layers as u32),
            ),
        ]);
    }

    let qrow = spec.n_head * hd;
    let kvrow = spec.n_kv * hd;
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![ne, 16], Fill::Rand(0.1)),
        TensorSpec::new("token_embd_norm.weight", vec![ne], Fill::Gain),
        TensorSpec::new("token_embd_norm.bias", vec![ne], Fill::Rand(0.05)),
    ];
    if spec.with_type_embd {
        tensors.push(TensorSpec::new(
            "token_types.weight",
            vec![ne, 2],
            Fill::Rand(0.05),
        ));
    }
    for l in 0..spec.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        tensors.push(TensorSpec::new(
            p("attn_output.weight"),
            vec![qrow, ne],
            Fill::Rand(0.1),
        ));
        if spec.with_out_bias {
            tensors.push(TensorSpec::new(
                p("attn_output.bias"),
                vec![ne],
                Fill::Rand(0.05),
            ));
        }
        tensors.push(TensorSpec::new(
            p("attn_output_norm.weight"),
            vec![ne],
            Fill::Gain,
        ));
        tensors.push(TensorSpec::new(
            p("attn_output_norm.bias"),
            vec![ne],
            Fill::Rand(0.05),
        ));
        tensors.push(TensorSpec::new(
            p("layer_output_norm.weight"),
            vec![ne],
            Fill::Gain,
        ));
        tensors.push(TensorSpec::new(
            p("layer_output_norm.bias"),
            vec![ne],
            Fill::Rand(0.05),
        ));
        if spec.fused_qkv {
            tensors.push(TensorSpec::new(
                p("attn_qkv.weight"),
                vec![ne, qrow + 2 * kvrow],
                Fill::Rand(0.1),
            ));
        } else {
            tensors.push(TensorSpec::new(
                p("attn_q.weight"),
                vec![ne, qrow],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("attn_k.weight"),
                vec![ne, kvrow],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("attn_v.weight"),
                vec![ne, kvrow],
                Fill::Rand(0.1),
            ));
        }
        if spec.with_qkv_bias {
            tensors.push(TensorSpec::new(
                p("attn_qkv.bias"),
                vec![qrow + 2 * kvrow],
                Fill::Rand(0.05),
            ));
        }
        if spec.with_split_qkv_bias {
            tensors.push(TensorSpec::new(
                p("attn_q.bias"),
                vec![qrow],
                Fill::Rand(0.05),
            ));
            tensors.push(TensorSpec::new(
                p("attn_k.bias"),
                vec![kvrow],
                Fill::Rand(0.05),
            ));
            tensors.push(TensorSpec::new(
                p("attn_v.bias"),
                vec![kvrow],
                Fill::Rand(0.05),
            ));
        }

        let is_moe = spec.moe && spec.moe_every_n_layers > 0 && l % spec.moe_every_n_layers == 1;
        if is_moe {
            tensors.push(TensorSpec::new(
                p("ffn_gate_inp.weight"),
                vec![ne, 4],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("ffn_up_exps.weight"),
                vec![ne, n_ff, 4],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("ffn_down_exps.weight"),
                vec![n_ff, ne, 4],
                Fill::Rand(0.1),
            ));
        } else {
            if !spec.moe {
                tensors.push(TensorSpec::new(
                    p("ffn_gate.weight"),
                    vec![ne, n_ff],
                    Fill::Rand(0.1),
                ));
            }
            tensors.push(TensorSpec::new(
                p("ffn_up.weight"),
                vec![ne, n_ff],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("ffn_down.weight"),
                vec![n_ff, ne],
                Fill::Rand(0.1),
            ));
            if spec.with_ffn_bias {
                tensors.push(TensorSpec::new(
                    p("ffn_up.bias"),
                    vec![n_ff],
                    Fill::Rand(0.05),
                ));
                tensors.push(TensorSpec::new(
                    p("ffn_down.bias"),
                    vec![ne],
                    Fill::Rand(0.05),
                ));
            }
        }
    }
    model.tensors = tensors;
    model
}

#[test]
fn nomic_bert_parses_defaults_pooling_and_bias_variants() {
    let cfg = config_from_fixture("nomic-default", &nomic_fixture(NomicSpec::default()))
        .expect("default nomic-bert parses");
    assert!(cfg.nomic_bert && !cfg.nomic_bert_moe && cfg.non_causal);
    assert!(!cfg.qk_norm && !cfg.permute_qk_neox && !cfg.qkv_bias);
    assert_eq!(cfg.n_token_types, 2);
    assert!((cfg.norm_eps - 1e-12).abs() < 1e-15);
    assert_eq!(cfg.effective_pooling_type(), PoolingType::Mean);
    assert_eq!(cfg.ffn_act, Some(Activation::Silu));

    let cfg_cls = config_from_fixture(
        "nomic-cls-fused",
        &nomic_fixture(NomicSpec {
            fused_qkv: true,
            with_qkv_bias: true,
            with_out_bias: true,
            with_type_embd: false,
            pooling_type: Some(2),
            ..Default::default()
        }),
    )
    .expect("fused QKV + CLS nomic-bert parses");
    assert!(cfg_cls.qkv_bias);
    assert_eq!(cfg_cls.effective_pooling_type(), PoolingType::Cls);
}

#[test]
fn nomic_bert_moe_parses_odd_layer_schedule_and_full_nff_experts() {
    let cfg = config_from_fixture(
        "nomic-moe",
        &nomic_fixture(NomicSpec {
            moe: true,
            n_layer: 4,
            moe_every_n_layers: 2,
            with_split_qkv_bias: true,
            with_out_bias: true,
            with_ffn_bias: true,
            pooling_type: Some(1),
            ..Default::default()
        }),
    )
    .expect("nomic-bert-moe parses");
    assert!(cfg.nomic_bert && cfg.nomic_bert_moe && cfg.non_causal);
    assert_eq!(cfg.ffn_act, Some(Activation::Gelu));
    assert!(!cfg.is_moe_layer(0));
    assert!(cfg.is_moe_layer(1));
    assert!(!cfg.is_moe_layer(2));
    assert!(cfg.is_moe_layer(3));
    let mc = cfg.moe.expect("MoE config present");
    assert_eq!(mc.n_expert, 4);
    assert_eq!(mc.n_used, 2);
    assert_eq!(mc.n_ff_exp, 48, "experts use full n_ff, not n_ff / n_used");
    assert_eq!(mc.gating, infr_core::graph::MoeGating::Softmax);
    assert!(!mc.norm_w && !mc.weight_before);
    assert_eq!(mc.scale, 1.0);
}

#[test]
fn nomic_bert_refuses_bad_metadata_and_unexpected_or_missing_tensors() {
    // Missing token_type_count.
    let mut m_no_tt = nomic_fixture(NomicSpec::default());
    m_no_tt
        .meta
        .retain(|(k, _)| k != "tokenizer.ggml.token_type_count");
    let err = refusal(config_from_fixture("nomic-no-tt", &m_no_tt));
    assert!(err.contains("token type count"), "{err}");

    // Zero token_type_count.
    let mut m_zero_tt = nomic_fixture(NomicSpec::default());
    for (k, v) in &mut m_zero_tt.meta {
        if k == "tokenizer.ggml.token_type_count" {
            *v = Meta::U32(0);
        }
    }
    let err = refusal(config_from_fixture("nomic-zero-tt", &m_zero_tt));
    assert!(err.contains("token type count"), "{err}");

    // Causal attention enabled explicitly.
    let mut m_causal = nomic_fixture(NomicSpec::default());
    for (k, v) in &mut m_causal.meta {
        if k == "nomic-bert.attention.causal" {
            *v = Meta::Bool(true);
        }
    }
    let err = refusal(config_from_fixture("nomic-causal", &m_causal));
    assert!(err.contains("attention.causal"), "{err}");

    // Missing layer_norm_epsilon.
    let mut m_no_eps = nomic_fixture(NomicSpec::default());
    m_no_eps
        .meta
        .retain(|(k, _)| k != "nomic-bert.attention.layer_norm_epsilon");
    let err = refusal(config_from_fixture("nomic-no-eps", &m_no_eps));
    assert!(err.contains("layer_norm_epsilon"), "{err}");

    // Missing token_embd_norm.bias.
    let mut m_no_tnb = nomic_fixture(NomicSpec::default());
    m_no_tnb
        .tensors
        .retain(|t| t.name != "token_embd_norm.bias");
    let err = refusal(config_from_fixture("nomic-no-tnb", &m_no_tnb));
    assert!(err.contains("token_embd_norm.bias"), "{err}");

    // Mixed fused and split QKV biases across layers.
    let mut m_mix_bias = nomic_fixture(NomicSpec {
        with_qkv_bias: true,
        ..Default::default()
    });
    m_mix_bias
        .tensors
        .retain(|t| t.name != "blk.1.attn_qkv.bias");
    m_mix_bias.tensors.extend([
        TensorSpec::new("blk.1.attn_q.bias", vec![32], Fill::Rand(0.05)),
        TensorSpec::new("blk.1.attn_k.bias", vec![16], Fill::Rand(0.05)),
        TensorSpec::new("blk.1.attn_v.bias", vec![16], Fill::Rand(0.05)),
    ]);
    let err = refusal(config_from_fixture("nomic-mix-bias", &m_mix_bias));
    assert!(err.contains("blk.0.attn_qkv.bias"), "{err}");

    // Unexpected output.weight.
    let mut m_out = nomic_fixture(NomicSpec::default());
    m_out.tensors.push(TensorSpec::new(
        "output.weight",
        vec![32, 16],
        Fill::Rand(0.1),
    ));
    let err = refusal(config_from_fixture("nomic-unexpected-out", &m_out));
    assert!(err.contains("output.weight"), "{err}");
}
