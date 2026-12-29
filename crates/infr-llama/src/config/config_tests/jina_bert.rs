//! `config`'s tests of `jina_bert.rs`: `jina-bert-v2` (ALiBi, NoPE, optional full-projection
//! `attn_q_norm` / `attn_k_norm`, `attn_norm_2`, 3 FFN shapes) and `jina-bert-v3` (NEOX RoPE,
//! ungated GELU, optional `token_types.weight` / biases).

use super::*;
use crate::PoolingType;

#[derive(Clone, Copy)]
enum JinaFfnShape {
    SplitGateUp,
    FusedGateUp,
    Ungated,
}

#[derive(Clone, Copy)]
struct JinaSpec {
    v2: bool,
    n_layer: usize,
    n_head: usize,
    n_kv: usize,
    fused_qkv: bool,
    with_qkv_bias: bool,
    with_split_qkv_bias: bool,
    with_qk_norm: bool,
    with_qk_norm_bias: bool,
    with_attn_norm_2: bool,
    with_type_embd: bool,
    with_v3_biases: bool,
    ffn_shape: JinaFfnShape,
    with_ffn_up_bias: bool,
    pooling_type: Option<u32>,
}

impl Default for JinaSpec {
    fn default() -> Self {
        Self {
            v2: true,
            n_layer: 2,
            n_head: 4,
            n_kv: 4,
            fused_qkv: false,
            with_qkv_bias: false,
            with_split_qkv_bias: true,
            with_qk_norm: false,
            with_qk_norm_bias: false,
            with_attn_norm_2: false,
            with_type_embd: true,
            with_v3_biases: false,
            ffn_shape: JinaFfnShape::SplitGateUp,
            with_ffn_up_bias: false,
            pooling_type: Some(1),
        }
    }
}

fn jina_fixture(spec: JinaSpec) -> SyntheticModel {
    let arch = if spec.v2 {
        crate::arch::JINA_BERT_V2
    } else {
        crate::arch::JINA_BERT_V3
    };
    let ne = 32usize;
    let hd = ne / spec.n_head;
    let n_ff = 48usize;
    let mut pairs = vec![
        ("block_count", spec.n_layer as u32),
        ("embedding_length", ne as u32),
        ("attention.head_count", spec.n_head as u32),
        ("attention.head_count_kv", spec.n_kv as u32),
        ("attention.key_length", hd as u32),
        ("attention.value_length", hd as u32),
        ("feed_forward_length", n_ff as u32),
    ];
    if !spec.v2 {
        pairs.push(("rope.dimension_count", hd as u32));
    }
    let mut model = arch_fixture(arch, &pairs);
    model.meta.extend([
        (
            format!("{arch}.attention.layer_norm_epsilon"),
            Meta::F32(1e-12),
        ),
        (format!("{arch}.attention.causal"), Meta::Bool(false)),
        ("tokenizer.ggml.token_type_count".into(), Meta::U32(2)),
    ]);
    if !spec.v2 {
        model
            .meta
            .push((format!("{arch}.rope.freq_base"), Meta::F32(10000.0)));
    }
    if let Some(p) = spec.pooling_type {
        model
            .meta
            .push((format!("{arch}.pooling_type"), Meta::U32(p)));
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
    if spec.v2 {
        tensors.extend([
            TensorSpec::new("cls.weight", vec![ne, 1], Fill::Rand(0.1)),
            TensorSpec::new("cls.bias", vec![1], Fill::Rand(0.05)),
        ]);
    }
    for l in 0..spec.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        if spec.fused_qkv {
            tensors.push(TensorSpec::new(
                p("attn_qkv.weight"),
                vec![ne, qrow + 2 * kvrow],
                Fill::Rand(0.1),
            ));
        } else {
            tensors.extend([
                TensorSpec::new(p("attn_q.weight"), vec![ne, qrow], Fill::Rand(0.1)),
                TensorSpec::new(p("attn_k.weight"), vec![ne, kvrow], Fill::Rand(0.1)),
                TensorSpec::new(p("attn_v.weight"), vec![ne, kvrow], Fill::Rand(0.1)),
            ]);
        }
        if spec.with_qkv_bias {
            tensors.push(TensorSpec::new(
                p("attn_qkv.bias"),
                vec![qrow + 2 * kvrow],
                Fill::Rand(0.05),
            ));
        }
        if spec.with_split_qkv_bias {
            tensors.extend([
                TensorSpec::new(p("attn_q.bias"), vec![qrow], Fill::Rand(0.05)),
                TensorSpec::new(p("attn_k.bias"), vec![kvrow], Fill::Rand(0.05)),
                TensorSpec::new(p("attn_v.bias"), vec![kvrow], Fill::Rand(0.05)),
            ]);
        }
        if spec.v2 && spec.with_qk_norm {
            tensors.push(TensorSpec::new(
                p("attn_q_norm.weight"),
                vec![ne],
                Fill::Gain,
            ));
            tensors.push(TensorSpec::new(
                p("attn_k_norm.weight"),
                vec![kvrow],
                Fill::Gain,
            ));
            if spec.with_qk_norm_bias {
                tensors.push(TensorSpec::new(
                    p("attn_q_norm.bias"),
                    vec![ne],
                    Fill::Rand(0.05),
                ));
                tensors.push(TensorSpec::new(
                    p("attn_k_norm.bias"),
                    vec![kvrow],
                    Fill::Rand(0.05),
                ));
            }
        }
        tensors.push(TensorSpec::new(
            p("attn_output.weight"),
            vec![qrow, ne],
            Fill::Rand(0.1),
        ));
        if spec.v2 || spec.with_v3_biases {
            tensors.push(TensorSpec::new(
                p("attn_output.bias"),
                vec![ne],
                Fill::Rand(0.05),
            ));
        }
        tensors.extend([
            TensorSpec::new(p("attn_output_norm.weight"), vec![ne], Fill::Gain),
            TensorSpec::new(p("attn_output_norm.bias"), vec![ne], Fill::Rand(0.05)),
            TensorSpec::new(p("layer_output_norm.weight"), vec![ne], Fill::Gain),
            TensorSpec::new(p("layer_output_norm.bias"), vec![ne], Fill::Rand(0.05)),
        ]);
        if spec.v2 && spec.with_attn_norm_2 {
            tensors.extend([
                TensorSpec::new(p("attn_norm_2.weight"), vec![ne], Fill::Gain),
                TensorSpec::new(p("attn_norm_2.bias"), vec![ne], Fill::Rand(0.05)),
            ]);
        }
        if spec.v2 {
            match spec.ffn_shape {
                JinaFfnShape::SplitGateUp => {
                    tensors.push(TensorSpec::new(
                        p("ffn_gate.weight"),
                        vec![ne, n_ff],
                        Fill::Rand(0.1),
                    ));
                    tensors.push(TensorSpec::new(
                        p("ffn_up.weight"),
                        vec![ne, n_ff],
                        Fill::Rand(0.1),
                    ));
                    if spec.with_ffn_up_bias {
                        tensors.push(TensorSpec::new(
                            p("ffn_up.bias"),
                            vec![n_ff],
                            Fill::Rand(0.05),
                        ));
                    }
                }
                JinaFfnShape::FusedGateUp => {
                    tensors.push(TensorSpec::new(
                        p("ffn_up.weight"),
                        vec![ne, 2 * n_ff],
                        Fill::Rand(0.1),
                    ));
                    if spec.with_ffn_up_bias {
                        tensors.push(TensorSpec::new(
                            p("ffn_up.bias"),
                            vec![2 * n_ff],
                            Fill::Rand(0.05),
                        ));
                    }
                }
                JinaFfnShape::Ungated => {
                    tensors.push(TensorSpec::new(
                        p("ffn_up.weight"),
                        vec![ne, n_ff],
                        Fill::Rand(0.1),
                    ));
                    if spec.with_ffn_up_bias {
                        tensors.push(TensorSpec::new(
                            p("ffn_up.bias"),
                            vec![n_ff],
                            Fill::Rand(0.05),
                        ));
                    }
                }
            }
            tensors.push(TensorSpec::new(
                p("ffn_down.weight"),
                vec![n_ff, ne],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("ffn_down.bias"),
                vec![ne],
                Fill::Rand(0.05),
            ));
        } else {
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
            if spec.with_v3_biases {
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
fn jina_bert_v2_parses_alibi_qk_norms_and_three_ffn_shapes() {
    for (tag, spec) in [
        (
            "jv2-split-ffn",
            JinaSpec {
                with_qk_norm: true,
                with_qk_norm_bias: true,
                with_attn_norm_2: true,
                with_ffn_up_bias: true,
                ..Default::default()
            },
        ),
        (
            "jv2-fused-ffn",
            JinaSpec {
                fused_qkv: true,
                with_qkv_bias: true,
                with_split_qkv_bias: false,
                with_qk_norm: true,
                ffn_shape: JinaFfnShape::FusedGateUp,
                with_ffn_up_bias: true,
                pooling_type: Some(2),
                ..Default::default()
            },
        ),
        (
            "jv2-ungated-ffn",
            JinaSpec {
                ffn_shape: JinaFfnShape::Ungated,
                with_ffn_up_bias: true,
                ..Default::default()
            },
        ),
    ] {
        let cfg = config_from_fixture(tag, &jina_fixture(spec)).expect("jina-bert-v2 parses");
        assert!(cfg.jina_bert_v2 && cfg.is_bert_encoder() && cfg.non_causal);
        assert!(cfg.qk_norm && cfg.full_proj_qk_norm && cfg.qkv_bias);
        assert!(cfg.is_nope_layer(0));
        assert_eq!(cfg.max_alibi_bias, 8.0);
        assert_eq!(cfg.ffn_act, Some(Activation::Gelu));
        assert_eq!(cfg.n_token_types, 2);
        let want_pool = match spec.pooling_type {
            Some(2) => PoolingType::Cls,
            _ => PoolingType::Mean,
        };
        assert_eq!(cfg.effective_pooling_type(), want_pool);
    }
}

#[test]
fn jina_bert_v3_parses_neox_rope_and_optional_tensors() {
    let c_min = config_from_fixture(
        "jv3-min",
        &jina_fixture(JinaSpec {
            v2: false,
            with_split_qkv_bias: false,
            with_type_embd: false,
            ..Default::default()
        }),
    )
    .expect("minimal jina-bert-v3 parses");
    assert!(c_min.jina_bert_v3 && c_min.is_bert_encoder() && c_min.non_causal);
    assert!(!c_min.is_nope_layer(0));
    assert!(!c_min.qkv_bias && !c_min.qk_norm && !c_min.permute_qk_neox);
    assert_eq!(c_min.max_alibi_bias, 0.0);
    assert_eq!(c_min.ffn_act, Some(Activation::Gelu));

    let c_full = config_from_fixture(
        "jv3-full",
        &jina_fixture(JinaSpec {
            v2: false,
            fused_qkv: true,
            with_qkv_bias: true,
            with_split_qkv_bias: false,
            with_v3_biases: true,
            ..Default::default()
        }),
    )
    .expect("full jina-bert-v3 parses");
    assert!(c_full.qkv_bias);
}

#[test]
fn jina_bert_refuses_bad_metadata_and_tensors() {
    // Missing token_types.weight on v2
    let mut v2_no_tt = jina_fixture(JinaSpec::default());
    v2_no_tt.tensors.retain(|t| t.name != "token_types.weight");
    let err = refusal(config_from_fixture("jv2-no-tt", &v2_no_tt));
    assert!(err.contains("token_types.weight"), "{err}");

    // Missing attn_output.bias on v2
    let mut v2_no_ob = jina_fixture(JinaSpec::default());
    v2_no_ob
        .tensors
        .retain(|t| t.name != "blk.0.attn_output.bias");
    let err = refusal(config_from_fixture("jv2-no-ob", &v2_no_ob));
    assert!(err.contains("blk.0.attn_output.bias"), "{err}");

    // attn_q_norm.bias without attn_q_norm.weight
    let mut v2_orphan_qnb = jina_fixture(JinaSpec::default());
    v2_orphan_qnb.tensors.push(TensorSpec::new(
        "blk.0.attn_q_norm.bias",
        vec![32],
        Fill::Rand(0.05),
    ));
    let err = refusal(config_from_fixture("jv2-orphan-qnb", &v2_orphan_qnb));
    assert!(err.contains("attn_q_norm.bias"), "{err}");

    // attn_k_norm.weight when n_kv != n_head
    let err = refusal(config_from_fixture(
        "jv2-gqa-knorm",
        &jina_fixture(JinaSpec {
            n_kv: 2,
            with_qk_norm: true,
            ..Default::default()
        }),
    ));
    assert!(err.contains("head_count_kv"), "{err}");

    // Unpaired attn_norm_2.weight without .bias
    let mut v2_unpaired_n2 = jina_fixture(JinaSpec {
        with_attn_norm_2: true,
        ..Default::default()
    });
    v2_unpaired_n2
        .tensors
        .retain(|t| t.name != "blk.0.attn_norm_2.bias");
    let err = refusal(config_from_fixture("jv2-unpaired-n2", &v2_unpaired_n2));
    assert!(err.contains("attn_norm_2"), "{err}");

    // ffn_up.bias length mismatch against 2 * n_ff fused ffn_up.weight
    let mut v2_bad_up_bias = jina_fixture(JinaSpec {
        ffn_shape: JinaFfnShape::FusedGateUp,
        ..Default::default()
    });
    v2_bad_up_bias.tensors.push(TensorSpec::new(
        "blk.0.ffn_up.bias",
        vec![48],
        Fill::Rand(0.05),
    ));
    let err = refusal(config_from_fixture("jv2-bad-up-bias", &v2_bad_up_bias));
    assert!(err.contains("blk.0.ffn_up.bias"), "{err}");

    // v3 zero token_type_count
    let mut v3_zero_tt = jina_fixture(JinaSpec {
        v2: false,
        with_split_qkv_bias: false,
        ..Default::default()
    });
    for (k, v) in &mut v3_zero_tt.meta {
        if k == "tokenizer.ggml.token_type_count" {
            *v = Meta::U32(0);
        }
    }
    let err = refusal(config_from_fixture("jv3-zero-tt", &v3_zero_tt));
    assert!(err.contains("token type count"), "{err}");

    // v3 unexpected ffn_gate.weight
    let mut v3_gate = jina_fixture(JinaSpec {
        v2: false,
        with_split_qkv_bias: false,
        ..Default::default()
    });
    v3_gate.tensors.push(TensorSpec::new(
        "blk.0.ffn_gate.weight",
        vec![32, 48],
        Fill::Rand(0.1),
    ));
    let err = refusal(config_from_fixture("jv3-extra-gate", &v3_gate));
    assert!(err.contains("blk.0.ffn_gate.weight"), "{err}");
}
