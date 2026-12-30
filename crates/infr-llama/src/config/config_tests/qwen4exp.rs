//! `config` and loader tests of `qwen4exp.rs`: metadata shapes (`Qwen4-35B-A3B` and
//! `Qwen3.8-Flash-Next`), merged vs split tensors (`attn_qkv_gate`, `ssm_beta_alpha`,
//! `hc_{attn,ffn}_down_inject`, `ffn_gate_up_exps`), inline MTP skipping, refusals, and runner
//! unimplemented guards.

use super::*;
use crate::quant::load_tensor_dequant;
use crate::seam::wshape::check_weight_shape;
use crate::weights::weight_footprint;
use infr_core::{DType, WeightSource};

const ARCH: &str = crate::arch::QWEN4EXP;

fn mk(k: &str) -> String {
    format!("{ARCH}.{k}")
}

/// Every required tensor of a `qwen4exp` model in split spelling (or fused `ffn_gate_up_exps`
/// when `fused_exps` is true), with dummy `[1]` shapes for large-config metadata-shape tests.
fn qwen4exp_required_names(
    n_layer: usize,
    full_attn_interval: usize,
    ple_layer: Option<usize>,
    fused_exps: bool,
) -> Vec<String> {
    let mut names = vec![
        "output_hc_norm.weight".into(),
        "output_hc_down.weight".into(),
        "output_hc_up.weight".into(),
        "output.weight".into(),
    ];
    if ple_layer.is_some() {
        names.push("per_layer_token_embd.weight".into());
    }
    for l in 0..n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        for n in [
            "hc_attn_norm.weight",
            "hc_attn_down.weight",
            "hc_attn_up.weight",
            "hc_attn_inject.weight",
            "hc_ffn_norm.weight",
            "hc_ffn_down.weight",
            "hc_ffn_up.weight",
            "hc_ffn_inject.weight",
        ] {
            names.push(p(n));
        }
        if (l + 1).is_multiple_of(full_attn_interval) {
            for n in [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "attn_q_norm.weight",
                "attn_k_norm.weight",
                "indexer.q_proj.weight",
                "indexer.k_proj.weight",
                "indexer.q_norm.weight",
                "indexer.k_norm.weight",
            ] {
                names.push(p(n));
            }
        } else {
            for n in [
                "attn_qkv.weight",
                "attn_gate.weight",
                "ssm_conv1d.weight",
                "ssm_dt.bias",
                "ssm_a",
                "ssm_beta.weight",
                "ssm_alpha.weight",
                "ssm_norm.weight",
                "ssm_out.weight",
            ] {
                names.push(p(n));
            }
        }
        if ple_layer == Some(l) {
            for n in [
                "ple_key.weight",
                "ple_value.weight",
                "ple_norm_key.weight",
                "ple_norm_query.weight",
                "ple_norm_conv.weight",
                "ple_conv1d.weight",
            ] {
                names.push(p(n));
            }
        }
        names.push(p("ffn_gate_inp.weight"));
        names.push(p("ffn_down_exps.weight"));
        if fused_exps {
            names.push(p("ffn_gate_up_exps.weight"));
        } else {
            names.push(p("ffn_gate_exps.weight"));
            names.push(p("ffn_up_exps.weight"));
        }
        for n in [
            "ffn_gate_inp_shexp.weight",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
        ] {
            names.push(p(n));
        }
    }
    names
}

/// Build a full-shape 4-layer synthetic `qwen4exp` model in split spelling (3 DeltaNet + 1 QSA
/// full-attention layer, PLE on layer 1, 4 HC streams, 4 routed experts + gated shared expert).
fn qwen4exp_full_shape_split(dtype: DType) -> SyntheticModel {
    const N_LAYER: usize = 4;
    const INTERVAL: usize = 4;
    const NE: usize = 32;
    const VOCAB: usize = 48;
    const N_HEAD: usize = 4;
    const N_KV: usize = 2;
    const HD: usize = 16;
    const ROPE_DIM: usize = 8;
    const HC_MULT: usize = 4;
    const HC_LOW_RANK: usize = 8;
    const N_EXP: usize = 4;
    const N_USED: usize = 2;
    const N_FF_EXP: usize = 16;
    const SHEXP_FF: usize = 16;
    const D_CONV: usize = 4;
    const D_STATE: usize = 8;
    const N_GROUP: usize = 2;
    const DT_RANK: usize = 4;
    const D_INNER: usize = 32; // D_STATE * DT_RANK = 8 * 4
    const CC: usize = D_INNER + 2 * N_GROUP * D_STATE; // 64
    const HEAD_V: usize = D_INNER / DT_RANK; // 8
    const IX_HEAD: usize = 2;
    const IX_DIM: usize = 16;
    const IX_TOP_K: usize = 8;
    const KPOOL: usize = 2;
    const PLE_LAYER: usize = 1;
    const PLE_NGRAM: usize = 3;
    const PLE_HEADS_PER_NGRAM: usize = 2;
    const PLE_HEADS: usize = (PLE_NGRAM - 1) * PLE_HEADS_PER_NGRAM; // 4
    const PLE_DIM: usize = 16;
    const PLE_CONV_K: usize = 4;
    const PLE_OFFSETS: [u64; PLE_HEADS] = [0, 5, 12, 20];
    const PLE_VOCABS: [u64; PLE_HEADS] = [5, 7, 8, 11];
    const PLE_ROWS: usize = 35; // > min_rows() = 31

    let meta = vec![
        ("general.architecture".into(), Meta::Str(ARCH.into())),
        (mk("block_count"), Meta::U32(N_LAYER as u32)),
        (mk("context_length"), Meta::U32(256)),
        (mk("embedding_length"), Meta::U32(NE as u32)),
        (mk("attention.head_count"), Meta::U32(N_HEAD as u32)),
        (mk("attention.head_count_kv"), Meta::U32(N_KV as u32)),
        (mk("attention.key_length"), Meta::U32(HD as u32)),
        (mk("attention.value_length"), Meta::U32(HD as u32)),
        (mk("attention.layer_norm_rms_epsilon"), Meta::F32(1e-6)),
        (mk("rope.dimension_count"), Meta::U32(ROPE_DIM as u32)),
        (mk("rope.freq_base"), Meta::F32(1e7)),
        (
            mk("rope.dimension_sections"),
            Meta::U32Arr(vec![2, 1, 1, 0]),
        ),
        (mk("full_attention_interval"), Meta::U32(INTERVAL as u32)),
        (mk("ssm.conv_kernel"), Meta::U32(D_CONV as u32)),
        (mk("ssm.state_size"), Meta::U32(D_STATE as u32)),
        (mk("ssm.inner_size"), Meta::U32(D_INNER as u32)),
        (mk("ssm.group_count"), Meta::U32(N_GROUP as u32)),
        (mk("ssm.time_step_rank"), Meta::U32(DT_RANK as u32)),
        (mk("expert_count"), Meta::U32(N_EXP as u32)),
        (mk("expert_used_count"), Meta::U32(N_USED as u32)),
        (mk("expert_feed_forward_length"), Meta::U32(N_FF_EXP as u32)),
        (
            mk("expert_shared_feed_forward_length"),
            Meta::U32(SHEXP_FF as u32),
        ),
        (mk("hyper_connection.count"), Meta::U32(HC_MULT as u32)),
        (
            mk("hyper_connection.low_rank"),
            Meta::U32(HC_LOW_RANK as u32),
        ),
        (
            mk("attention.indexer.head_count"),
            Meta::U32(IX_HEAD as u32),
        ),
        (mk("attention.indexer.key_length"), Meta::U32(IX_DIM as u32)),
        (mk("attention.indexer.top_k"), Meta::U32(IX_TOP_K as u32)),
        (
            mk("attention.compress_ratios"),
            Meta::I32Arr(vec![0, 0, 0, KPOOL as i32]),
        ),
        (mk("ple.layers"), Meta::U32Arr(vec![PLE_LAYER as u32])),
        (mk("ple.ngram_size"), Meta::U32(PLE_NGRAM as u32)),
        (
            mk("ple.heads_per_ngram"),
            Meta::U32(PLE_HEADS_PER_NGRAM as u32),
        ),
        (mk("ple.conv_kernel"), Meta::U32(PLE_CONV_K as u32)),
        (
            mk("embedding_length_per_layer_input"),
            Meta::U32(PLE_DIM as u32),
        ),
        (mk("ple.eos_token_id"), Meta::U32((VOCAB - 1) as u32)),
        (
            mk("ple.layer_multipliers"),
            Meta::U64Arr(vec![
                0x9E37_79B9_7F4A_7C15,
                0xBF58_476D_1CE4_E5B9,
                0x94D0_49BB_1331_11EB,
            ]),
        ),
        (mk("ple.head_offsets"), Meta::U64Arr(PLE_OFFSETS.to_vec())),
        (
            mk("ple.head_vocab_sizes"),
            Meta::U64Arr(PLE_VOCABS.to_vec()),
        ),
        (
            "tokenizer.ggml.eos_token_id".into(),
            Meta::U32((VOCAB - 1) as u32),
        ),
    ];

    let fill_proj = || {
        if dtype == DType::F32 {
            Fill::Rand(0.3)
        } else {
            Fill::Quant(dtype)
        }
    };
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.3)),
        TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.3)),
        TensorSpec::new("output_hc_norm.weight", vec![NE, HC_MULT], Fill::Gain),
        TensorSpec::new(
            "output_hc_down.weight",
            vec![HC_MULT * NE, HC_LOW_RANK],
            Fill::Rand(0.2),
        ),
        TensorSpec::new(
            "output_hc_up.weight",
            vec![HC_LOW_RANK, HC_MULT * NE],
            Fill::Rand(0.2),
        ),
        TensorSpec::new(
            "per_layer_token_embd.weight",
            vec![PLE_DIM, PLE_ROWS],
            Fill::Rand(0.2),
        ),
    ];

    for l in 0..N_LAYER {
        let p = |n: &str| format!("blk.{l}.{n}");
        for side in ["hc_attn", "hc_ffn"] {
            tensors.push(TensorSpec::new(
                p(&format!("{side}_norm.weight")),
                vec![NE, HC_MULT],
                Fill::Gain,
            ));
            tensors.push(TensorSpec::new(
                p(&format!("{side}_down.weight")),
                vec![HC_MULT * NE, HC_LOW_RANK],
                fill_proj(),
            ));
            tensors.push(TensorSpec::new(
                p(&format!("{side}_up.weight")),
                vec![HC_LOW_RANK, HC_MULT * NE],
                Fill::Rand(0.2),
            ));
            tensors.push(TensorSpec::new(
                p(&format!("{side}_inject.weight")),
                vec![HC_MULT * NE, HC_MULT],
                fill_proj(),
            ));
        }

        if (l + 1).is_multiple_of(INTERVAL) {
            for (name, shape, fill) in [
                ("attn_q.weight", vec![NE, 2 * N_HEAD * HD], Fill::Rand(0.3)),
                ("attn_k.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
                ("attn_v.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
                ("attn_output.weight", vec![N_HEAD * HD, NE], Fill::Rand(0.3)),
                ("attn_q_norm.weight", vec![HD], Fill::Gain),
                ("attn_k_norm.weight", vec![HD], Fill::Gain),
                (
                    "indexer.q_proj.weight",
                    vec![NE, IX_HEAD * IX_DIM],
                    Fill::Rand(0.2),
                ),
                ("indexer.k_proj.weight", vec![NE, IX_DIM], Fill::Rand(0.2)),
                ("indexer.q_norm.weight", vec![IX_DIM], Fill::Gain),
                ("indexer.k_norm.weight", vec![IX_DIM], Fill::Gain),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, fill));
            }
        } else {
            for (name, shape, fill) in [
                ("attn_qkv.weight", vec![NE, CC], fill_proj()),
                ("attn_gate.weight", vec![NE, D_INNER], fill_proj()),
                ("ssm_conv1d.weight", vec![D_CONV, CC], Fill::Rand(0.2)),
                ("ssm_dt.bias", vec![DT_RANK], Fill::Rand(0.1)),
                ("ssm_a", vec![DT_RANK], Fill::Exact(vec![-1.0; DT_RANK])),
                ("ssm_beta.weight", vec![NE, DT_RANK], fill_proj()),
                ("ssm_alpha.weight", vec![NE, DT_RANK], fill_proj()),
                ("ssm_norm.weight", vec![HEAD_V], Fill::Gain),
                ("ssm_out.weight", vec![D_INNER, NE], Fill::Rand(0.3)),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, fill));
            }
        }

        if l == PLE_LAYER {
            for (name, shape, fill) in [
                ("ple_key.weight", vec![NE, HC_MULT * NE], Fill::Rand(0.2)),
                ("ple_value.weight", vec![NE, NE], Fill::Rand(0.2)),
                ("ple_norm_key.weight", vec![NE, HC_MULT], Fill::Gain),
                ("ple_norm_query.weight", vec![NE, HC_MULT], Fill::Gain),
                ("ple_norm_conv.weight", vec![NE, HC_MULT], Fill::Gain),
                (
                    "ple_conv1d.weight",
                    vec![PLE_CONV_K, HC_MULT * NE],
                    Fill::Rand(0.2),
                ),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, fill));
            }
        }

        tensors.push(TensorSpec::new(
            p("ffn_gate_inp.weight"),
            vec![NE, N_EXP],
            Fill::Rand(0.2),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_gate_exps.weight"),
            vec![NE, N_FF_EXP, N_EXP],
            fill_proj(),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_up_exps.weight"),
            vec![NE, N_FF_EXP, N_EXP],
            fill_proj(),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_down_exps.weight"),
            vec![N_FF_EXP, NE, N_EXP],
            Fill::Rand(0.3),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_gate_inp_shexp.weight"),
            vec![NE],
            Fill::Rand(0.2),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_gate_shexp.weight"),
            vec![NE, SHEXP_FF],
            Fill::Rand(0.3),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_up_shexp.weight"),
            vec![NE, SHEXP_FF],
            Fill::Rand(0.3),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_down_shexp.weight"),
            vec![SHEXP_FF, NE],
            Fill::Rand(0.3),
        ));
    }

    SyntheticModel { meta, tensors }
}

/// Replace split tensors in [`qwen4exp_full_shape_split`] with all four merged spellings
/// (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_attn_down_inject`, `hc_ffn_down_inject`) PLUS fused
/// `ffn_gate_up_exps` built by interleaving each expert's `[gate | up]` slice bytes.
fn qwen4exp_full_shape_merged(dtype: DType) -> SyntheticModel {
    let mut model = qwen4exp_full_shape_split(dtype);
    for l in 0..4usize {
        if !(l + 1).is_multiple_of(4) {
            model.merge_rows(
                &format!("blk.{l}.attn_qkv_gate.weight"),
                [
                    &format!("blk.{l}.attn_qkv.weight"),
                    &format!("blk.{l}.attn_gate.weight"),
                ],
            );
            model.merge_rows(
                &format!("blk.{l}.ssm_beta_alpha.weight"),
                [
                    &format!("blk.{l}.ssm_beta.weight"),
                    &format!("blk.{l}.ssm_alpha.weight"),
                ],
            );
        }
        model.merge_rows(
            &format!("blk.{l}.hc_attn_down_inject.weight"),
            [
                &format!("blk.{l}.hc_attn_down.weight"),
                &format!("blk.{l}.hc_attn_inject.weight"),
            ],
        );
        model.merge_rows(
            &format!("blk.{l}.hc_ffn_down_inject.weight"),
            [
                &format!("blk.{l}.hc_ffn_down.weight"),
                &format!("blk.{l}.hc_ffn_inject.weight"),
            ],
        );

        let gate_name = format!("blk.{l}.ffn_gate_exps.weight");
        let up_name = format!("blk.{l}.ffn_up_exps.weight");
        let gate = model
            .tensors
            .iter()
            .find(|t| t.name == gate_name)
            .unwrap()
            .clone();
        let up = model
            .tensors
            .iter()
            .find(|t| t.name == up_name)
            .unwrap()
            .clone();
        let n_expert = gate.shape[2];
        let gate_bytes = gate.bytes();
        let up_bytes = up.bytes();
        let g_exp = gate_bytes.len() / n_expert;
        let u_exp = up_bytes.len() / n_expert;
        let mut fused_bytes = Vec::with_capacity(gate_bytes.len() + up_bytes.len());
        for e in 0..n_expert {
            fused_bytes.extend_from_slice(&gate_bytes[e * g_exp..(e + 1) * g_exp]);
            fused_bytes.extend_from_slice(&up_bytes[e * u_exp..(e + 1) * u_exp]);
        }
        model
            .tensors
            .retain(|t| t.name != gate_name && t.name != up_name);
        model.tensors.push(TensorSpec::new(
            format!("blk.{l}.ffn_gate_up_exps.weight"),
            vec![gate.shape[0], gate.shape[1] + up.shape[1], n_expert],
            Fill::Encoded(dtype, fused_bytes),
        ));
    }
    model
}

fn replace_meta(model: &mut SyntheticModel, key: &str, value: Option<Meta>) {
    model.meta.retain(|(k, _)| k != key);
    if let Some(v) = value {
        model.meta.push((key.to_string(), v));
    }
}

fn with_qwen4_tokenizer(model: &mut SyntheticModel, vocab: usize) {
    model.meta.extend([
        ("tokenizer.ggml.model".to_string(), Meta::Str("gpt2".into())),
        (
            "tokenizer.ggml.tokens".to_string(),
            Meta::StrArr((0..vocab).map(|i| format!("t{i}")).collect()),
        ),
        (
            "tokenizer.ggml.merges".to_string(),
            Meta::StrArr(Vec::new()),
        ),
    ]);
}

fn open_with_config(tag: &str, model: &SyntheticModel) -> Result<(Gguf, Config)> {
    let tmp = TempGguf::write(tag, model);
    let gguf = Gguf::open(tmp.path())?;
    let cfg = Config::from_gguf(&gguf)?;
    Ok((gguf, cfg))
}

#[test]
fn qwen4_35b_a3b_metadata_shape_parses() {
    const N_LAYER: usize = 40;
    let ratios: Vec<i32> = (0..N_LAYER)
        .map(|l| if (l + 1).is_multiple_of(4) { 4 } else { 0 })
        .collect();
    let head_count = 16usize;
    let head_offsets: Vec<u64> = (0..head_count).map(|h| (h as u64) * 1009).collect();
    let head_vocabs: Vec<u64> = vec![1009; head_count];
    let mut meta = vec![
        ("general.architecture".into(), Meta::Str(ARCH.into())),
        (mk("block_count"), Meta::U32(N_LAYER as u32)),
        (mk("context_length"), Meta::U32(262_144)),
        (mk("embedding_length"), Meta::U32(2048)),
        (mk("attention.head_count"), Meta::U32(16)),
        (mk("attention.head_count_kv"), Meta::U32(2)),
        (mk("attention.key_length"), Meta::U32(256)),
        (mk("attention.value_length"), Meta::U32(256)),
        (mk("attention.layer_norm_rms_epsilon"), Meta::F32(1e-6)),
        (mk("rope.dimension_count"), Meta::U32(64)),
        (mk("rope.freq_base"), Meta::F32(1e7)),
        (
            mk("rope.dimension_sections"),
            Meta::U32Arr(vec![11, 11, 10, 0]),
        ),
        (mk("full_attention_interval"), Meta::U32(4)),
        (mk("ssm.conv_kernel"), Meta::U32(4)),
        (mk("ssm.state_size"), Meta::U32(128)),
        (mk("ssm.inner_size"), Meta::U32(4096)),
        (mk("ssm.group_count"), Meta::U32(16)),
        (mk("ssm.time_step_rank"), Meta::U32(32)),
        (mk("expert_count"), Meta::U32(256)),
        (mk("expert_used_count"), Meta::U32(8)),
        (mk("expert_feed_forward_length"), Meta::U32(512)),
        (mk("expert_shared_feed_forward_length"), Meta::U32(512)),
        (mk("hyper_connection.count"), Meta::U32(4)),
        (mk("hyper_connection.low_rank"), Meta::U32(256)),
        (mk("attention.indexer.head_count"), Meta::U32(4)),
        (mk("attention.indexer.key_length"), Meta::U32(128)),
        (mk("attention.indexer.top_k"), Meta::U32(2048)),
        (mk("attention.compress_ratios"), Meta::I32Arr(ratios)),
        (mk("ple.layers"), Meta::U32Arr(vec![1])),
        (mk("ple.ngram_size"), Meta::U32(3)),
        (mk("ple.heads_per_ngram"), Meta::U32(8)),
        (mk("ple.conv_kernel"), Meta::U32(4)),
        (mk("embedding_length_per_layer_input"), Meta::U32(160)),
        (mk("ple.eos_token_id"), Meta::U32(248_044)),
        (mk("ple.image_token_id"), Meta::U32(248_056)),
        (
            mk("ple.layer_multipliers"),
            Meta::U64Arr(vec![
                0x9E37_79B9_7F4A_7C15,
                0xBF58_476D_1CE4_E5B9,
                0x94D0_49BB_1331_11EB,
            ]),
        ),
        (mk("ple.head_offsets"), Meta::U64Arr(head_offsets.clone())),
        (mk("ple.head_vocab_sizes"), Meta::U64Arr(head_vocabs)),
    ];
    let mut tensors = vec![TensorSpec::new(
        "token_embd.weight",
        vec![256, 1],
        Fill::Exact(vec![0.0; 256]),
    )];
    for name in qwen4exp_required_names(N_LAYER, 4, Some(1), false) {
        tensors.push(TensorSpec::new(name, vec![1], Fill::Exact(vec![0.0])));
    }
    let cfg = config_from_fixture(
        "q4-35b-a3b",
        &SyntheticModel {
            meta: meta.split_off(0),
            tensors,
        },
    )
    .expect("Qwen4-35B-A3B metadata shape parses");

    assert!(cfg.qwen4exp);
    assert!(!cfg.qwen35, "qwen4exp must not set qwen35");
    assert_eq!(cfg.n_embd_per_layer, 0, "PLE must not trigger Gemma E2B");
    assert_eq!(
        (cfg.n_layer, cfg.n_embd, cfg.n_head, cfg.n_kv),
        (40, 2048, 16, 2)
    );
    assert_eq!(
        (cfg.head_dim, cfg.rope_dim, cfg.full_attn_interval),
        (256, 64, 4)
    );
    assert_eq!(cfg.rope_sections, [11, 11, 10, 0]);
    assert_eq!((cfg.hc_mult, cfg.hc_low_rank), (4, 256));
    assert_eq!(
        (
            cfg.indexer_n_head,
            cfg.indexer_head_size,
            cfg.indexer_top_k,
            cfg.indexer_kpool
        ),
        (4, 128, 2048, 4)
    );
    assert_eq!(
        (cfg.shexp_ff, cfg.shexp_gated, cfg.attn_out_gate),
        (512, true, true)
    );
    let mc = cfg.moe.expect("MoE");
    assert_eq!((mc.n_expert, mc.n_used, mc.n_ff_exp), (256, 8, 512));
    let ple = cfg.qwen4_ple.as_ref().expect("PLE config");
    assert_eq!(
        (
            ple.layer,
            ple.ngram_size,
            ple.heads_per_ngram,
            ple.head_count,
            ple.head_dim,
            ple.conv_kernel
        ),
        (1, 3, 8, 16, 160, 4)
    );
    assert_eq!((ple.eos_token_id, ple.image_token_id), (248_044, 248_056));
    assert_eq!(ple.min_rows(), 16 * 1009);
    assert!(cfg.is_qwen4exp_delta_layer(0) && cfg.is_recurrent_layer(0));
    assert!(cfg.is_qwen4exp_ple_layer(1));
    assert!(cfg.is_qwen4exp_attn_layer(3) && !cfg.is_recurrent_layer(3));
}

#[test]
fn qwen38_flash_next_metadata_shape_parses() {
    const N_LAYER: usize = 48;
    let ratios: Vec<i32> = (0..N_LAYER)
        .map(|l| if (l + 1).is_multiple_of(4) { 4 } else { 0 })
        .collect();
    let head_count = 16usize;
    let head_offsets: Vec<u64> = (0..head_count).map(|h| (h as u64) * 20_000_009).collect();
    let head_vocabs: Vec<u64> = vec![20_000_009; head_count];
    let meta = vec![
        ("general.architecture".into(), Meta::Str(ARCH.into())),
        (mk("block_count"), Meta::U32(N_LAYER as u32)),
        (mk("context_length"), Meta::U32(262_144)),
        (mk("embedding_length"), Meta::U32(2560)),
        (mk("attention.head_count"), Meta::U32(24)),
        (mk("attention.head_count_kv"), Meta::U32(2)),
        (mk("attention.key_length"), Meta::U32(256)),
        (mk("attention.value_length"), Meta::U32(256)),
        (mk("attention.layer_norm_rms_epsilon"), Meta::F32(1e-6)),
        (mk("rope.dimension_count"), Meta::U32(64)),
        (mk("rope.freq_base"), Meta::F32(1e7)),
        (
            mk("rope.dimension_sections"),
            Meta::U32Arr(vec![11, 11, 10, 0]),
        ),
        (mk("full_attention_interval"), Meta::U32(4)),
        (mk("ssm.conv_kernel"), Meta::U32(4)),
        (mk("ssm.state_size"), Meta::U32(128)),
        (mk("ssm.inner_size"), Meta::U32(4096)),
        (mk("ssm.group_count"), Meta::U32(16)),
        (mk("ssm.time_step_rank"), Meta::U32(32)),
        (mk("expert_count"), Meta::U32(512)),
        (mk("expert_used_count"), Meta::U32(10)),
        (mk("expert_feed_forward_length"), Meta::U32(640)),
        (mk("expert_shared_feed_forward_length"), Meta::U32(640)),
        (mk("hyper_connection.count"), Meta::U32(4)),
        (mk("hyper_connection.low_rank"), Meta::U32(320)),
        (mk("attention.indexer.head_count"), Meta::U32(4)),
        (mk("attention.indexer.key_length"), Meta::U32(128)),
        (mk("attention.indexer.top_k"), Meta::U32(2048)),
        (mk("attention.compress_ratios"), Meta::I32Arr(ratios)),
        (mk("ple.layers"), Meta::U32Arr(vec![1])),
        (mk("ple.ngram_size"), Meta::U32(3)),
        (mk("ple.heads_per_ngram"), Meta::U32(8)),
        (mk("ple.conv_kernel"), Meta::U32(4)),
        (mk("embedding_length_per_layer_input"), Meta::U32(160)),
        (mk("ple.eos_token_id"), Meta::U32(248_044)),
        // `ple.image_token_id` intentionally omitted: falls back to `ple.eos_token_id`.
        (
            mk("ple.layer_multipliers"),
            Meta::U64Arr(vec![
                0x9E37_79B9_7F4A_7C15,
                0xBF58_476D_1CE4_E5B9,
                0x94D0_49BB_1331_11EB,
            ]),
        ),
        (mk("ple.head_offsets"), Meta::U64Arr(head_offsets)),
        (mk("ple.head_vocab_sizes"), Meta::U64Arr(head_vocabs)),
    ];
    let mut tensors = vec![TensorSpec::new(
        "token_embd.weight",
        vec![512, 1],
        Fill::Exact(vec![0.0; 512]),
    )];
    for name in qwen4exp_required_names(N_LAYER, 4, Some(1), true) {
        tensors.push(TensorSpec::new(name, vec![1], Fill::Exact(vec![0.0])));
    }
    let cfg = config_from_fixture("q38-flash-next", &SyntheticModel { meta, tensors })
        .expect("Qwen3.8-Flash-Next metadata shape parses");

    assert_eq!(
        (cfg.n_layer, cfg.n_embd, cfg.n_head, cfg.n_kv),
        (48, 2560, 24, 2)
    );
    assert_eq!((cfg.hc_mult, cfg.hc_low_rank), (4, 320));
    assert_eq!(cfg.n_embd_per_layer, 0);
    let mc = cfg.moe.expect("MoE");
    assert_eq!((mc.n_expert, mc.n_used, mc.n_ff_exp), (512, 10, 640));
    assert_eq!(cfg.shexp_ff, 640);
    let ple = cfg.qwen4_ple.as_ref().expect("PLE config");
    assert_eq!(ple.image_token_id, 248_044, "falls back to eos_token_id");
    assert_eq!(ple.min_rows(), 16 * 20_000_009);
    assert_eq!(cfg.fused_exps_layers.len(), 48);
}

#[test]
fn a_merged_qwen4exp_file_loads_the_same_weights_as_the_split_one() {
    for dtype in [DType::F32, DType::Q8_0] {
        let what = format!("{dtype:?}");
        let split_model = qwen4exp_full_shape_split(dtype);
        let merged_model = qwen4exp_full_shape_merged(dtype);
        let (split_g, split_cfg) =
            open_with_config(&format!("q4-split-{dtype:?}"), &split_model).expect("split opens");
        let (merged_g, merged_cfg) =
            open_with_config(&format!("q4-merged-{dtype:?}"), &merged_model).expect("merged opens");

        assert!(split_cfg.fused_exps_layers.is_empty(), "{what}");
        assert_eq!(merged_cfg.fused_exps_layers.len(), 4, "{what}");
        assert_eq!(
            weight_footprint(&merged_g).total(),
            weight_footprint(&split_g).total(),
            "{what}: merged vs split weight footprint must match"
        );

        // Every tensor in both files passes shape validation.
        for t in split_g.tensors() {
            check_weight_shape(&split_cfg, &t.name, &t.shape)
                .unwrap_or_else(|e| panic!("{what} split {}: {e}", t.name));
        }
        for t in merged_g.tensors() {
            check_weight_shape(&merged_cfg, &t.name, &t.shape)
                .unwrap_or_else(|e| panic!("{what} merged {}: {e}", t.name));
        }

        // Split-only non-MoE tensors (`attn_qkv`, `attn_gate`, `ssm_beta`, `ssm_alpha`,
        // `hc_attn_down`, `hc_attn_inject`, `hc_ffn_down`, `hc_ffn_inject`) must load identical
        // bytes and dequantized floats from both spellings.
        for l in 0..4 {
            let mut split_names = vec![
                format!("blk.{l}.hc_attn_down.weight"),
                format!("blk.{l}.hc_attn_inject.weight"),
                format!("blk.{l}.hc_ffn_down.weight"),
                format!("blk.{l}.hc_ffn_inject.weight"),
            ];
            if split_cfg.is_qwen4exp_delta_layer(l) {
                split_names.extend([
                    format!("blk.{l}.attn_qkv.weight"),
                    format!("blk.{l}.attn_gate.weight"),
                    format!("blk.{l}.ssm_beta.weight"),
                    format!("blk.{l}.ssm_alpha.weight"),
                ]);
            }
            for name in split_names {
                assert_eq!(
                    merged_g
                        .tensor_bytes(&name)
                        .expect("merged split byte view"),
                    split_g.tensor_bytes(&name).expect("split byte view"),
                    "{what} raw bytes differ for {name}"
                );
                let (m_vals, m_shape) =
                    load_tensor_dequant(&merged_g, &name).expect("dequant merged");
                let (s_vals, s_shape) =
                    load_tensor_dequant(&split_g, &name).expect("dequant split");
                assert_eq!(m_shape, s_shape, "{what} shape {name}");
                let m_bits: Vec<u32> = m_vals.iter().map(|v| v.to_bits()).collect();
                let s_bits: Vec<u32> = s_vals.iter().map(|v| v.to_bits()).collect();
                assert_eq!(m_bits, s_bits, "{what} values differ for {name}");
            }

            // `ffn_gate_up_exps` in `merged` interleaves expert `e`'s `gate` + `up` slices.
            let (fused, fused_shape) =
                load_tensor_dequant(&merged_g, &format!("blk.{l}.ffn_gate_up_exps.weight"))
                    .expect("dequant fused exps");
            let (gate, gate_shape) =
                load_tensor_dequant(&split_g, &format!("blk.{l}.ffn_gate_exps.weight"))
                    .expect("dequant gate exps");
            let (up, up_shape) =
                load_tensor_dequant(&split_g, &format!("blk.{l}.ffn_up_exps.weight"))
                    .expect("dequant up exps");
            assert_eq!(gate_shape, up_shape);
            assert_eq!(
                fused_shape,
                vec![gate_shape[0], gate_shape[1] * 2, gate_shape[2]],
                "{what} layer {l} fused exps shape"
            );
            let n_exp = gate_shape[2];
            let exp_elems = gate_shape[0] * gate_shape[1];
            for e in 0..n_exp {
                let fused_slice = &fused[e * 2 * exp_elems..(e + 1) * 2 * exp_elems];
                let (f_gate, f_up) = fused_slice.split_at(exp_elems);
                let s_gate = &gate[e * exp_elems..(e + 1) * exp_elems];
                let s_up = &up[e * exp_elems..(e + 1) * exp_elems];
                assert_eq!(
                    f_gate.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    s_gate.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{what} layer {l} expert {e} gate"
                );
                assert_eq!(
                    f_up.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    s_up.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{what} layer {l} expert {e} up"
                );
            }
        }
    }
}

#[test]
fn qwen4exp_skips_inline_mtp_tensors_and_refuses_bad_nextn() {
    let mut model = qwen4exp_full_shape_split(DType::F32);
    replace_meta(&mut model, &mk("block_count"), Some(Meta::U32(5)));
    model.meta.push((mk("nextn_predict_layers"), Meta::U32(1)));
    // Inline MTP tensors at `blk.4.*` and `nextn.*` must be skipped without error.
    for (name, shape) in [
        ("nextn.embed_tokens.weight", vec![32, 48]),
        ("nextn.eh_proj.weight", vec![64, 32]),
        ("blk.4.attn_norm.weight", vec![32]),
        ("blk.4.nextn.hc_head_norm.weight", vec![32]),
        ("blk.4.ffn_gate_exps.weight", vec![32, 16, 4]),
    ] {
        model
            .tensors
            .push(TensorSpec::new(name, shape, Fill::Rand(0.1)));
    }
    // Per-block array (`attention.compress_ratios`) must have `block_count = 5` entries, NextN
    // included; a 4-entry trunk-only array is refused.
    let why = refusal(config_from_fixture("q4-mtp-short-cr", &model));
    assert!(
        why.contains("attention.compress_ratios has 4 entries; block_count is 5"),
        "{why}"
    );
    replace_meta(
        &mut model,
        &mk("attention.compress_ratios"),
        Some(Meta::I32Arr(vec![0, 0, 0, 2, 0])),
    );
    let cfg = config_from_fixture("q4-mtp-skip", &model).expect("inline MTP skips cleanly");
    assert_eq!((cfg.n_layer, cfg.n_layer_nextn), (4, 1));

    // Refuses > 1 MTP layer.
    replace_meta(&mut model, &mk("nextn_predict_layers"), Some(Meta::U32(2)));
    let why = refusal(config_from_fixture("q4-mtp-2", &model));
    assert!(
        why.contains("nextn_predict_layers=2 > 1 not supported"),
        "{why}"
    );

    // Refuses nextn_predict_layers >= block_count.
    replace_meta(&mut model, &mk("block_count"), Some(Meta::U32(1)));
    replace_meta(&mut model, &mk("nextn_predict_layers"), Some(Meta::U32(1)));
    let why = refusal(config_from_fixture("q4-mtp-eq", &model));
    assert!(why.contains("must be < block_count=1"), "{why}");
}

#[test]
fn qwen4exp_allows_omitted_ple_and_refuses_unknown_layouts_and_tensors() {
    // Omitting `ple.layers` disables PLE cleanly (`qwen4_ple = None`) and accepts omitted PLE tensors.
    let mut no_ple = qwen4exp_full_shape_split(DType::F32);
    replace_meta(&mut no_ple, &mk("ple.layers"), None);
    no_ple
        .tensors
        .retain(|t| t.name != "per_layer_token_embd.weight" && !t.name.contains(".ple_"));
    let cfg = config_from_fixture("q4-no-ple", &no_ple).expect("PLE optional when absent");
    assert!(cfg.qwen4_ple.is_none());
    assert!(!cfg.is_qwen4exp_ple_layer(1));

    // `attention.recurrent_layers` disagreeing with `full_attention_interval = 4`.
    let mut bad = qwen4exp_full_shape_split(DType::F32);
    bad.meta.push((
        mk("attention.recurrent_layers"),
        Meta::BoolArr(vec![true, false, true, false]),
    ));
    let why = refusal(config_from_fixture("q4-bad-recr", &bad));
    assert!(
        why.contains("attention.recurrent_layers marks block 1 full attention"),
        "{why}"
    );

    // Zero `full_attention_interval`.
    let mut bad = qwen4exp_full_shape_split(DType::F32);
    replace_meta(&mut bad, &mk("full_attention_interval"), Some(Meta::U32(0)));
    assert!(refusal(config_from_fixture("q4-int0", &bad)).contains("full_attention_interval"));

    // Hyper-connection bounds (`count <= 1`, `low_rank = 0`).
    let mut bad = qwen4exp_full_shape_split(DType::F32);
    replace_meta(&mut bad, &mk("hyper_connection.count"), Some(Meta::U32(1)));
    assert!(refusal(config_from_fixture("q4-hc1", &bad)).contains("hyper_connection.count"));
    let mut bad = qwen4exp_full_shape_split(DType::F32);
    replace_meta(
        &mut bad,
        &mk("hyper_connection.low_rank"),
        Some(Meta::U32(0)),
    );
    assert!(refusal(config_from_fixture("q4-hclr0", &bad)).contains("hyper_connection.low_rank"));

    // DeltaNet product invariant (`ssm.state_size * ssm.time_step_rank != ssm.inner_size`).
    let mut bad = qwen4exp_full_shape_split(DType::F32);
    replace_meta(&mut bad, &mk("ssm.state_size"), Some(Meta::U32(6)));
    assert!(refusal(config_from_fixture("q4-ssm-prod", &bad)).contains("ssm.state_size"));

    // Non-causal / value_length mismatch.
    let mut bad = qwen4exp_full_shape_split(DType::F32);
    bad.meta.push((mk("attention.causal"), Meta::Bool(false)));
    assert!(refusal(config_from_fixture("q4-noncausal", &bad)).contains("attention.causal"));
    let mut bad = qwen4exp_full_shape_split(DType::F32);
    replace_meta(&mut bad, &mk("attention.value_length"), Some(Meta::U32(8)));
    assert!(refusal(config_from_fixture("q4-vlen", &bad)).contains("attention.value_length"));

    // Indexer + compress_ratios refusals.
    let mut bad = qwen4exp_full_shape_split(DType::F32);
    replace_meta(
        &mut bad,
        &mk("attention.indexer.key_length"),
        Some(Meta::U32(15)),
    );
    assert!(refusal(config_from_fixture("q4-ix-odd", &bad)).contains("must be even"));
    let mut bad = qwen4exp_full_shape_split(DType::F32);
    replace_meta(
        &mut bad,
        &mk("attention.indexer.key_length"),
        Some(Meta::U32(4)),
    );
    assert!(refusal(config_from_fixture("q4-ix-narrow", &bad)).contains("narrower than"));
    let mut bad = qwen4exp_full_shape_split(DType::F32);
    replace_meta(
        &mut bad,
        &mk("attention.compress_ratios"),
        Some(Meta::I32Arr(vec![0, 0, 0, 1])),
    );
    assert!(refusal(config_from_fixture("q4-cr1", &bad)).contains("above 1"));
    let mut bad = qwen4exp_full_shape_split(DType::F32);
    replace_meta(
        &mut bad,
        &mk("attention.compress_ratios"),
        Some(Meta::I32Arr(vec![0, 0, 0, 3])),
    );
    assert!(refusal(config_from_fixture("q4-cr3", &bad)).contains("divides the budget"));

    // PLE refusals: multiple layers, full-attn layer, ngram_size=9, zero head vocab, int32 overflow.
    for (tag, key, val, needle) in [
        (
            "q4-ple-2",
            "ple.layers",
            Meta::U32Arr(vec![0, 1]),
            "only one PLE layer",
        ),
        (
            "q4-ple-attn",
            "ple.layers",
            Meta::U32Arr(vec![3]),
            "not a linear attention layer",
        ),
        (
            "q4-ple-oob",
            "ple.layers",
            Meta::U32Arr(vec![4]),
            "out of range",
        ),
        ("q4-ple-ng9", "ple.ngram_size", Meta::U32(9), "out of range"),
        (
            "q4-ple-v0",
            "ple.head_vocab_sizes",
            Meta::U64Arr(vec![5, 0, 8, 11]),
            "does not fit int32",
        ),
        (
            "q4-ple-ovf",
            "ple.head_offsets",
            Meta::U64Arr(vec![i32::MAX as u64, 5, 12, 20]),
            "does not fit int32",
        ),
    ] {
        let mut bad = qwen4exp_full_shape_split(DType::F32);
        replace_meta(&mut bad, &mk(key), Some(val));
        let why = refusal(config_from_fixture(tag, &bad));
        assert!(why.contains(needle), "{tag}: {why}");
    }

    // Non-F32 `per_layer_token_embd.scale` refused.
    let mut bad = qwen4exp_full_shape_split(DType::F32);
    bad.tensors.push(TensorSpec::new(
        "per_layer_token_embd.scale",
        vec![1],
        Fill::ExactF16(vec![1.0]),
    ));
    assert!(refusal(config_from_fixture("q4-ple-scale-f16", &bad)).contains("must be F32"));

    // Missing required tensor & unexpected tensor refused by name.
    let mut bad = qwen4exp_full_shape_split(DType::F32);
    bad.tensors
        .retain(|t| t.name != "blk.3.indexer.k_norm.weight");
    assert!(
        refusal(config_from_fixture("q4-miss-ix", &bad)).contains("blk.3.indexer.k_norm.weight")
    );

    let mut bad = qwen4exp_full_shape_split(DType::F32);
    bad.tensors.push(TensorSpec::new(
        "blk.0.attn_norm.weight",
        vec![32],
        Fill::Gain,
    ));
    assert!(refusal(config_from_fixture("q4-extra-norm", &bad)).contains("blk.0.attn_norm.weight"));

    // Mixed fused and split expert banks on the same layer refused.
    let mut bad = qwen4exp_full_shape_merged(DType::F32);
    bad.tensors.push(TensorSpec::new(
        "blk.0.ffn_gate_exps.weight",
        vec![32, 16, 4],
        Fill::Rand(0.2),
    ));
    assert!(
        refusal(config_from_fixture("q4-mixed-exps", &bad)).contains("cannot appear beside split")
    );

    // Unapplied projection bias is refused; `.scale` parses.
    let mut bad = qwen4exp_full_shape_split(DType::F32);
    bad.tensors.push(TensorSpec::new(
        "blk.3.attn_q.bias",
        vec![64],
        Fill::Rand(0.1),
    ));
    assert!(refusal(config_from_fixture("q4-qbias", &bad)).contains("attn_q.bias"));

    let mut scaled = qwen4exp_full_shape_split(DType::F32);
    scaled.tensors.push(TensorSpec::new(
        "blk.0.hc_attn_down.scale",
        vec![1],
        Fill::Exact(vec![1.0]),
    ));
    config_from_fixture("q4-scale", &scaled).expect("hc_attn_down.scale parses");
}

#[test]
fn qwen4exp_seam_model_checks_ple_shape_and_runner_refuses_execution() {
    let mut bad = qwen4exp_full_shape_split(DType::F32);
    with_qwen4_tokenizer(&mut bad, 48);
    // Shrink `per_layer_token_embd.weight` below `ple.min_rows() = 31` -> refused by `SeamModel::load_with`.
    if let Some(ple) = bad
        .tensors
        .iter_mut()
        .find(|t| t.name == "per_layer_token_embd.weight")
    {
        ple.shape = vec![16, 30];
        ple.fill = Fill::Rand(0.2);
    }
    let bad_tmp = TempGguf::write("q4-bad-ple-rows", &bad);
    let ecfg = std::sync::Arc::new(crate::EngineConfig::default());
    let err = crate::SeamModel::load_with(bad_tmp.path(), None, ecfg.clone())
        .err()
        .expect("short PLE table must be refused")
        .to_string();
    assert!(
        err.contains("per_layer_token_embd.weight") && err.contains(">=31"),
        "unexpected error: {err}"
    );

    // Mismatched PLE width (4 * 16 = 64 != NE = 32) is refused cleanly before execution on both
    // CPU and Vulkan, while EP still refuses with "not yet implemented".
    let mut ok_model = qwen4exp_full_shape_merged(DType::Q8_0);
    with_qwen4_tokenizer(&mut ok_model, 48);
    let ok_tmp = TempGguf::write("q4-seam-ok", &ok_model);
    let seam =
        crate::SeamModel::load_with(ok_tmp.path(), None, ecfg.clone()).expect("SeamModel opens");
    assert!(seam.config().qwen4exp);

    let width_err = seam
        .generate_cpu("t0", 1, None, |_| {})
        .unwrap_err()
        .to_string();
    assert!(
        width_err.contains("does not match embedding_length"),
        "{width_err}"
    );

    #[cfg(not(target_os = "macos"))]
    {
        let vk_err = seam
            .vulkan_session(32)
            .err()
            .expect("vulkan_session refuses mismatched PLE width")
            .to_string();
        assert!(
            vk_err.contains("does not match embedding_length"),
            "{vk_err}"
        );

        let ep_err = crate::seam::expert_parallel_guard(seam.config())
            .unwrap_err()
            .to_string();
        assert!(ep_err.contains("not yet implemented"), "{ep_err}");
    }

    // Matching PLE width (4 * 8 = 32 == NE) executes cleanly on CPU.
    let mut run_model = qwen4exp_full_shape_merged(DType::Q8_0);
    with_qwen4_tokenizer(&mut run_model, 48);
    replace_meta(
        &mut run_model,
        &mk("embedding_length_per_layer_input"),
        Some(Meta::U32(8)),
    );
    if let Some(ple) = run_model
        .tensors
        .iter_mut()
        .find(|t| t.name == "per_layer_token_embd.weight")
    {
        ple.shape = vec![8, 35];
        ple.fill = Fill::Rand(0.2);
    }
    let run_tmp = TempGguf::write("q4-seam-cpu-run", &run_model);
    let run_seam =
        crate::SeamModel::load_with(run_tmp.path(), None, ecfg).expect("SeamModel opens");
    let generated = run_seam
        .generate_cpu_ids(&[0, 1, 2, 3], 1, |_| {})
        .expect("CPU PLE runs when PLE width matches n_embd");
    assert_eq!(generated.len(), 1);
}
