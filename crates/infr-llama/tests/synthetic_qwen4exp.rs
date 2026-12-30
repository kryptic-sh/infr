//! Synthetic-GGUF harness for `qwen4exp` main layers, QSA sparse indexer, and PLE:
//! 3:1 gated-DeltaNet / QSA full-attention hybrid, 4-stream elementwise hyper-connections
//! (`hc_{attn,ffn}_{norm,down,up,inject}` and `output_hc_{norm,down,up}`), per-layer n-gram hash
//! embeddings (PLE with optional `.scale`, EOS window reset, signed-sqrt sigmoid gate, dilated
//! depthwise causal conv1d + recurrent state), sigmoid GDN output gate, interleaved gated full
//! attention with partial IMRoPE, routed MoE + sigmoid-gated shared expert, untied output, merged
//! and split tensor spellings, and quantized expert banks.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_qwen4exp --locked
//! INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> \
//!   cargo test -p infr-llama --test synthetic_qwen4exp -- --ignored \
//!     synthetic_qwen4exp_regenerate_llama_cpp_fixture
//! ```

#[path = "support/llama_fixture.rs"]
mod llama_fixture;
#[path = "support/row_identity.rs"]
mod row_identity;

use infr_core::tensor::DType;
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
use infr_testkit::llama_cpp::{llama_cpp_version, llama_debug_logits, write_or_compare_fixture};
use llama_fixture::{max_abs_diff, token_text};
use std::fmt::Write as _;

const ARCH: &str = "qwen4exp";
const N_LAYER: usize = 8;
const INTERVAL: usize = 4;
const NE: usize = 64;
const VOCAB: usize = 64;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const HD: usize = 16;
const ROPE_DIM: usize = 8;
const HC_MULT: usize = 4;
const HC_LOW_RANK: usize = 16;
const N_EXPERT: usize = 8;
const N_USED: usize = 2;
const N_FF_EXP: usize = 32;
const SHEXP_FF: usize = 32;
const D_CONV: usize = 4;
const D_STATE: usize = 8;
const N_GROUP: usize = 2;
const DT_RANK_3X: usize = 6; // 3x key heads
const DT_RANK_2X: usize = 4; // 2x key heads
const IX_HEAD: usize = 2;
const IX_DIM: usize = 16;
const IX_TOP_K: usize = 32;
const KPOOL: usize = 4;
const QSA_TOP_K: usize = 16;
const ROPE_THETA: f32 = 1.0e7;
const RMS_EPS: f32 = 1.0e-6;

const PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61, 14, 33, 20, 1, 49, 17, 55, 9, 28];
const PROMPT_LENS: &[usize] = &[1, 7, 16];
const ORACLE_FIXTURE: &str = "tests/fixtures/synthetic_qwen4exp_llama_cpp.txt";
const QSA_PROMPT: &[u32] = &[
    3, 11, 5, 40, 27, 8, 61, 14, 33, 20, 1, 49, 17, 55, 9, 28, 4, 19, 42, 7, 30, 58, 12, 23, 45, 6,
    51, 15, 38, 25, 2, 60, 10, 36, 48, 18, 29, 53, 13, 44, 21, 57, 16, 35, 24, 62, 19, 31,
];
const QSA_PROMPT_LENS: &[usize] = &[3, 4, 19, 20, 27, 44, 47];
const QSA_ORACLE_FIXTURE: &str = "tests/fixtures/synthetic_qwen4exp_qsa_llama_cpp.txt";
const ORACLE_MAX_ABS: f32 = 1.0e-4;

const PLE_LAYER: usize = 1;
const PLE_NGRAM: usize = 3;
const PLE_HEADS_PER_NGRAM: usize = 1;
const PLE_HEADS: usize = (PLE_NGRAM - 1) * PLE_HEADS_PER_NGRAM; // 2
const PLE_DIM: usize = 32; // PLE_HEADS * PLE_DIM = 64 = NE, block-aligned for IQ4_NL
const PLE_CONV_K: usize = 4;
const PLE_EOS_TOKEN_ID: u32 = 2;
const PLE_MULTIPLIERS: [u64; PLE_NGRAM] = [
    0x9E37_79B9_7F4A_7C15,
    0xBF58_476D_1CE4_E5B9,
    0x94D0_49BB_1331_11EB,
];
const PLE_OFFSETS: [u64; PLE_HEADS] = [3, 20];
const PLE_VOCABS: [u64; PLE_HEADS] = [13, 17];
const PLE_ROWS: usize = 41;
const PLE_SCALE: f32 = 1.75;
// Prompt crossing two `PLE_EOS_TOKEN_ID` (2) boundaries and exceeding conv history (K-1)*dil = 9.
const PLE_PROMPT: &[u32] = &[3, 11, 5, 40, 2, 27, 8, 61, 14, 2, 33, 20, 1, 49, 17, 55];
const PLE_PROMPT_LENS: &[usize] = &[1, 5, 6, 12, 16];
const PLE_ORACLE_FIXTURE: &str = "tests/fixtures/synthetic_qwen4exp_ple_llama_cpp.txt";

fn mk(k: &str) -> String {
    format!("{ARCH}.{k}")
}

fn varied_gain(n: usize, phase: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.65 + 0.25 * (((i * 7 + phase) % 11) as f32 - 5.0) / 5.0)
        .collect()
}

fn qwen4exp_model(dt_rank: usize, expert_dtype: DType, merged: bool) -> SyntheticModel {
    let d_inner = D_STATE * dt_rank;
    let head_v = D_STATE;
    let cc = d_inner + 2 * N_GROUP * D_STATE;
    let fill_exps = || {
        if expert_dtype == DType::F32 {
            Fill::Rand(0.25)
        } else {
            Fill::Quant(expert_dtype)
        }
    };

    let meta = vec![
        ("general.architecture".into(), Meta::Str(ARCH.into())),
        (mk("block_count"), Meta::U32(N_LAYER as u32)),
        (mk("context_length"), Meta::U32(256)),
        (mk("embedding_length"), Meta::U32(NE as u32)),
        (mk("attention.head_count"), Meta::U32(N_HEAD as u32)),
        (mk("attention.head_count_kv"), Meta::U32(N_KV as u32)),
        (mk("attention.key_length"), Meta::U32(HD as u32)),
        (mk("attention.value_length"), Meta::U32(HD as u32)),
        (mk("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        (mk("rope.dimension_count"), Meta::U32(ROPE_DIM as u32)),
        (mk("rope.freq_base"), Meta::F32(ROPE_THETA)),
        (
            mk("rope.dimension_sections"),
            Meta::U32Arr(vec![2, 1, 1, 0]),
        ),
        (mk("full_attention_interval"), Meta::U32(INTERVAL as u32)),
        (mk("ssm.conv_kernel"), Meta::U32(D_CONV as u32)),
        (mk("ssm.state_size"), Meta::U32(D_STATE as u32)),
        (mk("ssm.inner_size"), Meta::U32(d_inner as u32)),
        (mk("ssm.group_count"), Meta::U32(N_GROUP as u32)),
        (mk("ssm.time_step_rank"), Meta::U32(dt_rank as u32)),
        (mk("expert_count"), Meta::U32(N_EXPERT as u32)),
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
            Meta::I32Arr(vec![0, 0, 0, KPOOL as i32, 0, 0, 0, KPOOL as i32]),
        ),
        ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
        (
            "tokenizer.ggml.tokens".into(),
            Meta::StrArr(
                (0..VOCAB as u32)
                    .map(|i| token_text(i).to_string())
                    .collect(),
            ),
        ),
        ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
        ("tokenizer.ggml.eos_token_id".into(), Meta::U32(2)),
        ("tokenizer.ggml.add_bos_token".into(), Meta::Bool(false)),
    ];

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.45)),
        TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.35)),
        TensorSpec::new(
            "output_hc_norm.weight",
            vec![NE, HC_MULT],
            Fill::Exact(varied_gain(NE * HC_MULT, 19)),
        ),
        TensorSpec::new(
            "output_hc_down.weight",
            vec![HC_MULT * NE, HC_LOW_RANK],
            Fill::Rand(0.25),
        ),
        TensorSpec::new(
            "output_hc_up.weight",
            vec![HC_LOW_RANK, HC_MULT * NE],
            Fill::Rand(0.25),
        ),
    ];

    for l in 0..N_LAYER {
        let p = |n: &str| format!("blk.{l}.{n}");
        for (si, side) in ["hc_attn", "hc_ffn"].iter().enumerate() {
            tensors.push(TensorSpec::new(
                p(&format!("{side}_norm.weight")),
                vec![NE, HC_MULT],
                Fill::Exact(varied_gain(NE * HC_MULT, l * 7 + si * 3 + 1)),
            ));
            tensors.push(TensorSpec::new(
                p(&format!("{side}_down.weight")),
                vec![HC_MULT * NE, HC_LOW_RANK],
                Fill::Rand(0.22),
            ));
            tensors.push(TensorSpec::new(
                p(&format!("{side}_up.weight")),
                vec![HC_LOW_RANK, HC_MULT * NE],
                Fill::Rand(0.22),
            ));
            tensors.push(TensorSpec::new(
                p(&format!("{side}_inject.weight")),
                vec![HC_MULT * NE, HC_MULT],
                Fill::Rand(0.25),
            ));
        }

        if (l + 1).is_multiple_of(INTERVAL) {
            for (name, shape, fill) in [
                ("attn_q.weight", vec![NE, 2 * N_HEAD * HD], Fill::Rand(0.3)),
                ("attn_k.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
                ("attn_v.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
                (
                    "attn_output.weight",
                    vec![N_HEAD * HD, NE],
                    Fill::Rand(0.25),
                ),
                (
                    "attn_q_norm.weight",
                    vec![HD],
                    Fill::Exact(varied_gain(HD, l * 5 + 2)),
                ),
                (
                    "attn_k_norm.weight",
                    vec![HD],
                    Fill::Exact(varied_gain(HD, l * 5 + 4)),
                ),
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
            let decays: Vec<f32> = (0..dt_rank).map(|h| -0.7 - 0.15 * (h as f32)).collect();
            for (name, shape, fill) in [
                ("attn_qkv.weight", vec![NE, cc], Fill::Rand(0.25)),
                ("attn_gate.weight", vec![NE, d_inner], Fill::Rand(0.3)),
                ("ssm_conv1d.weight", vec![D_CONV, cc], Fill::Rand(0.2)),
                ("ssm_dt.bias", vec![dt_rank], Fill::Rand(0.2)),
                ("ssm_a", vec![dt_rank], Fill::Exact(decays)),
                ("ssm_beta.weight", vec![NE, dt_rank], Fill::Rand(0.25)),
                ("ssm_alpha.weight", vec![NE, dt_rank], Fill::Rand(0.25)),
                (
                    "ssm_norm.weight",
                    vec![head_v],
                    Fill::Exact(varied_gain(head_v, l * 3 + 1)),
                ),
                ("ssm_out.weight", vec![d_inner, NE], Fill::Rand(0.25)),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, fill));
            }
        }

        tensors.push(TensorSpec::new(
            p("ffn_gate_inp.weight"),
            vec![NE, N_EXPERT],
            Fill::Rand(0.4),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_gate_exps.weight"),
            vec![NE, N_FF_EXP, N_EXPERT],
            fill_exps(),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_up_exps.weight"),
            vec![NE, N_FF_EXP, N_EXPERT],
            fill_exps(),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_down_exps.weight"),
            vec![N_FF_EXP, NE, N_EXPERT],
            fill_exps(),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_gate_inp_shexp.weight"),
            vec![NE],
            Fill::Rand(0.4),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_gate_shexp.weight"),
            vec![NE, SHEXP_FF],
            Fill::Rand(0.25),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_up_shexp.weight"),
            vec![NE, SHEXP_FF],
            Fill::Rand(0.25),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_down_shexp.weight"),
            vec![SHEXP_FF, NE],
            Fill::Rand(0.25),
        ));
    }

    let mut model = SyntheticModel { meta, tensors };
    if merged {
        for l in 0..N_LAYER {
            if !(l + 1).is_multiple_of(INTERVAL) {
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
                .expect("gate_exps")
                .clone();
            let up = model
                .tensors
                .iter()
                .find(|t| t.name == up_name)
                .expect("up_exps")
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
                Fill::Encoded(expert_dtype, fused_bytes),
            ));
        }
    }
    model
}

fn qwen4exp_qsa_model(dt_rank: usize, expert_dtype: DType, merged: bool) -> SyntheticModel {
    let mut model = qwen4exp_model(dt_rank, expert_dtype, merged);
    for (k, v) in &mut model.meta {
        if k == &mk("attention.indexer.top_k") {
            *v = Meta::U32(QSA_TOP_K as u32);
        }
    }
    for t in &mut model.tensors {
        if t.name.ends_with("indexer.q_norm.weight") {
            let l: usize = t
                .name
                .strip_prefix("blk.")
                .and_then(|r| r.split_once('.'))
                .and_then(|(n, _)| n.parse().ok())
                .unwrap_or(0);
            t.fill = Fill::Exact(varied_gain(IX_DIM, l * 3 + 5));
        } else if t.name.ends_with("indexer.k_norm.weight") {
            let l: usize = t
                .name
                .strip_prefix("blk.")
                .and_then(|r| r.split_once('.'))
                .and_then(|(n, _)| n.parse().ok())
                .unwrap_or(0);
            t.fill = Fill::Exact(varied_gain(IX_DIM, l * 3 + 9));
        }
    }
    model
}

fn qwen4exp_ple_model(
    dt_rank: usize,
    expert_dtype: DType,
    ple_dtype: DType,
    ple_scale: Option<f32>,
    merged: bool,
) -> SyntheticModel {
    let mut model = qwen4exp_model(dt_rank, expert_dtype, false);
    model.meta.extend([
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
        (mk("ple.eos_token_id"), Meta::U32(PLE_EOS_TOKEN_ID)),
        (
            mk("ple.layer_multipliers"),
            Meta::U64Arr(PLE_MULTIPLIERS.to_vec()),
        ),
        (mk("ple.head_offsets"), Meta::U64Arr(PLE_OFFSETS.to_vec())),
        (
            mk("ple.head_vocab_sizes"),
            Meta::U64Arr(PLE_VOCABS.to_vec()),
        ),
    ]);
    let ple_fill = if ple_dtype == DType::F32 {
        Fill::Rand(0.35)
    } else {
        Fill::Quant(ple_dtype)
    };
    model.tensors.push(TensorSpec::new(
        "per_layer_token_embd.weight",
        vec![PLE_DIM, PLE_ROWS],
        ple_fill,
    ));
    if let Some(scale) = ple_scale {
        model.tensors.push(TensorSpec::new(
            "per_layer_token_embd.scale",
            vec![1],
            Fill::Exact(vec![scale]),
        ));
    }
    let p = |n: &str| format!("blk.{PLE_LAYER}.{n}");
    for (name, shape, fill) in [
        ("ple_key.weight", vec![NE, HC_MULT * NE], Fill::Rand(0.28)),
        ("ple_value.weight", vec![NE, NE], Fill::Rand(0.32)),
        (
            "ple_norm_key.weight",
            vec![NE, HC_MULT],
            Fill::Exact(varied_gain(NE * HC_MULT, 11)),
        ),
        (
            "ple_norm_query.weight",
            vec![NE, HC_MULT],
            Fill::Exact(varied_gain(NE * HC_MULT, 17)),
        ),
        (
            "ple_norm_conv.weight",
            vec![NE, HC_MULT],
            Fill::Exact(varied_gain(NE * HC_MULT, 23)),
        ),
        (
            "ple_conv1d.weight",
            vec![PLE_CONV_K, HC_MULT * NE],
            Fill::Rand(0.25),
        ),
    ] {
        model.tensors.push(TensorSpec::new(p(name), shape, fill));
    }
    if merged {
        for l in 0..N_LAYER {
            if !(l + 1).is_multiple_of(INTERVAL) {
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
                .expect("gate_exps")
                .clone();
            let up = model
                .tensors
                .iter()
                .find(|t| t.name == up_name)
                .expect("up_exps")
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
                Fill::Encoded(expert_dtype, fused_bytes),
            ));
        }
    }
    model
}

fn kv_config(kv: &str) -> infr_llama::EngineConfig {
    let mut cfg = infr_testkit::env_device_config();
    let dt = infr_core::budget::parse_kv_dtype(kv).expect("a KV format name");
    cfg.kv.type_k = Some(dt);
    cfg.kv.type_k_specified = true;
    cfg.kv.type_v = Some(dt);
    cfg.kv.type_v_specified = true;
    cfg
}

fn load(tmp: &TempGguf, kv: &str) -> anyhow::Result<infr_llama::SeamModel> {
    infr_llama::SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(kv_config(kv)))
}

fn cpu_logits(tag: &str, model: &SyntheticModel, prompt: &[u32]) -> Vec<f32> {
    let tmp = TempGguf::write(tag, model);
    load(&tmp, "f32")
        .expect("synthetic qwen4exp load")
        .prefill_logits_cpu(prompt)
        .expect("cpu prefill")
}

/// Read multi-length sections (`# len: N`, `# tokens: ...`, logits) from [`ORACLE_FIXTURE`].
fn read_oracle_sections(fixture: &str) -> Vec<(Vec<u32>, Vec<f32>)> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(fixture);
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut out = Vec::new();
    let mut cur_tokens: Option<Vec<u32>> = None;
    let mut cur_logits: Vec<f32> = Vec::new();
    for line in text.lines() {
        if let Some(ids) = line.strip_prefix("# tokens:") {
            if let Some(toks) = cur_tokens.take() {
                out.push((toks, std::mem::take(&mut cur_logits)));
            }
            cur_tokens = Some(
                ids.split_whitespace()
                    .map(|t| t.parse().expect("a token id"))
                    .collect(),
            );
        } else if !line.starts_with('#') && !line.trim().is_empty() {
            cur_logits.push(line.trim().parse().expect("a logit"));
        }
    }
    if let Some(toks) = cur_tokens {
        out.push((toks, cur_logits));
    }
    out
}

#[test]
fn synthetic_qwen4exp_cpu_matches_llama_cpp_across_prompt_lengths() {
    let sections = read_oracle_sections(ORACLE_FIXTURE);
    assert_eq!(sections.len(), PROMPT_LENS.len());
    let tmp = TempGguf::write("q4e-oracle", &qwen4exp_model(DT_RANK_3X, DType::F32, false));
    let loaded = load(&tmp, "f32").expect("synthetic qwen4exp load");
    for (&len, (tokens, want)) in PROMPT_LENS.iter().zip(&sections) {
        assert_eq!(tokens.as_slice(), &PROMPT[..len], "fixture prompt mismatch");
        assert_eq!(want.len(), VOCAB, "fixture vocab mismatch");
        let got = loaded.prefill_logits_cpu(tokens).expect("cpu prefill");
        let err = max_abs_diff(want, &got);
        println!("synthetic qwen4exp len={len} cpu-vs-llama.cpp max |logit diff| {err:e}");
        assert!(
            err < ORACLE_MAX_ABS,
            "infr CPU misses llama.cpp by {err} at len={len}"
        );
    }
}

#[test]
fn synthetic_qwen4exp_merged_and_split_give_identical_cpu_logits() {
    let split = cpu_logits(
        "q4e-split",
        &qwen4exp_model(DT_RANK_3X, DType::Q8_0, false),
        PROMPT,
    );
    let merged = cpu_logits(
        "q4e-merged",
        &qwen4exp_model(DT_RANK_3X, DType::Q8_0, true),
        PROMPT,
    );
    let err = max_abs_diff(&split, &merged);
    assert!(
        err == 0.0,
        "merged and split qwen4exp models differ by {err}"
    );
}

#[test]
fn synthetic_qwen4exp_cpu_rows_give_the_same_bits_in_any_chunks() {
    let tmp = TempGguf::write("q4e-rows", &qwen4exp_model(DT_RANK_2X, DType::Q8_0, true));
    let load_fn = |cfg| {
        infr_llama::SeamModel::load_with(tmp.path(), None, cfg).expect("synthetic qwen4exp load")
    };
    let prompt: Vec<u32> = (0..24).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
    row_identity::assert_row_count_identity(
        "synthetic qwen4exp",
        &load_fn,
        &infr_llama::EngineConfig::default(),
        &prompt,
        4,
        &[12, 7, 3, 1],
    );
}

#[test]
fn synthetic_qwen4exp_planted_changes_move_logits() {
    let base = cpu_logits(
        "q4e-planted-base",
        &qwen4exp_model(DT_RANK_3X, DType::F32, false),
        PROMPT,
    );

    // Flipping / scaling hyper-connection mixer weights, GDN z-gate, attention gate, and
    // shared-expert gate must each move the logits well past noise.
    for (label, suffix) in [
        ("hc_attn_inject", "blk.0.hc_attn_inject.weight"),
        ("hc_ffn_down", "blk.1.hc_ffn_down.weight"),
        ("output_hc_up", "output_hc_up.weight"),
        ("gdn_gate", "blk.0.attn_gate.weight"),
        ("shexp_gate", "blk.2.ffn_gate_inp_shexp.weight"),
    ] {
        let mut altered = qwen4exp_model(DT_RANK_3X, DType::F32, false);
        let t = altered
            .tensors
            .iter_mut()
            .find(|t| t.name == suffix)
            .unwrap_or_else(|| panic!("missing {suffix}"));
        let bytes = t.bytes();
        let vals: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| -f32::from_le_bytes(c))
            .collect();
        t.fill = Fill::Exact(vals);
        let got = cpu_logits("q4e-planted", &altered, PROMPT);
        let moved = max_abs_diff(&base, &got);
        println!("synthetic qwen4exp planted {label}: max |Δ| {moved:e}");
        assert!(
            moved > 1.0e-2,
            "planted change to {label} moved logits by only {moved}"
        );
    }

    // Flipping the GDN decay sign (`ssm_a`) or perturbing the gated attention query gate moves
    // logits significantly too.
    let mut altered_attn = qwen4exp_model(DT_RANK_3X, DType::F32, false);
    let q_t = altered_attn
        .tensors
        .iter_mut()
        .find(|t| t.name == "blk.3.attn_q.weight")
        .expect("blk.3.attn_q.weight");
    let q_bytes = q_t.bytes();
    let mut q_vals: Vec<f32> = q_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    // Negate only the interleaved gate half of head 0.
    for v in &mut q_vals[HD * NE..2 * HD * NE] {
        *v = -*v;
    }
    q_t.fill = Fill::Exact(q_vals);
    let moved_attn = max_abs_diff(
        &base,
        &cpu_logits("q4e-planted-attn-gate", &altered_attn, PROMPT),
    );
    assert!(
        moved_attn > 1.0e-2,
        "planted change to attention gate moved logits by only {moved_attn}"
    );
}

#[test]
fn synthetic_qwen4exp_skips_inline_mtp_and_lifts_cpu_context_cap() {
    let base_model = qwen4exp_model(DT_RANK_3X, DType::F32, false);
    let base = cpu_logits("q4e-mtp-base", &base_model, PROMPT);

    let mut with_mtp = qwen4exp_model(DT_RANK_3X, DType::F32, false);
    with_mtp
        .meta
        .push((mk("nextn_predict_layers"), Meta::U32(1)));
    with_mtp
        .meta
        .retain(|(k, _)| k != &mk("attention.compress_ratios") && k != &mk("block_count"));
    with_mtp
        .meta
        .push((mk("block_count"), Meta::U32((N_LAYER + 1) as u32)));
    with_mtp.meta.push((
        mk("attention.compress_ratios"),
        Meta::I32Arr(vec![0, 0, 0, KPOOL as i32, 0, 0, 0, KPOOL as i32, 0]),
    ));
    for (role, shape) in [
        ("hc_attn_norm.weight", vec![NE, HC_MULT]),
        ("hc_attn_down.weight", vec![HC_MULT * NE, HC_LOW_RANK]),
        ("hc_attn_up.weight", vec![HC_LOW_RANK, HC_MULT * NE]),
        ("hc_attn_inject.weight", vec![HC_MULT * NE, HC_MULT]),
        ("hc_ffn_norm.weight", vec![NE, HC_MULT]),
        ("hc_ffn_down.weight", vec![HC_MULT * NE, HC_LOW_RANK]),
        ("hc_ffn_up.weight", vec![HC_LOW_RANK, HC_MULT * NE]),
        ("hc_ffn_inject.weight", vec![HC_MULT * NE, HC_MULT]),
        ("attn_q.weight", vec![NE, 2 * N_HEAD * HD]),
        ("attn_k.weight", vec![NE, N_KV * HD]),
        ("attn_v.weight", vec![NE, N_KV * HD]),
        ("attn_output.weight", vec![N_HEAD * HD, NE]),
        ("attn_q_norm.weight", vec![HD]),
        ("attn_k_norm.weight", vec![HD]),
        ("indexer.q_proj.weight", vec![NE, IX_HEAD * IX_DIM]),
        ("indexer.k_proj.weight", vec![NE, IX_DIM]),
        ("indexer.q_norm.weight", vec![IX_DIM]),
        ("indexer.k_norm.weight", vec![IX_DIM]),
        ("ffn_gate_inp.weight", vec![NE, N_EXPERT]),
        ("ffn_gate_exps.weight", vec![NE, N_FF_EXP, N_EXPERT]),
        ("ffn_up_exps.weight", vec![NE, N_FF_EXP, N_EXPERT]),
        ("ffn_down_exps.weight", vec![N_FF_EXP, NE, N_EXPERT]),
        ("ffn_gate_inp_shexp.weight", vec![NE]),
        ("ffn_gate_shexp.weight", vec![NE, SHEXP_FF]),
        ("ffn_up_shexp.weight", vec![NE, SHEXP_FF]),
        ("ffn_down_shexp.weight", vec![SHEXP_FF, NE]),
        ("nextn.eh_proj.weight", vec![2 * NE, NE]),
        ("nextn.enorm.weight", vec![NE]),
        ("nextn.hnorm.weight", vec![NE, HC_MULT]),
        ("nextn.hc_head_norm.weight", vec![NE, HC_MULT]),
        ("nextn.hc_head_down.weight", vec![HC_MULT * NE, HC_LOW_RANK]),
        ("nextn.hc_head_up.weight", vec![HC_LOW_RANK, HC_MULT * NE]),
    ] {
        with_mtp.tensors.push(TensorSpec::new(
            format!("blk.{N_LAYER}.{role}"),
            shape,
            Fill::Rand(0.1),
        ));
    }
    let mtp_logits = cpu_logits("q4e-with-mtp", &with_mtp, PROMPT);
    assert_eq!(
        max_abs_diff(&base, &mtp_logits),
        0.0,
        "inline MTP block changed main-layer logits"
    );

    // Metal still refuses qwen4exp cleanly, while CPU has no 2051-token cap.
    let mut long_model = qwen4exp_model(DT_RANK_3X, DType::F32, false);
    for (k, v) in &mut long_model.meta {
        if k == &mk("context_length") {
            *v = Meta::U32(4096);
        }
    }
    let tmp = TempGguf::write("q4e-refusals", &long_model);
    let seam = load(&tmp, "f32").expect("load");
    assert_eq!(seam.config().faithful_ctx_limit(), None);
    let metal_err = seam
        .forced_logits(
            infr_llama::seam::ForcedOn::Metal,
            |_| {},
            PROMPT,
            0,
            infr_llama::seam::PrefillHead::All,
            None,
            |_, _| 0,
        )
        .expect_err("Metal must refuse qwen4exp")
        .to_string();
    assert!(
        metal_err.contains("not yet implemented")
            || metal_err.contains("the Metal backend is not available in this build"),
        "{metal_err}"
    );

    // CPU accepts and executes contexts above 2051 tokens cleanly.
    let mut long_prompt = Vec::with_capacity(2056);
    for i in 0..2056 {
        long_prompt.push(QSA_PROMPT[i % QSA_PROMPT.len()]);
    }
    let logits = seam
        .prefill_logits_cpu(&long_prompt)
        .expect("CPU executes qwen4exp past 2051 tokens");
    assert_eq!(logits.len(), VOCAB);
    assert!(logits.iter().all(|v| v.is_finite()));
}

#[test]
fn synthetic_qwen4exp_qsa_cpu_matches_llama_cpp_across_block_drops_and_tails() {
    let sections = read_oracle_sections(QSA_ORACLE_FIXTURE);
    assert_eq!(sections.len(), QSA_PROMPT_LENS.len());
    let tmp = TempGguf::write(
        "q4e-qsa-oracle",
        &qwen4exp_qsa_model(DT_RANK_3X, DType::F32, false),
    );
    let loaded = load(&tmp, "f32").expect("synthetic qwen4exp QSA load");
    for (&len, (tokens, want)) in QSA_PROMPT_LENS.iter().zip(&sections) {
        assert_eq!(
            tokens.as_slice(),
            &QSA_PROMPT[..len],
            "QSA fixture prompt mismatch"
        );
        assert_eq!(want.len(), VOCAB, "QSA fixture vocab mismatch");
        let got = loaded.prefill_logits_cpu(tokens).expect("cpu prefill");
        let err = max_abs_diff(want, &got);
        println!("synthetic qwen4exp QSA len={len} cpu-vs-llama.cpp max |logit diff| {err:e}");
        assert!(
            err < ORACLE_MAX_ABS,
            "infr CPU QSA misses llama.cpp by {err} at len={len}"
        );
    }
}

#[test]
fn synthetic_qwen4exp_qsa_cpu_rows_give_the_same_bits_in_any_chunks() {
    let tmp = TempGguf::write(
        "q4e-qsa-rows",
        &qwen4exp_qsa_model(DT_RANK_2X, DType::Q8_0, true),
    );
    let load_fn = |cfg| {
        infr_llama::SeamModel::load_with(tmp.path(), None, cfg)
            .expect("synthetic qwen4exp QSA load")
    };
    let prompt: Vec<u32> = (0..40).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
    row_identity::assert_row_count_identity(
        "synthetic qwen4exp QSA",
        &load_fn,
        &infr_llama::EngineConfig::default(),
        &prompt,
        6,
        &[13, 7, 5, 3, 1],
    );
}

#[test]
fn synthetic_qwen4exp_qsa_planted_indexer_changes_move_logits() {
    let prompt = &QSA_PROMPT[..44];
    let base = cpu_logits(
        "q4e-qsa-planted-base",
        &qwen4exp_qsa_model(DT_RANK_3X, DType::F32, false),
        prompt,
    );

    for (label, name) in [
        ("blk.3.indexer.q_proj", "blk.3.indexer.q_proj.weight"),
        ("blk.3.indexer.k_proj", "blk.3.indexer.k_proj.weight"),
        ("blk.3.indexer.q_norm", "blk.3.indexer.q_norm.weight"),
        ("blk.3.indexer.k_norm", "blk.3.indexer.k_norm.weight"),
        ("blk.7.indexer.q_proj", "blk.7.indexer.q_proj.weight"),
        ("blk.7.indexer.k_proj", "blk.7.indexer.k_proj.weight"),
    ] {
        let mut altered = qwen4exp_qsa_model(DT_RANK_3X, DType::F32, false);
        let t = altered
            .tensors
            .iter_mut()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("missing {name}"));
        let bytes = t.bytes();
        let vals: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let v = f32::from_le_bytes(c);
                if name.ends_with("_norm.weight") {
                    v * (0.2 + (i % 5) as f32)
                } else {
                    -v
                }
            })
            .collect();
        t.fill = Fill::Exact(vals);
        let got = cpu_logits("q4e-qsa-planted", &altered, prompt);
        let moved = max_abs_diff(&base, &got);
        println!("synthetic qwen4exp QSA planted {label}: max |Δ| {moved:e}");
        assert!(
            moved > 1.0e-3,
            "planted change to {label} moved logits by only {moved}"
        );
    }
}

#[test]
#[ignore = "recomputes the llama.cpp QSA fixture: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn synthetic_qwen4exp_qsa_regenerate_llama_cpp_fixture() {
    let Ok(exe) = std::env::var("INFR_LLAMA_DEBUG") else {
        infr_testkit::note_skip(&"INFR_LLAMA_DEBUG not set");
        return;
    };
    let tmp = TempGguf::write(
        "q4e-qsa-oracle",
        &qwen4exp_qsa_model(DT_RANK_3X, DType::F32, false),
    );
    let version = llama_cpp_version(&exe);
    let str_args = [
        "--cache-type-k",
        "f32",
        "--cache-type-v",
        "f32",
        "--flash-attn",
        "off",
        "--device",
        "none",
    ];
    let args = str_args.map(std::ffi::OsStr::new);
    let mut text = format!(
        "# llama.cpp logits for the synthetic qwen4exp QSA of synthetic_qwen4exp.rs at prompt\n\
         # lengths {:?} (prefixes of QSA_PROMPT, top_k={QSA_TOP_K}, kpool={KPOOL}), one per vocabulary id.\n\
         # llama.cpp {version}\n\
         # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \
         -p infr-llama --test synthetic_qwen4exp -- --ignored \
         synthetic_qwen4exp_qsa_regenerate_llama_cpp_fixture\n\
         # which runs: llama-debug -m <synthetic gguf> -p <prompt as text> --save-logits \
         --logits-output-dir <dir> {}\n",
        QSA_PROMPT_LENS,
        str_args.join(" "),
    );
    for &len in QSA_PROMPT_LENS {
        let prompt_slice = &QSA_PROMPT[..len];
        let prompt_str: String = prompt_slice.iter().map(|&id| token_text(id)).collect();
        let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &prompt_str, &args);
        assert_eq!(
            tokens.as_slice(),
            prompt_slice,
            "llama.cpp tokenized QSA prompt len={len} differently"
        );
        assert_eq!(logits.len(), VOCAB, "llama.cpp returned another vocabulary");
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "non-finite llama.cpp logits at len={len}"
        );
        let ids: Vec<String> = tokens.iter().map(u32::to_string).collect();
        let _ = writeln!(text, "# len: {len}");
        let _ = writeln!(text, "# tokens: {}", ids.join(" "));
        for v in &logits {
            let _ = writeln!(text, "{v}");
        }
    }
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(QSA_ORACLE_FIXTURE);
    if let Some(written) = write_or_compare_fixture(&path, &text) {
        println!("wrote {}", written.display());
    }
    println!("{version}");
}

#[test]
#[ignore = "recomputes the llama.cpp fixture: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn synthetic_qwen4exp_regenerate_llama_cpp_fixture() {
    let Ok(exe) = std::env::var("INFR_LLAMA_DEBUG") else {
        infr_testkit::note_skip(&"INFR_LLAMA_DEBUG not set");
        return;
    };
    let tmp = TempGguf::write("q4e-oracle", &qwen4exp_model(DT_RANK_3X, DType::F32, false));
    let version = llama_cpp_version(&exe);
    let str_args = [
        "--cache-type-k",
        "f32",
        "--cache-type-v",
        "f32",
        "--flash-attn",
        "off",
        "--device",
        "none",
    ];
    let args = str_args.map(std::ffi::OsStr::new);
    let mut text = format!(
        "# llama.cpp logits for the synthetic qwen4exp of synthetic_qwen4exp.rs at prompt\n\
         # lengths {:?} (prefixes of PROMPT), one per vocabulary id.\n\
         # llama.cpp {version}\n\
         # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \
         -p infr-llama --test synthetic_qwen4exp -- --ignored \
         synthetic_qwen4exp_regenerate_llama_cpp_fixture\n\
         # which runs: llama-debug -m <synthetic gguf> -p <prompt as text> --save-logits \
         --logits-output-dir <dir> {}\n",
        PROMPT_LENS,
        str_args.join(" "),
    );
    for &len in PROMPT_LENS {
        let prompt_slice = &PROMPT[..len];
        let prompt_str: String = prompt_slice.iter().map(|&id| token_text(id)).collect();
        let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &prompt_str, &args);
        assert_eq!(
            tokens.as_slice(),
            prompt_slice,
            "llama.cpp tokenized prompt len={len} differently"
        );
        assert_eq!(logits.len(), VOCAB, "llama.cpp returned another vocabulary");
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "non-finite llama.cpp logits at len={len}"
        );
        let ids: Vec<String> = tokens.iter().map(u32::to_string).collect();
        let _ = writeln!(text, "# len: {len}");
        let _ = writeln!(text, "# tokens: {}", ids.join(" "));
        for v in &logits {
            let _ = writeln!(text, "{v}");
        }
    }
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(ORACLE_FIXTURE);
    if let Some(written) = write_or_compare_fixture(&path, &text) {
        println!("wrote {}", written.display());
    }
    println!("{version}");
}

#[test]
fn synthetic_qwen4exp_ple_cpu_matches_llama_cpp_across_eos_and_lengths() {
    let sections = read_oracle_sections(PLE_ORACLE_FIXTURE);
    assert_eq!(sections.len(), PLE_PROMPT_LENS.len());
    let tmp = TempGguf::write(
        "q4e-ple-oracle",
        &qwen4exp_ple_model(DT_RANK_3X, DType::F32, DType::F32, Some(PLE_SCALE), false),
    );
    let loaded = load(&tmp, "f32").expect("synthetic qwen4exp PLE load");
    for (&len, (tokens, want)) in PLE_PROMPT_LENS.iter().zip(&sections) {
        assert_eq!(
            tokens.as_slice(),
            &PLE_PROMPT[..len],
            "PLE fixture prompt mismatch"
        );
        assert_eq!(want.len(), VOCAB, "PLE fixture vocab mismatch");
        let got = loaded.prefill_logits_cpu(tokens).expect("cpu prefill");
        let err = max_abs_diff(want, &got);
        println!("synthetic qwen4exp PLE len={len} cpu-vs-llama.cpp max |logit diff| {err:e}");
        assert!(
            err < ORACLE_MAX_ABS,
            "infr CPU PLE misses llama.cpp by {err} at len={len}"
        );
    }
}

#[test]
fn synthetic_qwen4exp_ple_merged_and_split_give_identical_cpu_logits() {
    let split = cpu_logits(
        "q4e-ple-split",
        &qwen4exp_ple_model(DT_RANK_3X, DType::Q8_0, DType::Iq4Nl, None, false),
        PLE_PROMPT,
    );
    let merged = cpu_logits(
        "q4e-ple-merged",
        &qwen4exp_ple_model(DT_RANK_3X, DType::Q8_0, DType::Iq4Nl, None, true),
        PLE_PROMPT,
    );
    let err = max_abs_diff(&split, &merged);
    assert!(
        err == 0.0,
        "merged and split qwen4exp PLE models differ by {err}"
    );
}

#[test]
fn synthetic_qwen4exp_ple_cpu_rows_give_the_same_bits_in_any_chunks() {
    let tmp = TempGguf::write(
        "q4e-ple-rows",
        &qwen4exp_ple_model(DT_RANK_2X, DType::Q8_0, DType::Iq4Nl, Some(PLE_SCALE), true),
    );
    let load_fn = |cfg| {
        infr_llama::SeamModel::load_with(tmp.path(), None, cfg).expect("synthetic qwen4exp load")
    };
    let prompt: Vec<u32> = (0..24)
        .map(|i| {
            if i == 7 || i == 15 {
                PLE_EOS_TOKEN_ID
            } else {
                ((i * 11 + 5) % (VOCAB - 3) + 3) as u32
            }
        })
        .collect();
    row_identity::assert_row_count_identity(
        "synthetic qwen4exp PLE",
        &load_fn,
        &infr_llama::EngineConfig::default(),
        &prompt,
        4,
        &[12, 7, 3, 1],
    );
}

#[test]
fn synthetic_qwen4exp_ple_planted_changes_move_logits() {
    let base = cpu_logits(
        "q4e-ple-planted-base",
        &qwen4exp_ple_model(DT_RANK_3X, DType::F32, DType::F32, Some(PLE_SCALE), false),
        PLE_PROMPT,
    );

    for (label, name) in [
        ("per_layer_token_embd", "per_layer_token_embd.weight"),
        ("per_layer_token_embd.scale", "per_layer_token_embd.scale"),
        ("ple_key", "blk.1.ple_key.weight"),
        ("ple_value", "blk.1.ple_value.weight"),
        ("ple_norm_key", "blk.1.ple_norm_key.weight"),
        ("ple_norm_query", "blk.1.ple_norm_query.weight"),
        ("ple_norm_conv", "blk.1.ple_norm_conv.weight"),
        ("ple_conv1d", "blk.1.ple_conv1d.weight"),
    ] {
        let mut altered =
            qwen4exp_ple_model(DT_RANK_3X, DType::F32, DType::F32, Some(PLE_SCALE), false);
        let t = altered
            .tensors
            .iter_mut()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("missing {name}"));
        let bytes = t.bytes();
        let vals: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| -f32::from_le_bytes(c))
            .collect();
        t.fill = Fill::Exact(vals);
        let got = cpu_logits("q4e-ple-planted", &altered, PLE_PROMPT);
        let moved = max_abs_diff(&base, &got);
        println!("synthetic qwen4exp PLE planted {label}: max |Δ| {moved:e}");
        assert!(
            moved > 1.0e-2,
            "planted change to {label} moved logits by only {moved}"
        );
    }

    // Changing `ple.eos_token_id` so the prompt's internal EOS tokens stop resetting the
    // n-gram window moves the logits cleanly.
    let mut no_eos_reset =
        qwen4exp_ple_model(DT_RANK_3X, DType::F32, DType::F32, Some(PLE_SCALE), false);
    no_eos_reset
        .meta
        .retain(|(k, _)| k != &mk("ple.eos_token_id"));
    no_eos_reset
        .meta
        .push((mk("ple.eos_token_id"), Meta::U32(63)));
    let moved_eos = max_abs_diff(
        &base,
        &cpu_logits("q4e-ple-planted-eos", &no_eos_reset, PLE_PROMPT),
    );
    println!("synthetic qwen4exp PLE planted eos_token_id: max |Δ| {moved_eos:e}");
    assert!(
        moved_eos > 1.0e-2,
        "planted change to ple.eos_token_id moved logits by only {moved_eos}"
    );
}

#[test]
#[ignore = "recomputes the llama.cpp PLE fixture: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn synthetic_qwen4exp_ple_regenerate_llama_cpp_fixture() {
    let Ok(exe) = std::env::var("INFR_LLAMA_DEBUG") else {
        infr_testkit::note_skip(&"INFR_LLAMA_DEBUG not set");
        return;
    };
    let tmp = TempGguf::write(
        "q4e-ple-oracle",
        &qwen4exp_ple_model(DT_RANK_3X, DType::F32, DType::F32, Some(PLE_SCALE), false),
    );
    let version = llama_cpp_version(&exe);
    let str_args = [
        "--cache-type-k",
        "f32",
        "--cache-type-v",
        "f32",
        "--flash-attn",
        "off",
        "--device",
        "none",
    ];
    let args = str_args.map(std::ffi::OsStr::new);
    let mut text = format!(
        "# llama.cpp logits for the synthetic qwen4exp WITH PLE of synthetic_qwen4exp.rs at\n\
         # prompt lengths {:?} (prefixes of PLE_PROMPT, crossing ple_eos_token_id={PLE_EOS_TOKEN_ID}),\n\
         # one per vocabulary id.\n\
         # llama.cpp {version}\n\
         # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \
         -p infr-llama --test synthetic_qwen4exp -- --ignored \
         synthetic_qwen4exp_ple_regenerate_llama_cpp_fixture\n\
         # which runs: llama-debug -m <synthetic gguf> -p <prompt as text> --save-logits \
         --logits-output-dir <dir> {}\n",
        PLE_PROMPT_LENS,
        str_args.join(" "),
    );
    for &len in PLE_PROMPT_LENS {
        let prompt_slice = &PLE_PROMPT[..len];
        let prompt_str: String = prompt_slice.iter().map(|&id| token_text(id)).collect();
        let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &prompt_str, &args);
        assert_eq!(
            tokens.as_slice(),
            prompt_slice,
            "llama.cpp tokenized PLE prompt len={len} differently"
        );
        assert_eq!(logits.len(), VOCAB, "llama.cpp returned another vocabulary");
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "non-finite llama.cpp logits at len={len}"
        );
        let ids: Vec<String> = tokens.iter().map(u32::to_string).collect();
        let _ = writeln!(text, "# len: {len}");
        let _ = writeln!(text, "# tokens: {}", ids.join(" "));
        for v in &logits {
            let _ = writeln!(text, "{v}");
        }
    }
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(PLE_ORACLE_FIXTURE);
    if let Some(written) = write_or_compare_fixture(&path, &text) {
        println!("wrote {}", written.display());
    }
    println!("{version}");
}

#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn synthetic_qwen4exp_vulkan_matches_cpu() {
    let Some(_) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let prof_ops = infr_testkit::env_config().prof.ops;
    if prof_ops {
        infr_prof_rt::arm_device_report();
    }

    let argmax = |_: usize, row: &[f32]| -> u32 {
        (0..row.len())
            .max_by(|&a, &b| row[a].total_cmp(&row[b]))
            .expect("a logit row") as u32
    };

    // Exercise QSA prefill across block drops and incomplete tails without forced routing.
    let qsa_tmp = TempGguf::write(
        "q4e-vk-qsa-lens",
        &qwen4exp_qsa_model(DT_RANK_3X, DType::F32, false),
    );
    let mut qsa_cfg = kv_config("f16");
    qsa_cfg.kernels.cpu.reference = true;
    qsa_cfg.prof.ops = prof_ops;
    let qsa_loaded =
        infr_llama::SeamModel::load_with(qsa_tmp.path(), None, std::sync::Arc::new(qsa_cfg))
            .expect("synthetic qwen4exp QSA load");
    for &len in QSA_PROMPT_LENS {
        let slice = &QSA_PROMPT[..len];
        let want = qsa_loaded.prefill_logits_cpu(slice).expect("cpu prefill");
        let got = qsa_loaded
            .prefill_logits_vulkan(slice)
            .expect("vulkan prefill");
        let err = max_abs_diff(&want, &got);
        println!("synthetic qwen4exp QSA len={len} vulkan-vs-cpu max |logit diff| {err:e}");
        assert!(
            err < 2.0e-3,
            "synthetic qwen4exp QSA len={len} Vulkan misses CPU by {err:e}"
        );
    }

    for (label, model, prompt, n_steps, limit, q8_act_limit) in [
        (
            "main-f32",
            qwen4exp_model(DT_RANK_3X, DType::F32, false),
            PROMPT,
            4usize,
            2.0e-3f32,
            None,
        ),
        (
            "main-q8-merged",
            qwen4exp_model(DT_RANK_2X, DType::Q8_0, true),
            PROMPT,
            4,
            2.0e-2,
            Some(0.25f32),
        ),
        (
            "qsa-f32-len44",
            qwen4exp_qsa_model(DT_RANK_3X, DType::F32, false),
            &QSA_PROMPT[..44],
            6,
            2.0e-3,
            None,
        ),
        (
            "qsa-q8-len47",
            qwen4exp_qsa_model(DT_RANK_2X, DType::Q8_0, true),
            &QSA_PROMPT[..47],
            6,
            2.0e-2,
            Some(0.25),
        ),
        (
            "ple-f32",
            qwen4exp_ple_model(DT_RANK_3X, DType::F32, DType::F32, Some(PLE_SCALE), false),
            PLE_PROMPT,
            4,
            2.0e-3,
            None,
        ),
        (
            "ple-q8-iq4nl",
            qwen4exp_ple_model(DT_RANK_2X, DType::Q8_0, DType::Iq4Nl, Some(PLE_SCALE), true),
            PLE_PROMPT,
            4,
            2.0e-2,
            Some(0.25),
        ),
    ] {
        let tmp = TempGguf::write(&format!("q4e-vk-{label}"), &model);
        let loaded = load(&tmp, "f16").expect("synthetic qwen4exp load");
        let cpu_forced = loaded
            .forced_logits(
                infr_llama::seam::ForcedOn::CpuReference,
                |_| {},
                prompt,
                n_steps,
                infr_llama::seam::PrefillHead::All,
                None,
                argmax,
            )
            .unwrap_or_else(|e| panic!("cpu forced_logits ({label}): {e}"));
        let vk_forced = loaded
            .forced_logits(
                infr_llama::seam::ForcedOn::Vulkan,
                |c| {
                    c.prof.ops = prof_ops;
                    // `D_STATE = 8` is narrower than `chunked_split`'s 16-wide coopmat step, so
                    // batched Q8 prefill routes through monolithic `deltanet_chunked`.
                    c.kernels
                        .vulkan
                        .tune
                        .pin("deltanet.prefill_mode", "chunked");
                },
                prompt,
                n_steps,
                infr_llama::seam::PrefillHead::All,
                cpu_forced.routing.as_ref(),
                argmax,
            )
            .unwrap_or_else(|e| panic!("vulkan forced_logits ({label}): {e}"));
        let err = max_abs_diff(&cpu_forced.logits, &vk_forced.logits);
        let active_limit = q8_act_limit.unwrap_or(limit);
        println!(
            "synthetic qwen4exp {label} (prompt={}, steps={n_steps}) vulkan-vs-cpu max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < active_limit,
            "synthetic qwen4exp {label} Vulkan misses CPU by {err:e} (limit {active_limit:e})"
        );
        if q8_act_limit.is_some() {
            // `Fill::Quant(Q8_0)` expert weights drive int8 `Q8_1` activation quantization in
            // `batched_ffn`; disabling `moe.int8_experts` verifies the Q8_0 weights against CPU
            // f32 activations within `limit`.
            let vk_f32_act = loaded
                .forced_logits(
                    infr_llama::seam::ForcedOn::Vulkan,
                    |c| {
                        c.prof.ops = prof_ops;
                        c.kernels
                            .vulkan
                            .tune
                            .pin("deltanet.prefill_mode", "chunked");
                        c.kernels.vulkan.tune.pin("moe.int8_experts", "false");
                    },
                    prompt,
                    n_steps,
                    infr_llama::seam::PrefillHead::All,
                    cpu_forced.routing.as_ref(),
                    argmax,
                )
                .unwrap_or_else(|e| panic!("vulkan forced_logits ({label} f32-act): {e}"));
            let f32_act_err = max_abs_diff(&cpu_forced.logits, &vk_f32_act.logits);
            println!(
                "synthetic qwen4exp {label} (f32-act) vulkan-vs-cpu max |logit diff| {f32_act_err:e}"
            );
            assert!(
                f32_act_err < limit,
                "synthetic qwen4exp {label} f32-act Vulkan misses CPU by {f32_act_err:e} (limit {limit:e})"
            );
        }
    }
}

/// CPU host paging (`paging.dram`) on a `qwen4exp` model with PLE pages the expert banks per
/// expert while keeping `per_layer_token_embd.weight` off the pager, and yields bit-identical
/// logits and generated token ids against mapped resident execution.
#[test]
fn synthetic_qwen4exp_ple_cpu_paged_experts_match_resident() {
    const PAGED_EXPERT: usize = 64;
    const PAGED_FF_EXP: usize = 64;
    const LARGE_PLE_ROWS: usize = 16_384;
    const N_GEN: usize = 4;

    let mut model = qwen4exp_ple_model(DT_RANK_2X, DType::F32, DType::F32, Some(PLE_SCALE), false);
    for (k, v) in &mut model.meta {
        if k == &mk("expert_count") {
            *v = Meta::U32(PAGED_EXPERT as u32);
        } else if k == &mk("expert_feed_forward_length") {
            *v = Meta::U32(PAGED_FF_EXP as u32);
        }
    }
    for t in &mut model.tensors {
        if t.name.ends_with("ffn_gate_inp.weight") {
            t.shape = vec![NE, PAGED_EXPERT];
        } else if t.name.ends_with("ffn_gate_exps.weight") || t.name.ends_with("ffn_up_exps.weight")
        {
            t.shape = vec![NE, PAGED_FF_EXP, PAGED_EXPERT];
        } else if t.name.ends_with("ffn_down_exps.weight") {
            t.shape = vec![PAGED_FF_EXP, NE, PAGED_EXPERT];
        } else if t.name == "per_layer_token_embd.weight" {
            t.shape = vec![PLE_DIM, LARGE_PLE_ROWS];
        }
    }

    let tmp = TempGguf::write("q4e-ple-cpu-paged", &model);
    let trace = std::env::temp_dir().join(format!(
        "infr-q4e-ple-cpu-paged-{}.trace",
        std::process::id()
    ));
    let load_cfg = |edit: &dyn Fn(&mut infr_llama::EngineConfig)| {
        let mut ec = kv_config("f32");
        ec.sampling.temp = 0.0;
        ec.sampling.ignore_eos = true;
        edit(&mut ec);
        infr_llama::SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(ec))
            .expect("synthetic qwen4exp PLE load")
    };

    let resident = load_cfg(&|_| {});
    let paged = load_cfg(&|ec| {
        ec.paging.dram = Some(infr_core::SizeSpec::Bytes(8 << 20));
        ec.paging.trace = Some(trace.clone());
    });

    let want_logits = resident
        .prefill_logits_cpu(PLE_PROMPT)
        .expect("resident cpu prefill");
    let got_logits = paged
        .prefill_logits_cpu(PLE_PROMPT)
        .expect("paged cpu prefill");
    assert_eq!(
        max_abs_diff(&want_logits, &got_logits),
        0.0,
        "CPU paged experts changed qwen4exp PLE prefill logits"
    );

    let want_ids = resident
        .generate_cpu_ids(PLE_PROMPT, N_GEN, |_| {})
        .expect("resident cpu generate");
    let got_ids = paged
        .generate_cpu_ids(PLE_PROMPT, N_GEN, |_| {})
        .expect("paged cpu generate");
    assert_eq!(want_ids.len(), N_GEN);
    assert_eq!(
        got_ids, want_ids,
        "CPU paged experts diverged from resident generation"
    );

    let trace_bytes = std::fs::read(&trace).expect("read cpu pager trace");
    std::fs::remove_file(&trace).expect("remove cpu pager trace");
    let parsed = infr_core::pager::trace::parse(&trace_bytes[..]).expect("parse cpu pager trace");
    assert!(
        parsed
            .pools
            .iter()
            .any(|p| p.label.starts_with("cpu expert")),
        "expected an expert pool in CPU pager trace: {:?}",
        parsed.pools.iter().map(|p| &p.label).collect::<Vec<_>>()
    );
    assert!(
        parsed.pools.iter().all(|p| !p.label.contains("whole")),
        "host-only per_layer_token_embd.weight must not enter CPU weight paging"
    );
}

#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn synthetic_qwen4exp_ple_vulkan_paged_experts_match_resident() {
    let Some(_) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    const N_GEN: usize = 6;
    for (label, model) in [
        (
            "ple-f32-split",
            qwen4exp_ple_model(DT_RANK_3X, DType::F32, DType::F32, Some(PLE_SCALE), false),
        ),
        (
            "ple-q8-iq4nl-merged",
            qwen4exp_ple_model(DT_RANK_2X, DType::Q8_0, DType::Iq4Nl, Some(PLE_SCALE), true),
        ),
    ] {
        let tmp = TempGguf::write(&format!("q4e-vk-paged-{label}"), &model);
        let run = |cache: Option<u64>| {
            let mut cfg = kv_config("f16");
            cfg.sampling.temp = 0.0;
            cfg.sampling.ignore_eos = true;
            cfg.paging.cache = cache.map(infr_core::SizeSpec::Bytes);
            cfg.kernels
                .vulkan
                .tune
                .pin("deltanet.prefill_mode", "chunked");
            let loaded =
                infr_llama::SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(cfg))
                    .expect("synthetic qwen4exp PLE load");
            let mut sess = loaded.vulkan_session(64).expect("vulkan session");
            let ids = loaded
                .generate_vulkan_session_ids(&mut sess, PLE_PROMPT, N_GEN, |_| {})
                .expect("vulkan generate");
            (ids, sess.paged_expert_layers())
        };
        let (resident_ids, resident_paged) = run(None);
        let (paged_ids, paged_layers) = run(Some(1));
        assert_eq!(resident_paged, 0, "{label}: resident reference paged");
        assert_eq!(
            paged_layers, N_LAYER,
            "{label}: expected all {N_LAYER} expert layers paged, got {paged_layers}"
        );
        assert_eq!(resident_ids.len(), N_GEN);
        assert_eq!(
            paged_ids, resident_ids,
            "{label}: Vulkan paged qwen4exp PLE diverged from resident"
        );
    }
}
