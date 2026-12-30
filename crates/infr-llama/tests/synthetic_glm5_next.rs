//! Synthetic-GGUF parity and feature-ablation harness for `glm5-next` (Z.ai GLM-5.3-Flash /
//! GLM-5.4): KDA recurrent layers (`kda.gate_lower_bound`, factored decay/output gates, packed
//! conv1d) interleaved with nope-only absorbed MLA layers with `kpool` pooled-key DSA indexer
//! (`full`/`shared` types, `indexer_compressor_gate`/`ape`, `kpool_select_tail`), Sinkhorn
//! hyper-connections (`hc_attn_*`/`hc_ffn_*` + mean head collapse), leading dense FFN + clamped
//! sigmoid MoE with bias and ungated shared expert (`swiglu_clamp_exp`/`swiglu_clamp_shexp`), and
//! NextN block skip.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_glm5_next --locked
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_glm5_next -- --ignored \
//!     synthetic_glm5_next_regenerate_llama_cpp_fixtures
//! ```

#[path = "support/llama_fixture.rs"]
mod llama_fixture;
#[path = "support/row_identity.rs"]
mod row_identity;

use infr_core::WeightSource;
use infr_core::tensor::DType;
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
use infr_testkit::llama_cpp::{llama_cpp_version, llama_debug_logits, write_or_compare_fixture};
use llama_fixture::{max_abs_diff, token_text};
use std::fmt::Write as _;

const ARCH: &str = "glm5-next";
const N_LAYER: usize = 4;
const N_DENSE_LEAD: usize = 1;
const NE: usize = 64;
const VOCAB: usize = 64;
const N_HEAD: usize = 4;
const N_FF: usize = 96;

// Layer layout: 0 = KDA + dense, 1 = MLA (full kpool) + MoE, 2 = KDA + MoE, 3 = MLA (shared) + MoE.
const KDA_LAYERS: [bool; N_LAYER] = [true, false, true, false];
const INDEXER_TYPES: [u32; N_LAYER] = [0, 1, 0, 0];
const KDA_HEAD_DIM: usize = 16;
const D_INNER: usize = N_HEAD * KDA_HEAD_DIM;
const D_CONV: usize = 4;
const KDA_GATE_LOWER_BOUND: f32 = -0.5;

const Q_LORA_RANK: usize = 24;
const KV_LORA_RANK: usize = 16;
const KEY_LENGTH_MLA: usize = 16;
const VALUE_LENGTH_MLA: usize = 16;

const INDEXER_N_HEAD: usize = 2;
const INDEXER_HEAD_SIZE: usize = 16;
const INDEXER_KPOOL: usize = 4;
const INDEXER_TOP_K: usize = 4;

const HC_MULT: usize = 4;
const HC_MIX_DIM: usize = (2 + HC_MULT) * HC_MULT;
const HC_ITERS: usize = 4;
const HC_EPS: f32 = 1.0e-5;

const N_EXPERT: usize = 6;
const N_USED: usize = 2;
const N_FF_EXP: usize = 32;
const N_SHARED: usize = 1;
const EXPERT_WEIGHTS_SCALE: f32 = 1.5;
const SWIGLU_CLAMP_EXP: f32 = 0.35;
const SWIGLU_CLAMP_SHEXP: f32 = 0.4;
const RMS_EPS: f32 = 1.0e-5;
const NORM_EPS: f32 = 1.0e-5;

const SHORT_PROMPT: &[u32] = &[3];
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61, 14, 29, 44, 7, 52, 19];
const ORACLE_MAX_ABS: f32 = 1.0e-4;
const ORACLE_KV: &str = "f32";

const SHORT_FIXTURE: &str = "tests/fixtures/synthetic_glm5_next_short_llama_cpp.txt";
const LONG_FIXTURE: &str = "tests/fixtures/synthetic_glm5_next_llama_cpp.txt";
const NOTAIL_FIXTURE: &str = "tests/fixtures/synthetic_glm5_next_notail_llama_cpp.txt";

fn mk(k: &str) -> String {
    format!("{ARCH}.{k}")
}

fn varied_gain(n: usize, phase: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.7 + 0.25 * (((i * 7 + phase) % 11) as f32 - 5.0) / 5.0)
        .collect()
}

fn hc_base_values(phase: usize) -> Vec<f32> {
    (0..HC_MIX_DIM)
        .map(|i| 0.15 * (((i * 5 + phase) % 9) as f32 - 4.0) / 4.0)
        .collect()
}

fn glm5_next_model(
    fused_qkv: bool,
    expert_dtype: DType,
    select_tail: bool,
    kda_lower_bound: Option<f32>,
    with_nextn: bool,
) -> SyntheticModel {
    glm5_next_model_with_kda(
        KDA_HEAD_DIM,
        fused_qkv,
        expert_dtype,
        select_tail,
        kda_lower_bound,
        with_nextn,
    )
}

fn glm5_next_model_with_kda(
    kda_head_dim: usize,
    fused_qkv: bool,
    expert_dtype: DType,
    select_tail: bool,
    kda_lower_bound: Option<f32>,
    with_nextn: bool,
) -> SyntheticModel {
    let d_inner = N_HEAD * kda_head_dim;
    let fill_exps = || {
        if expert_dtype == DType::F32 {
            Fill::Rand(0.35)
        } else {
            Fill::Quant(expert_dtype)
        }
    };
    let n_layer_all = N_LAYER + usize::from(with_nextn);
    let mut head_count_kv: Vec<u32> = KDA_LAYERS
        .iter()
        .map(|&is_kda| if is_kda { 0 } else { 1 })
        .collect();
    let indexer_types = INDEXER_TYPES.to_vec();
    if with_nextn {
        head_count_kv.push(1);
    }

    let mut meta = vec![
        ("general.architecture".into(), Meta::Str(ARCH.into())),
        (mk("block_count"), Meta::U32(n_layer_all as u32)),
        (mk("context_length"), Meta::U32(256)),
        (mk("embedding_length"), Meta::U32(NE as u32)),
        (mk("feed_forward_length"), Meta::U32(N_FF as u32)),
        (
            mk("leading_dense_block_count"),
            Meta::U32(N_DENSE_LEAD as u32),
        ),
        (mk("attention.head_count"), Meta::U32(N_HEAD as u32)),
        (mk("attention.head_count_kv"), Meta::U32Arr(head_count_kv)),
        (mk("attention.q_lora_rank"), Meta::U32(Q_LORA_RANK as u32)),
        (mk("attention.kv_lora_rank"), Meta::U32(KV_LORA_RANK as u32)),
        (mk("attention.key_length"), Meta::U32(KEY_LENGTH_MLA as u32)),
        (
            mk("attention.key_length_mla"),
            Meta::U32(KEY_LENGTH_MLA as u32),
        ),
        (
            mk("attention.value_length_mla"),
            Meta::U32(VALUE_LENGTH_MLA as u32),
        ),
        (mk("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        (mk("attention.layer_norm_epsilon"), Meta::F32(NORM_EPS)),
        (mk("rope.dimension_count"), Meta::U32(0)),
        (mk("ssm.conv_kernel"), Meta::U32(D_CONV as u32)),
        (mk("kda.head_dim"), Meta::U32(kda_head_dim as u32)),
        (
            mk("attention.indexer.head_count"),
            Meta::U32(INDEXER_N_HEAD as u32),
        ),
        (
            mk("attention.indexer.key_length"),
            Meta::U32(INDEXER_HEAD_SIZE as u32),
        ),
        (
            mk("attention.indexer.top_k"),
            Meta::U32(INDEXER_TOP_K as u32),
        ),
        (
            mk("attention.indexer.kpool"),
            Meta::U32(INDEXER_KPOOL as u32),
        ),
        (
            mk("attention.indexer.kpool_select_tail"),
            Meta::Bool(select_tail),
        ),
        (mk("attention.indexer.types"), Meta::U32Arr(indexer_types)),
        (mk("hyper_connection.count"), Meta::U32(HC_MULT as u32)),
        (
            mk("hyper_connection.sinkhorn_iterations"),
            Meta::U32(HC_ITERS as u32),
        ),
        (mk("hyper_connection.epsilon"), Meta::F32(HC_EPS)),
        (mk("expert_count"), Meta::U32(N_EXPERT as u32)),
        (mk("expert_used_count"), Meta::U32(N_USED as u32)),
        (
            mk("expert_feed_forward_length"),
            Meta::U32Arr(vec![N_FF_EXP as u32; n_layer_all]),
        ),
        (mk("expert_shared_count"), Meta::U32(N_SHARED as u32)),
        (mk("expert_weights_scale"), Meta::F32(EXPERT_WEIGHTS_SCALE)),
        (mk("expert_weights_norm"), Meta::Bool(true)),
        (mk("expert_gating_func"), Meta::U32(2)),
        (mk("swiglu_clamp_exp"), Meta::F32(SWIGLU_CLAMP_EXP)),
        (mk("swiglu_clamp_shexp"), Meta::F32(SWIGLU_CLAMP_SHEXP)),
        ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Meta::Str("glm5".into())),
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
    if let Some(lb) = kda_lower_bound {
        meta.push((mk("kda.gate_lower_bound"), Meta::F32(lb)));
    }
    if with_nextn {
        meta.push((mk("nextn_predict_layers"), Meta::U32(1)));
    }

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.55)),
        TensorSpec::new(
            "output_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, 17)),
        ),
        TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.35)),
    ];

    for (l, &is_kda) in KDA_LAYERS.iter().enumerate() {
        let p = |n: &str| format!("blk.{l}.{n}");
        tensors.push(TensorSpec::new(
            p("attn_norm.weight"),
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 3 + 1)),
        ));
        tensors.push(TensorSpec::new(
            p("hc_attn_fn.weight"),
            vec![HC_MULT * NE, HC_MIX_DIM],
            Fill::Rand(0.2),
        ));
        tensors.push(TensorSpec::new(
            p("hc_attn_base.weight"),
            vec![HC_MIX_DIM],
            Fill::Exact(hc_base_values(l * 2)),
        ));
        tensors.push(TensorSpec::new(
            p("hc_attn_scale.weight"),
            vec![3],
            Fill::Exact(vec![0.18, 0.22, 0.26]),
        ));
        tensors.push(TensorSpec::new(
            p("hc_ffn_fn.weight"),
            vec![HC_MULT * NE, HC_MIX_DIM],
            Fill::Rand(0.2),
        ));
        tensors.push(TensorSpec::new(
            p("hc_ffn_base.weight"),
            vec![HC_MIX_DIM],
            Fill::Exact(hc_base_values(l * 2 + 1)),
        ));
        tensors.push(TensorSpec::new(
            p("hc_ffn_scale.weight"),
            vec![3],
            Fill::Exact(vec![0.21, 0.19, 0.24]),
        ));

        if is_kda {
            if fused_qkv {
                tensors.push(TensorSpec::new(
                    p("attn_qkv.weight"),
                    vec![NE, 3 * d_inner],
                    Fill::Rand(0.25),
                ));
            } else {
                for name in ["attn_q.weight", "attn_k.weight", "attn_v.weight"] {
                    tensors.push(TensorSpec::new(
                        p(name),
                        vec![NE, d_inner],
                        Fill::Rand(0.25),
                    ));
                }
            }
            let decays: Vec<f32> = (0..N_HEAD).map(|h| -0.5 - 0.15 * (h as f32)).collect();
            for (name, shape, fill) in [
                (
                    "ssm_conv1d_q.weight",
                    vec![D_CONV, 1, d_inner, 1],
                    Fill::Rand(0.2),
                ),
                (
                    "ssm_conv1d_k.weight",
                    vec![D_CONV, 1, d_inner, 1],
                    Fill::Rand(0.2),
                ),
                (
                    "ssm_conv1d_v.weight",
                    vec![D_CONV, 1, d_inner, 1],
                    Fill::Rand(0.2),
                ),
                ("ssm_f_a.weight", vec![NE, kda_head_dim], Fill::Rand(0.25)),
                (
                    "ssm_f_b.weight",
                    vec![kda_head_dim, d_inner],
                    Fill::Rand(0.25),
                ),
                ("ssm_beta.weight", vec![NE, N_HEAD], Fill::Rand(0.25)),
                ("ssm_a", vec![N_HEAD], Fill::Exact(decays)),
                ("ssm_dt.bias", vec![d_inner], Fill::Rand(0.2)),
                ("ssm_g_a.weight", vec![NE, kda_head_dim], Fill::Rand(0.3)),
                (
                    "ssm_g_b.weight",
                    vec![kda_head_dim, d_inner],
                    Fill::Rand(0.3),
                ),
                (
                    "ssm_norm.weight",
                    vec![kda_head_dim],
                    Fill::Exact(varied_gain(kda_head_dim, l * 3 + 2)),
                ),
                ("attn_output.weight", vec![d_inner, NE], Fill::Rand(0.25)),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, fill));
            }
        } else {
            for (name, shape, fill) in [
                ("attn_q_a.weight", vec![NE, Q_LORA_RANK], Fill::Rand(0.3)),
                (
                    "attn_q_a_norm.weight",
                    vec![Q_LORA_RANK],
                    Fill::Exact(varied_gain(Q_LORA_RANK, l * 5 + 1)),
                ),
                (
                    "attn_q_b.weight",
                    vec![Q_LORA_RANK, N_HEAD * KEY_LENGTH_MLA],
                    Fill::Rand(0.3),
                ),
                (
                    "attn_kv_a_mqa.weight",
                    vec![NE, KV_LORA_RANK],
                    Fill::Rand(0.3),
                ),
                (
                    "attn_kv_a_norm.weight",
                    vec![KV_LORA_RANK],
                    Fill::Exact(varied_gain(KV_LORA_RANK, l * 5 + 3)),
                ),
                (
                    "attn_k_b.weight",
                    vec![KEY_LENGTH_MLA, KV_LORA_RANK, N_HEAD],
                    Fill::Rand(0.25),
                ),
                (
                    "attn_v_b.weight",
                    vec![KV_LORA_RANK, VALUE_LENGTH_MLA, N_HEAD],
                    Fill::Rand(0.25),
                ),
                (
                    "attn_output.weight",
                    vec![N_HEAD * VALUE_LENGTH_MLA, NE],
                    Fill::Rand(0.25),
                ),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, fill));
            }
            if INDEXER_TYPES[l] != 0 {
                for (name, shape, fill) in [
                    (
                        "indexer.k_norm.weight",
                        vec![INDEXER_HEAD_SIZE],
                        Fill::Exact(varied_gain(INDEXER_HEAD_SIZE, l * 7 + 1)),
                    ),
                    (
                        "indexer.k_norm.bias",
                        vec![INDEXER_HEAD_SIZE],
                        Fill::Rand(0.15),
                    ),
                    (
                        "indexer.proj.weight",
                        vec![NE, INDEXER_N_HEAD],
                        Fill::Rand(0.3),
                    ),
                    (
                        "indexer.attn_k.weight",
                        vec![NE, INDEXER_HEAD_SIZE],
                        Fill::Rand(0.3),
                    ),
                    (
                        "indexer.attn_q_b.weight",
                        vec![Q_LORA_RANK, INDEXER_N_HEAD * INDEXER_HEAD_SIZE],
                        Fill::Rand(0.3),
                    ),
                    (
                        "indexer_compressor_gate.weight",
                        vec![NE, INDEXER_HEAD_SIZE],
                        Fill::Rand(0.35),
                    ),
                    (
                        "indexer_compressor_ape.weight",
                        vec![INDEXER_HEAD_SIZE, INDEXER_KPOOL],
                        Fill::Rand(1.5),
                    ),
                ] {
                    tensors.push(TensorSpec::new(p(name), shape, fill));
                }
            }
        }

        tensors.push(TensorSpec::new(
            p("ffn_norm.weight"),
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 5 + 2)),
        ));

        if l < N_DENSE_LEAD {
            for (name, shape) in [
                ("ffn_gate.weight", vec![NE, N_FF]),
                ("ffn_up.weight", vec![NE, N_FF]),
                ("ffn_down.weight", vec![N_FF, NE]),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, Fill::Rand(0.45)));
            }
        } else {
            for (name, shape, fill) in [
                ("ffn_gate_inp.weight", vec![NE, N_EXPERT], Fill::Rand(0.4)),
                (
                    "ffn_gate_exps.weight",
                    vec![NE, N_FF_EXP, N_EXPERT],
                    fill_exps(),
                ),
                (
                    "ffn_up_exps.weight",
                    vec![NE, N_FF_EXP, N_EXPERT],
                    fill_exps(),
                ),
                (
                    "ffn_down_exps.weight",
                    vec![N_FF_EXP, NE, N_EXPERT],
                    fill_exps(),
                ),
                (
                    "ffn_gate_shexp.weight",
                    vec![NE, N_FF_EXP],
                    Fill::Rand(0.45),
                ),
                ("ffn_up_shexp.weight", vec![NE, N_FF_EXP], Fill::Rand(0.45)),
                (
                    "ffn_down_shexp.weight",
                    vec![N_FF_EXP, NE],
                    Fill::Rand(0.35),
                ),
                (
                    "exp_probs_b.bias",
                    vec![N_EXPERT],
                    Fill::Exact((0..N_EXPERT).map(|i| ((i as f32) - 2.5) * 0.08).collect()),
                ),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, fill));
            }
        }
    }

    if with_nextn {
        let nl = N_LAYER;
        let pn = |n: &str| format!("blk.{nl}.{n}");
        for (name, shape, fill) in [
            (
                "nextn.enorm.weight",
                vec![NE],
                Fill::Exact(varied_gain(NE, 9)),
            ),
            (
                "nextn.hnorm.weight",
                vec![NE],
                Fill::Exact(varied_gain(NE, 10)),
            ),
            ("nextn.eh_proj.weight", vec![2 * NE, NE], Fill::Rand(0.2)),
            (
                "attn_norm.weight",
                vec![NE],
                Fill::Exact(varied_gain(NE, 11)),
            ),
            (
                "ffn_norm.weight",
                vec![NE],
                Fill::Exact(varied_gain(NE, 12)),
            ),
        ] {
            tensors.push(TensorSpec::new(pn(name), shape, fill));
        }
    }

    SyntheticModel { meta, tensors }
}

fn fuse_kda_qkv(src: &SyntheticModel) -> SyntheticModel {
    let tmp = TempGguf::write("glm5-next-split-src", src);
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open split glm5-next gguf");
    let f32_vec = |name: &str| -> Vec<f32> {
        let info = g
            .tensors()
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("missing {name}"));
        let bytes = g.tensor_bytes_arc(name).expect("read bytes");
        infr_gguf::dequant::dequant_block(info.dtype, &bytes).expect("dequant")
    };
    let mut tensors = Vec::new();
    for t in &src.tensors {
        if let Some(prefix) = t.name.strip_suffix("attn_q.weight")
            && t.shape == vec![NE, D_INNER]
        {
            let mut qkv = f32_vec(&t.name);
            qkv.extend(f32_vec(&format!("{prefix}attn_k.weight")));
            qkv.extend(f32_vec(&format!("{prefix}attn_v.weight")));
            tensors.push(TensorSpec::new(
                format!("{prefix}attn_qkv.weight"),
                vec![NE, 3 * D_INNER],
                Fill::Exact(qkv),
            ));
        } else if (t.name.ends_with("attn_k.weight") || t.name.ends_with("attn_v.weight"))
            && t.shape == vec![NE, D_INNER]
        {
            continue;
        } else {
            tensors.push(t.clone());
        }
    }
    SyntheticModel {
        meta: src.meta.clone(),
        tensors,
    }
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
    load(&tmp, ORACLE_KV)
        .expect("synthetic glm5-next load")
        .prefill_logits_cpu(prompt)
        .expect("cpu prefill")
}

fn f32_values(t: &TensorSpec) -> Vec<f32> {
    t.bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

#[test]
fn synthetic_glm5_next_cpu_matches_llama_cpp_across_prompt_lengths_and_notail() {
    let model_tail = glm5_next_model(false, DType::F32, true, Some(KDA_GATE_LOWER_BOUND), false);
    let tmp_tail = TempGguf::write("glm5-next-oracle-tail", &model_tail);
    let loaded_tail = load(&tmp_tail, ORACLE_KV).expect("synthetic glm5-next tail load");
    for (prompt, fixture) in [(SHORT_PROMPT, SHORT_FIXTURE), (LONG_PROMPT, LONG_FIXTURE)] {
        let (tokens, want) = llama_fixture::read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "fixture prompt mismatch for {fixture}");
        assert_eq!(want.len(), VOCAB, "fixture vocab mismatch for {fixture}");
        let got = loaded_tail
            .prefill_logits_cpu(&tokens)
            .expect("cpu prefill");
        let err = max_abs_diff(&want, &got);
        println!(
            "synthetic glm5-next select_tail=true len={} cpu-vs-llama.cpp max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "infr CPU misses llama.cpp by {err} at len={}",
            prompt.len()
        );
    }

    let model_notail = glm5_next_model(false, DType::F32, false, Some(KDA_GATE_LOWER_BOUND), false);
    let tmp_notail = TempGguf::write("glm5-next-oracle-notail", &model_notail);
    let loaded_notail = load(&tmp_notail, ORACLE_KV).expect("synthetic glm5-next notail load");
    let (tokens, want) = llama_fixture::read_oracle_fixture(NOTAIL_FIXTURE);
    assert_eq!(
        tokens, LONG_PROMPT,
        "fixture prompt mismatch for {NOTAIL_FIXTURE}"
    );
    assert_eq!(want.len(), VOCAB);
    let got = loaded_notail
        .prefill_logits_cpu(&tokens)
        .expect("cpu prefill");
    let err = max_abs_diff(&want, &got);
    println!(
        "synthetic glm5-next select_tail=false len={} cpu-vs-llama.cpp max |logit diff| {err:e}",
        LONG_PROMPT.len()
    );
    // `select_tail=false` masks every key at positions `< kpool - 1`, where llama.cpp's non-flash
    // softmax divides `0/0` -> NaN, so its oracle runs with `--flash-attn on` (F16 attention
    // intermediates -> 1e-3 precision against F32 CPU).
    assert!(
        err < 1.0e-3,
        "infr CPU misses llama.cpp (select_tail=false) by {err}"
    );
}

#[test]
fn synthetic_glm5_next_skips_nextn_blocks_and_matches_split_or_fused_qkv() {
    let base = glm5_next_model(false, DType::F32, true, Some(KDA_GATE_LOWER_BOUND), false);
    let with_nextn = glm5_next_model(false, DType::F32, true, Some(KDA_GATE_LOWER_BOUND), true);
    let fused = fuse_kda_qkv(&base);

    let want = cpu_logits("glm5-next-split", &base, LONG_PROMPT);
    let got_nextn = cpu_logits("glm5-next-nextn", &with_nextn, LONG_PROMPT);
    let got_fused = cpu_logits("glm5-next-fused", &fused, LONG_PROMPT);

    let err_nextn = max_abs_diff(&want, &got_nextn);
    assert!(
        err_nextn == 0.0,
        "nextn metadata/tensors changed trunk logits by {err_nextn}"
    );
    let err_fused = max_abs_diff(&want, &got_fused);
    println!("synthetic glm5-next fused attn_qkv vs split max |diff| {err_fused:e}");
    assert!(
        err_fused < 1.0e-5,
        "fused attn_qkv diverges from split attn_q/k/v by {err_fused}"
    );
}

#[test]
fn synthetic_glm5_next_planted_ablations_move_logits() {
    let base_model = glm5_next_model(false, DType::F32, true, Some(KDA_GATE_LOWER_BOUND), false);
    let base = cpu_logits("glm5-next-planted-base", &base_model, LONG_PROMPT);

    // Tensor sign/scale flips covering KDA, mHC, kpool indexer, shared expert, and MoE bias.
    for (label, name) in [
        ("kda_decay_f_a", "blk.0.ssm_f_a.weight"),
        ("kda_gate_g_a", "blk.0.ssm_g_a.weight"),
        ("hc_attn_fn", "blk.0.hc_attn_fn.weight"),
        ("hc_ffn_scale", "blk.1.hc_ffn_scale.weight"),
        ("kpool_gate", "blk.1.indexer_compressor_gate.weight"),
        ("kpool_ape", "blk.1.indexer_compressor_ape.weight"),
        ("shexp_down", "blk.1.ffn_down_shexp.weight"),
        ("moe_bias", "blk.1.exp_probs_b.bias"),
    ] {
        let mut altered =
            glm5_next_model(false, DType::F32, true, Some(KDA_GATE_LOWER_BOUND), false);
        let t = altered
            .tensors
            .iter_mut()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("missing {name}"));
        let flipped: Vec<f32> = if name.ends_with("scale.weight") {
            f32_values(t).into_iter().map(|v| v * 4.0).collect()
        } else {
            f32_values(t).into_iter().map(|v| -v).collect()
        };
        t.fill = Fill::Exact(flipped);
        let got = cpu_logits("glm5-next-planted", &altered, LONG_PROMPT);
        let moved = max_abs_diff(&base, &got);
        println!("synthetic glm5-next planted {label}: max |Δ| {moved:e}");
        assert!(
            moved > 1.0e-3,
            "planted change to {label} moved logits by only {moved}"
        );
    }

    // Metadata ablations: kda.gate_lower_bound, kpool_select_tail, swiglu_clamp_exp, swiglu_clamp_shexp.
    let no_lb = glm5_next_model(false, DType::F32, true, None, false);
    let moved_lb = max_abs_diff(&base, &cpu_logits("glm5-next-nolb", &no_lb, LONG_PROMPT));
    println!("synthetic glm5-next planted kda_gate_lower_bound: max |Δ| {moved_lb:e}");
    assert!(
        moved_lb > 1.0e-3,
        "kda.gate_lower_bound moved logits by only {moved_lb}"
    );

    let no_tail = glm5_next_model(false, DType::F32, false, Some(KDA_GATE_LOWER_BOUND), false);
    let moved_tail = max_abs_diff(
        &base,
        &cpu_logits("glm5-next-notail-ab", &no_tail, LONG_PROMPT),
    );
    println!("synthetic glm5-next planted kpool_select_tail: max |Δ| {moved_tail:e}");
    assert!(
        moved_tail > 1.0e-3,
        "kpool_select_tail moved logits by only {moved_tail}"
    );

    for (label, key) in [
        ("swiglu_clamp_exp", mk("swiglu_clamp_exp")),
        ("swiglu_clamp_shexp", mk("swiglu_clamp_shexp")),
    ] {
        let mut altered =
            glm5_next_model(false, DType::F32, true, Some(KDA_GATE_LOWER_BOUND), false);
        for (k, v) in &mut altered.meta {
            if *k == key {
                *v = Meta::F32(0.0);
            }
        }
        let got = cpu_logits("glm5-next-clamp-ab", &altered, LONG_PROMPT);
        let moved = max_abs_diff(&base, &got);
        println!("synthetic glm5-next planted {label}: max |Δ| {moved:e}");
        assert!(
            moved > 1.0e-3,
            "disabling {label} moved logits by only {moved}"
        );
    }
}

#[test]
fn synthetic_glm5_next_cpu_rows_give_the_same_bits_in_any_chunks() {
    let model = glm5_next_model(false, DType::Q8_0, true, Some(KDA_GATE_LOWER_BOUND), false);
    let tmp = TempGguf::write("glm5-next-rows", &model);
    let load_fn = |cfg| {
        infr_llama::SeamModel::load_with(tmp.path(), None, cfg).expect("synthetic glm5-next load")
    };
    let prompt: Vec<u32> = (0..16).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
    row_identity::assert_row_count_identity(
        "synthetic glm5-next",
        &load_fn,
        &kv_config(ORACLE_KV),
        &prompt,
        4,
        &[7, 3, 2, 1],
    );
}

#[test]
fn synthetic_glm5_next_refuses_metal_and_ep_backends() {
    let model = glm5_next_model(false, DType::F32, true, Some(KDA_GATE_LOWER_BOUND), false);
    let tmp = TempGguf::write("glm5-next-refusals", &model);
    let seam = load(&tmp, ORACLE_KV).expect("load");
    let metal_err = seam
        .forced_logits(
            infr_llama::seam::ForcedOn::Metal,
            |_| {},
            SHORT_PROMPT,
            0,
            infr_llama::seam::PrefillHead::All,
            None,
            |_, _| 0,
        )
        .expect_err("Metal must refuse glm5-next")
        .to_string();
    assert!(
        metal_err.contains("not yet implemented")
            || metal_err.contains("the Metal backend is not available in this build"),
        "{metal_err}"
    );
    #[cfg(vulkan_backend)]
    {
        let ep_err = seam
            .generate_ep_ids(&[0], SHORT_PROMPT, 1, |_| {})
            .expect_err("EP must refuse glm5-next")
            .to_string();
        assert!(
            ep_err.contains("glm5-next") && ep_err.contains("not yet implemented"),
            "{ep_err}"
        );
    }
}

#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn synthetic_glm5_next_vulkan_matches_cpu() {
    let Some(_) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let prof_ops = infr_testkit::env_config().prof.ops;
    if prof_ops {
        infr_prof_rt::arm_device_report();
    }
    let decode_tokens: [u32; 4] = [9, 17, 25, 33];
    for (tag, model, bound, is_quant) in [
        (
            "glm5-next-kd128-tail-f32-vk",
            glm5_next_model_with_kda(
                128,
                false,
                DType::F32,
                true,
                Some(KDA_GATE_LOWER_BOUND),
                false,
            ),
            3.0e-3f32,
            false,
        ),
        (
            "glm5-next-kd16-notail-f32-vk",
            glm5_next_model(false, DType::F32, false, Some(KDA_GATE_LOWER_BOUND), false),
            3.0e-3f32,
            false,
        ),
        (
            "glm5-next-kd128-tail-q8-vk",
            glm5_next_model_with_kda(
                128,
                true,
                DType::Q8_0,
                true,
                Some(KDA_GATE_LOWER_BOUND),
                false,
            ),
            5.0e-3f32,
            true,
        ),
    ] {
        let tmp = TempGguf::write(tag, &model);
        let loaded = load(&tmp, "f16").expect("glm5-next Vulkan load");
        if !is_quant {
            for prompt in [SHORT_PROMPT, LONG_PROMPT] {
                let want = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
                let got = loaded
                    .prefill_logits_vulkan(prompt)
                    .expect("vulkan prefill");
                let err = max_abs_diff(&want, &got);
                println!(
                    "{tag} prefill ({} tok): max |logit diff| {err:e}",
                    prompt.len()
                );
                assert!(
                    err < bound,
                    "{tag} prefill ({} tok) diverges on Vulkan: {err:e} (bound {bound:e})",
                    prompt.len()
                );
            }
        }
        let cpu_on = if is_quant {
            infr_llama::seam::ForcedOn::CpuReference
        } else {
            infr_llama::seam::ForcedOn::Cpu
        };
        let cpu_f = loaded
            .forced_logits(
                cpu_on,
                |_| {},
                LONG_PROMPT,
                decode_tokens.len(),
                infr_llama::seam::PrefillHead::All,
                None,
                |step, _| decode_tokens[step],
            )
            .expect("cpu forced_logits");
        let vk_f = loaded
            .forced_logits(
                infr_llama::seam::ForcedOn::Vulkan,
                |c| {
                    c.prof.ops = prof_ops;
                },
                LONG_PROMPT,
                decode_tokens.len(),
                infr_llama::seam::PrefillHead::All,
                cpu_f.routing.as_ref(),
                |step, _| decode_tokens[step],
            )
            .expect("vulkan forced_logits");
        let err = max_abs_diff(&cpu_f.logits, &vk_f.logits);
        let mag = cpu_f
            .logits
            .iter()
            .fold(0.0f32, |m, &v| m.max(v.abs()))
            .max(1.0);
        let rel = err / mag;
        println!(
            "{tag} prefill+{}-decode: max |logit diff| {err:e} (max |logit| {mag:e}, rel {rel:e})",
            decode_tokens.len()
        );
        if is_quant {
            assert!(
                rel < bound,
                "{tag} prefill+{}-decode rel diff on Vulkan: {rel:e} (bound {bound:e})",
                decode_tokens.len()
            );
        } else {
            assert!(
                err < bound,
                "{tag} prefill+{}-decode diverges on Vulkan: {err:e} (bound {bound:e})",
                decode_tokens.len()
            );
        }
    }
}

#[test]
#[ignore = "recomputes the llama.cpp fixtures: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn synthetic_glm5_next_regenerate_llama_cpp_fixtures() {
    let Ok(exe) = std::env::var("INFR_LLAMA_DEBUG") else {
        infr_testkit::note_skip(&"INFR_LLAMA_DEBUG not set");
        return;
    };
    let version = llama_cpp_version(&exe);
    let args_off: [&std::ffi::OsStr; 8] = [
        "--cache-type-k".as_ref(),
        ORACLE_KV.as_ref(),
        "--cache-type-v".as_ref(),
        ORACLE_KV.as_ref(),
        "--flash-attn".as_ref(),
        "off".as_ref(),
        "--device".as_ref(),
        "none".as_ref(),
    ];
    let args_on: [&std::ffi::OsStr; 8] = [
        "--cache-type-k".as_ref(),
        ORACLE_KV.as_ref(),
        "--cache-type-v".as_ref(),
        ORACLE_KV.as_ref(),
        "--flash-attn".as_ref(),
        "on".as_ref(),
        "--device".as_ref(),
        "none".as_ref(),
    ];

    let model_tail = glm5_next_model(false, DType::F32, true, Some(KDA_GATE_LOWER_BOUND), false);
    let tmp_tail = TempGguf::write("glm5-next-oracle-tail-regen", &model_tail);
    let model_notail = glm5_next_model(false, DType::F32, false, Some(KDA_GATE_LOWER_BOUND), false);
    let tmp_notail = TempGguf::write("glm5-next-oracle-notail-regen", &model_notail);

    for (model, gguf_path, prompt, fixture, args, fa_flag) in [
        (
            &model_tail,
            tmp_tail.path(),
            SHORT_PROMPT,
            SHORT_FIXTURE,
            &args_off,
            "off",
        ),
        (
            &model_tail,
            tmp_tail.path(),
            LONG_PROMPT,
            LONG_FIXTURE,
            &args_off,
            "off",
        ),
        (
            &model_notail,
            tmp_notail.path(),
            LONG_PROMPT,
            NOTAIL_FIXTURE,
            &args_on,
            "on",
        ),
    ] {
        let text: String = prompt.iter().map(|&i| token_text(i)).collect();
        let (tokens, logits) = llama_debug_logits(&exe, gguf_path, &text, args);
        assert_eq!(tokens, prompt, "llama.cpp read the prompt as other ids");
        assert_eq!(logits.len(), VOCAB);
        let ours = cpu_logits("glm5-next-regen-cpu", model, prompt);
        let mut out = format!(
            "# llama.cpp logits for the synthetic glm5-next of synthetic_glm5_next.rs at the\n\
             # last position of its prompt, one per vocabulary id.\n\
             # llama.cpp {version}, on the CPU (`--device none`).\n\
             # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
             #   -p infr-llama --test synthetic_glm5_next -- --ignored \\\n\
             #   synthetic_glm5_next_regenerate_llama_cpp_fixtures\n\
             # which runs: llama-debug -m <synthetic gguf> -p <prompt as text> --save-logits \\\n\
             #   --logits-output-dir <dir> --cache-type-k f32 --cache-type-v f32 --flash-attn {fa_flag} \\\n\
             #   --device none\n\
             # infr CPU at generation: max |logit diff| {:e}\n\
             # tokens: {}\n",
            max_abs_diff(&ours, &logits),
            tokens
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(" ")
        );
        for v in &logits {
            writeln!(out, "{v:e}").expect("write into a String");
        }
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(fixture);
        if let Some(written) = write_or_compare_fixture(&path, &out) {
            println!("wrote {}", written.display());
        }
    }
}
