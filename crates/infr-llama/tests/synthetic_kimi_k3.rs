//! Synthetic-GGUF parity and feature-ablation harness for `kimi-k3` and `kimi-k31` (Moonshot
//! Kimi-K3 / Kimi-K3.1 Pro): KDA recurrent layers with plain 1-D `ssm_a`, full-rank `ssm_g`,
//! and optional `kda.gate_lower_bound` interleaved with NoPE-only MLA layers (Q-LoRA and optional
//! `attn_gate`), cross-layer residual attention (`attn_res.block_size`), LatentMoE
//! (`ffn_routed_down`/`up`/optional `ffn_routed_norm` + optional shared expert), `situ` FFN
//! activation everywhere, and K3.1's unroped DSA lightning indexer (`full` vs `shared` mask reuse).
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_kimi_k3 --locked
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_kimi_k3 -- --ignored \
//!     synthetic_kimi_k3_regenerate_llama_cpp_fixtures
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

const N_LAYER: usize = 4;
const N_DENSE_LEAD: usize = 1;
const NE: usize = 64;
const VOCAB: usize = 64;
const N_HEAD: usize = 4;
const N_FF: usize = 96;

// Layer layout: 0 = KDA + dense, 1 = MLA (full indexer on K3.1) + MoE,
//               2 = KDA + MoE,   3 = MLA (shared indexer on K3.1) + MoE.
const KDA_LAYERS: [bool; N_LAYER] = [true, false, true, false];
const INDEXER_FULL: [bool; N_LAYER] = [false, true, false, false];
const KDA_HEAD_DIM: usize = 16;
const D_INNER: usize = N_HEAD * KDA_HEAD_DIM;
const D_CONV: usize = 4;
const KDA_GATE_LOWER_BOUND: f32 = -5.0;

const Q_LORA_RANK: usize = 16;
const KV_LORA_RANK: usize = 16;
const QK_NOPE_DIM: usize = 12;
const QK_ROPE_DIM: usize = 8;
const KEY_LENGTH_MLA: usize = QK_NOPE_DIM + QK_ROPE_DIM;
const VALUE_LENGTH_MLA: usize = 14;

const IX_N_HEAD: usize = 2;
const IX_HEAD_SIZE: usize = 24;
const IX_TOP_K: usize = 3;

const N_EXPERT: usize = 6;
const N_USED: usize = 2;
const N_FF_EXP: usize = 32;
const N_SHARED: usize = 1;
const MOE_LATENT_SIZE: usize = 32;
const EXPERT_WEIGHTS_SCALE: f32 = 1.5;

const ATTN_RES_BLOCK_SIZE: usize = 2;
const SITU_BETA: f32 = 2.0;
const SITU_LINEAR_BETA: f32 = 1.5;
const RMS_EPS: f32 = 1.0e-6;
const NORM_EPS: f32 = 1.0e-5;

const SHORT_PROMPT: &[u32] = &[3];
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61];
const PROMPTS: [&[u32]; 2] = [SHORT_PROMPT, LONG_PROMPT];

const K3_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_kimi_k3_short_llama_cpp.txt",
    "tests/fixtures/synthetic_kimi_k3_llama_cpp.txt",
];
const K31_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_kimi_k31_short_llama_cpp.txt",
    "tests/fixtures/synthetic_kimi_k31_llama_cpp.txt",
];

const ORACLE_MAX_ABS: f32 = 1.0e-4;
const ORACLE_KV: &str = "f32";

#[derive(Clone, Copy)]
struct ModelSpec {
    kimi_k31: bool,
    fused_qkv: bool,
    q_lora: bool,
    with_attn_gate: bool,
    with_routed_norm: bool,
    expert_dtype: DType,
}

fn k3_default_spec() -> ModelSpec {
    ModelSpec {
        kimi_k31: false,
        fused_qkv: false,
        q_lora: true,
        with_attn_gate: true,
        with_routed_norm: true,
        expert_dtype: DType::F32,
    }
}

fn k31_default_spec() -> ModelSpec {
    ModelSpec {
        kimi_k31: true,
        ..k3_default_spec()
    }
}

fn varied_gain(n: usize, phase: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.65 + 0.25 * (((i * 7 + phase) % 11) as f32 - 5.0) / 5.0)
        .collect()
}

fn kimi_k3_model(spec: ModelSpec) -> SyntheticModel {
    let arch = if spec.kimi_k31 { "kimi-k31" } else { "kimi-k3" };
    let mk = |k: &str| format!("{arch}.{k}");
    let fill_exps = || {
        if spec.expert_dtype == DType::F32 {
            Fill::Rand(0.25)
        } else {
            Fill::Quant(spec.expert_dtype)
        }
    };
    let head_count_kv: Vec<u32> = KDA_LAYERS
        .iter()
        .map(|&is_kda| if is_kda { 0 } else { 1 })
        .collect();

    let mut meta = vec![
        ("general.architecture".into(), Meta::Str(arch.into())),
        (mk("block_count"), Meta::U32(N_LAYER as u32)),
        (mk("context_length"), Meta::U32(256)),
        (mk("embedding_length"), Meta::U32(NE as u32)),
        (mk("feed_forward_length"), Meta::U32(N_FF as u32)),
        (
            mk("leading_dense_block_count"),
            Meta::U32(N_DENSE_LEAD as u32),
        ),
        (mk("attention.head_count"), Meta::U32(N_HEAD as u32)),
        (mk("attention.head_count_kv"), Meta::U32Arr(head_count_kv)),
        (
            mk("attention.key_length"),
            Meta::U32((KV_LORA_RANK + QK_ROPE_DIM) as u32),
        ),
        (
            mk("attention.key_length_mla"),
            Meta::U32(KEY_LENGTH_MLA as u32),
        ),
        (
            mk("attention.value_length_mla"),
            Meta::U32(VALUE_LENGTH_MLA as u32),
        ),
        (mk("attention.kv_lora_rank"), Meta::U32(KV_LORA_RANK as u32)),
        (mk("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        (mk("rope.dimension_count"), Meta::U32(QK_ROPE_DIM as u32)),
        (mk("ssm.conv_kernel"), Meta::U32(D_CONV as u32)),
        (mk("kda.head_dim"), Meta::U32(KDA_HEAD_DIM as u32)),
        (mk("kda.gate_lower_bound"), Meta::F32(KDA_GATE_LOWER_BOUND)),
        (mk("expert_count"), Meta::U32(N_EXPERT as u32)),
        (mk("expert_used_count"), Meta::U32(N_USED as u32)),
        (
            mk("expert_feed_forward_length"),
            Meta::U32Arr(vec![N_FF_EXP as u32; N_LAYER]),
        ),
        (mk("expert_shared_count"), Meta::U32(N_SHARED as u32)),
        (
            mk("expert_latent_length"),
            Meta::U32(MOE_LATENT_SIZE as u32),
        ),
        (mk("expert_weights_scale"), Meta::F32(EXPERT_WEIGHTS_SCALE)),
        (mk("expert_weights_norm"), Meta::Bool(true)),
        (mk("expert_gating_func"), Meta::U32(2)),
        (
            mk("attn_res.block_size"),
            Meta::U32(ATTN_RES_BLOCK_SIZE as u32),
        ),
        (mk("activation.situ_beta"), Meta::F32(SITU_BETA)),
        (
            mk("activation.situ_linear_beta"),
            Meta::F32(SITU_LINEAR_BETA),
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
    if spec.q_lora {
        meta.push((mk("attention.q_lora_rank"), Meta::U32(Q_LORA_RANK as u32)));
    }
    if spec.kimi_k31 {
        meta.push((mk("attention.layer_norm_epsilon"), Meta::F32(NORM_EPS)));
        meta.push((
            mk("attention.indexer.head_count"),
            Meta::U32(IX_N_HEAD as u32),
        ));
        meta.push((
            mk("attention.indexer.key_length"),
            Meta::U32(IX_HEAD_SIZE as u32),
        ));
        meta.push((mk("attention.indexer.top_k"), Meta::U32(IX_TOP_K as u32)));
        meta.push((
            mk("attention.indexer.types"),
            Meta::U32Arr(INDEXER_FULL.iter().map(|&b| u32::from(b)).collect()),
        ));
    }

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.45)),
        TensorSpec::new(
            "output_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, 17)),
        ),
        TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.35)),
        TensorSpec::new(
            "output_res_score.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, 29)),
        ),
    ];

    for (l, &is_kda) in KDA_LAYERS.iter().enumerate() {
        let p = |n: &str| format!("blk.{l}.{n}");
        tensors.push(TensorSpec::new(
            p("attn_norm.weight"),
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 3 + 1)),
        ));
        tensors.push(TensorSpec::new(
            p("attn_res_score.weight"),
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 7 + 2)),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_res_score.weight"),
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 7 + 5)),
        ));

        if is_kda {
            if spec.fused_qkv {
                tensors.push(TensorSpec::new(
                    p("attn_qkv.weight"),
                    vec![NE, 3 * D_INNER],
                    Fill::Rand(0.25),
                ));
            } else {
                for name in ["attn_q.weight", "attn_k.weight", "attn_v.weight"] {
                    tensors.push(TensorSpec::new(
                        p(name),
                        vec![NE, D_INNER],
                        Fill::Rand(0.25),
                    ));
                }
            }
            let decays: Vec<f32> = (0..N_HEAD).map(|h| -0.5 - 0.15 * (h as f32)).collect();
            for (name, shape, fill) in [
                (
                    "ssm_conv1d_q.weight",
                    vec![D_CONV, 1, D_INNER, 1],
                    Fill::Rand(0.2),
                ),
                (
                    "ssm_conv1d_k.weight",
                    vec![D_CONV, 1, D_INNER, 1],
                    Fill::Rand(0.2),
                ),
                (
                    "ssm_conv1d_v.weight",
                    vec![D_CONV, 1, D_INNER, 1],
                    Fill::Rand(0.2),
                ),
                ("ssm_f_a.weight", vec![NE, KDA_HEAD_DIM], Fill::Rand(0.25)),
                (
                    "ssm_f_b.weight",
                    vec![KDA_HEAD_DIM, D_INNER],
                    Fill::Rand(0.25),
                ),
                ("ssm_beta.weight", vec![NE, N_HEAD], Fill::Rand(0.25)),
                ("ssm_a", vec![N_HEAD], Fill::Exact(decays)),
                ("ssm_dt.bias", vec![D_INNER], Fill::Rand(0.2)),
                ("ssm_g.weight", vec![NE, D_INNER], Fill::Rand(0.3)),
                (
                    "ssm_norm.weight",
                    vec![KDA_HEAD_DIM],
                    Fill::Exact(varied_gain(KDA_HEAD_DIM, l * 3 + 2)),
                ),
                ("attn_output.weight", vec![D_INNER, NE], Fill::Rand(0.25)),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, fill));
            }
        } else {
            if spec.q_lora {
                tensors.push(TensorSpec::new(
                    p("attn_q_a.weight"),
                    vec![NE, Q_LORA_RANK],
                    Fill::Rand(0.28),
                ));
                tensors.push(TensorSpec::new(
                    p("attn_q_a_norm.weight"),
                    vec![Q_LORA_RANK],
                    Fill::Exact(varied_gain(Q_LORA_RANK, l * 5 + 1)),
                ));
                tensors.push(TensorSpec::new(
                    p("attn_q_b.weight"),
                    vec![Q_LORA_RANK, N_HEAD * KEY_LENGTH_MLA],
                    Fill::Rand(0.28),
                ));
            } else {
                tensors.push(TensorSpec::new(
                    p("attn_q.weight"),
                    vec![NE, N_HEAD * KEY_LENGTH_MLA],
                    Fill::Rand(0.3),
                ));
            }
            for (name, shape, fill) in [
                (
                    "attn_kv_a_mqa.weight",
                    vec![NE, KV_LORA_RANK + QK_ROPE_DIM],
                    Fill::Rand(0.3),
                ),
                (
                    "attn_kv_a_norm.weight",
                    vec![KV_LORA_RANK],
                    Fill::Exact(varied_gain(KV_LORA_RANK, l * 5 + 3)),
                ),
                (
                    "attn_k_b.weight",
                    vec![QK_NOPE_DIM, KV_LORA_RANK, N_HEAD],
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
            if spec.with_attn_gate {
                tensors.push(TensorSpec::new(
                    p("attn_gate.weight"),
                    vec![NE, N_HEAD * VALUE_LENGTH_MLA],
                    Fill::Rand(0.3),
                ));
            }
            if spec.kimi_k31 && INDEXER_FULL[l] {
                let kb: Vec<f32> = (0..IX_HEAD_SIZE)
                    .map(|i| 0.05 * (((i + l * 3) % 5) as f32 - 2.0))
                    .collect();
                for (name, shape, fill) in [
                    (
                        "indexer.attn_q_b.weight",
                        vec![Q_LORA_RANK, IX_N_HEAD * IX_HEAD_SIZE],
                        Fill::Rand(0.35),
                    ),
                    (
                        "indexer.attn_k.weight",
                        vec![NE, IX_HEAD_SIZE],
                        Fill::Rand(0.35),
                    ),
                    (
                        "indexer.k_norm.weight",
                        vec![IX_HEAD_SIZE],
                        Fill::Exact(varied_gain(IX_HEAD_SIZE, l * 9 + 4)),
                    ),
                    ("indexer.k_norm.bias", vec![IX_HEAD_SIZE], Fill::Exact(kb)),
                    ("indexer.proj.weight", vec![NE, IX_N_HEAD], Fill::Rand(0.35)),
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
                tensors.push(TensorSpec::new(p(name), shape, Fill::Rand(0.25)));
            }
        } else {
            for (name, shape, fill) in [
                ("ffn_gate_inp.weight", vec![NE, N_EXPERT], Fill::Rand(0.4)),
                (
                    "exp_probs_b.bias",
                    vec![N_EXPERT],
                    Fill::Exact((0..N_EXPERT).map(|i| ((i as f32) - 2.5) * 0.08).collect()),
                ),
                (
                    "ffn_gate_exps.weight",
                    vec![MOE_LATENT_SIZE, N_FF_EXP, N_EXPERT],
                    fill_exps(),
                ),
                (
                    "ffn_up_exps.weight",
                    vec![MOE_LATENT_SIZE, N_FF_EXP, N_EXPERT],
                    fill_exps(),
                ),
                (
                    "ffn_down_exps.weight",
                    vec![N_FF_EXP, MOE_LATENT_SIZE, N_EXPERT],
                    fill_exps(),
                ),
                (
                    "ffn_routed_down.weight",
                    vec![NE, MOE_LATENT_SIZE],
                    Fill::Rand(0.25),
                ),
                (
                    "ffn_routed_up.weight",
                    vec![MOE_LATENT_SIZE, NE],
                    Fill::Rand(0.25),
                ),
                (
                    "ffn_gate_shexp.weight",
                    vec![NE, N_FF_EXP],
                    Fill::Rand(0.25),
                ),
                ("ffn_up_shexp.weight", vec![NE, N_FF_EXP], Fill::Rand(0.25)),
                (
                    "ffn_down_shexp.weight",
                    vec![N_FF_EXP, NE],
                    Fill::Rand(0.25),
                ),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, fill));
            }
            if spec.with_routed_norm {
                tensors.push(TensorSpec::new(
                    p("ffn_routed_norm.weight"),
                    vec![MOE_LATENT_SIZE],
                    Fill::Exact(varied_gain(MOE_LATENT_SIZE, l * 3 + 7)),
                ));
            }
        }
    }

    SyntheticModel { meta, tensors }
}

fn fuse_kda_qkv(src: &SyntheticModel) -> SyntheticModel {
    let tmp = TempGguf::write("kimi-k3-split-src", src);
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open split kimi-k3 gguf");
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
        .expect("synthetic kimi-k3 load")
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
fn synthetic_kimi_k3_cpu_matches_llama_cpp_across_prompt_lengths() {
    let model = kimi_k3_model(k3_default_spec());
    let tmp = TempGguf::write("kimi-k3-oracle", &model);
    let loaded = load(&tmp, ORACLE_KV).expect("synthetic kimi-k3 load");
    for (prompt, fixture) in PROMPTS.into_iter().zip(K3_FIXTURES) {
        let (tokens, want) = llama_fixture::read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "fixture prompt mismatch for {fixture}");
        assert_eq!(want.len(), VOCAB, "fixture vocab mismatch for {fixture}");
        let got = loaded.prefill_logits_cpu(&tokens).expect("cpu prefill");
        let err = max_abs_diff(&want, &got);
        println!(
            "synthetic kimi-k3 len={} cpu-vs-llama.cpp max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "kimi-k3 CPU misses llama.cpp by {err} at len={}",
            prompt.len()
        );
    }
}

#[test]
fn synthetic_kimi_k31_cpu_matches_llama_cpp_across_prompt_lengths() {
    let model = kimi_k3_model(k31_default_spec());
    let tmp = TempGguf::write("kimi-k31-oracle", &model);
    let loaded = load(&tmp, ORACLE_KV).expect("synthetic kimi-k31 load");
    for (prompt, fixture) in PROMPTS.into_iter().zip(K31_FIXTURES) {
        let (tokens, want) = llama_fixture::read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "fixture prompt mismatch for {fixture}");
        assert_eq!(want.len(), VOCAB, "fixture vocab mismatch for {fixture}");
        let got = loaded.prefill_logits_cpu(&tokens).expect("cpu prefill");
        let err = max_abs_diff(&want, &got);
        println!(
            "synthetic kimi-k31 len={} cpu-vs-llama.cpp max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "kimi-k31 CPU misses llama.cpp by {err} at len={}",
            prompt.len()
        );
    }
}

#[test]
fn synthetic_kimi_k3_fused_attn_qkv_matches_split_projections() {
    let split = kimi_k3_model(k3_default_spec());
    let fused = fuse_kda_qkv(&split);
    let want = cpu_logits("kimi-k3-split", &split, LONG_PROMPT);
    let got = cpu_logits("kimi-k3-fused", &fused, LONG_PROMPT);
    let err = max_abs_diff(&want, &got);
    println!("synthetic kimi-k3 fused attn_qkv vs split max |diff| {err:e}");
    assert!(
        err < 1.0e-5,
        "fused attn_qkv diverges from split attn_q/k/v by {err}"
    );
}

#[test]
fn synthetic_kimi_k3_planted_ablations_move_logits() {
    let base_k3 = kimi_k3_model(k3_default_spec());
    let base = cpu_logits("kimi-k3-planted-base", &base_k3, LONG_PROMPT);

    for (label, name) in [
        ("kda_ssm_g", "blk.0.ssm_g.weight"),
        ("kda_ssm_a", "blk.0.ssm_a"),
        ("mla_attn_gate", "blk.1.attn_gate.weight"),
        ("attn_res_score", "blk.1.attn_res_score.weight"),
        ("output_res_score", "output_res_score.weight"),
        ("latent_routed_up", "blk.1.ffn_routed_up.weight"),
        ("latent_routed_norm", "blk.1.ffn_routed_norm.weight"),
        ("shexp_down", "blk.1.ffn_down_shexp.weight"),
    ] {
        let mut altered = kimi_k3_model(k3_default_spec());
        let t = altered
            .tensors
            .iter_mut()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("missing {name}"));
        let flipped: Vec<f32> = if name.ends_with("ssm_a") {
            f32_values(t).into_iter().map(|v| v * 3.0).collect()
        } else {
            f32_values(t).into_iter().map(|v| -v).collect()
        };
        t.fill = Fill::Exact(flipped);
        let got = cpu_logits("kimi-k3-planted", &altered, LONG_PROMPT);
        let moved = max_abs_diff(&base, &got);
        println!("synthetic kimi-k3 planted {label}: max |Δ| {moved:e}");
        assert!(
            moved > 1.0e-3,
            "planted change to {label} moved logits by only {moved}"
        );
    }

    // K3.1 DSA indexer ablation: altering `indexer.proj.weight` moves logits past top_k.
    let base_k31 = kimi_k3_model(k31_default_spec());
    let k31_logits = cpu_logits("kimi-k31-planted-base", &base_k31, LONG_PROMPT);
    let mut altered_k31 = kimi_k3_model(k31_default_spec());
    let ix_proj = altered_k31
        .tensors
        .iter_mut()
        .find(|t| t.name == "blk.1.indexer.proj.weight")
        .expect("indexer.proj.weight");
    let flipped: Vec<f32> = f32_values(ix_proj).into_iter().map(|v| -v).collect();
    ix_proj.fill = Fill::Exact(flipped);
    let got_k31 = cpu_logits("kimi-k31-planted", &altered_k31, LONG_PROMPT);
    let moved_k31 = max_abs_diff(&k31_logits, &got_k31);
    println!("synthetic kimi-k31 planted indexer_proj: max |Δ| {moved_k31:e}");
    assert!(
        moved_k31 > 1.0e-3,
        "planted change to K3.1 indexer.proj.weight moved logits by only {moved_k31}"
    );

    // Metadata-level ablations: kda.gate_lower_bound, situ_beta, situ_linear_beta.
    for (label, key, val) in [
        ("kda_gate_lower_bound", "kimi-k3.kda.gate_lower_bound", None),
        (
            "situ_beta",
            "kimi-k3.activation.situ_beta",
            Some(Meta::F32(0.5)),
        ),
        (
            "situ_linear_beta",
            "kimi-k3.activation.situ_linear_beta",
            Some(Meta::F32(0.0)),
        ),
    ] {
        let mut altered = kimi_k3_model(k3_default_spec());
        altered.meta.retain(|(k, _)| k != key);
        if let Some(v) = val {
            altered.meta.push((key.into(), v));
        }
        let got = cpu_logits("kimi-k3-meta-planted", &altered, LONG_PROMPT);
        let moved = max_abs_diff(&base, &got);
        println!("synthetic kimi-k3 planted {label}: max |Δ| {moved:e}");
        assert!(
            moved > 1.0e-3,
            "planted change to {label} moved logits by only {moved}"
        );
    }

    // Switching layer 3 from shared indexer mask to its own full indexer moves logits.
    let mut full_l3 = kimi_k3_model(k31_default_spec());
    full_l3
        .meta
        .retain(|(k, _)| k != "kimi-k31.attention.indexer.types");
    full_l3.meta.push((
        "kimi-k31.attention.indexer.types".into(),
        Meta::U32Arr(vec![0, 1, 0, 1]),
    ));
    let kb: Vec<f32> = (0..IX_HEAD_SIZE)
        .map(|i| 0.05 * (((i + 9) % 5) as f32 - 2.0))
        .collect();
    for (name, shape, fill) in [
        (
            "blk.3.indexer.attn_q_b.weight",
            vec![Q_LORA_RANK, IX_N_HEAD * IX_HEAD_SIZE],
            Fill::Rand(0.35),
        ),
        (
            "blk.3.indexer.attn_k.weight",
            vec![NE, IX_HEAD_SIZE],
            Fill::Rand(0.35),
        ),
        (
            "blk.3.indexer.k_norm.weight",
            vec![IX_HEAD_SIZE],
            Fill::Exact(varied_gain(IX_HEAD_SIZE, 31)),
        ),
        (
            "blk.3.indexer.k_norm.bias",
            vec![IX_HEAD_SIZE],
            Fill::Exact(kb),
        ),
        (
            "blk.3.indexer.proj.weight",
            vec![NE, IX_N_HEAD],
            Fill::Rand(0.35),
        ),
    ] {
        full_l3.tensors.push(TensorSpec::new(name, shape, fill));
    }
    let got_full = cpu_logits("kimi-k31-full-l3", &full_l3, LONG_PROMPT);
    let moved_ix_types = max_abs_diff(&k31_logits, &got_full);
    println!("synthetic kimi-k31 planted indexer.types full layer 3: max |Δ| {moved_ix_types:e}");
    assert!(
        moved_ix_types > 1.0e-3,
        "switching layer 3 to full indexer moved logits by only {moved_ix_types}"
    );
}

#[test]
fn synthetic_kimi_k3_optional_lite_unbounded_and_unclamped_variant_runs() {
    let mut spec = k3_default_spec();
    spec.q_lora = false;
    spec.with_attn_gate = false;
    spec.with_routed_norm = false;
    let mut model = kimi_k3_model(spec);
    model.meta.retain(|(k, _)| {
        k != "kimi-k3.kda.gate_lower_bound"
            && k != "kimi-k3.activation.situ_linear_beta"
            && k != "kimi-k3.attn_res.block_size"
    });
    model.meta.extend([
        ("kimi-k3.activation.situ_linear_beta".into(), Meta::F32(0.0)),
        ("kimi-k3.attn_res.block_size".into(), Meta::U32(0)),
    ]);
    model
        .tensors
        .retain(|t| !t.name.ends_with("res_score.weight"));
    let logits = cpu_logits("kimi-k3-lite-minimal", &model, LONG_PROMPT);
    assert_eq!(logits.len(), VOCAB);
    assert!(logits.iter().all(|v| v.is_finite()), "{logits:?}");
}

#[test]
fn synthetic_kimi_k3_and_k31_cpu_rows_give_the_same_bits_in_any_chunks() {
    for (tag, mut spec) in [
        ("kimi-k3", k3_default_spec()),
        ("kimi-k31", k31_default_spec()),
    ] {
        spec.expert_dtype = DType::Q8_0;
        let model = kimi_k3_model(spec);
        let tmp = TempGguf::write(&format!("{tag}-rows"), &model);
        let load_fn = |cfg| {
            infr_llama::SeamModel::load_with(tmp.path(), None, cfg)
                .unwrap_or_else(|e| panic!("synthetic {tag} load: {e}"))
        };
        let prompt: Vec<u32> = (0..16).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
        row_identity::assert_row_count_identity(
            &format!("synthetic {tag}"),
            &load_fn,
            &kv_config(ORACLE_KV),
            &prompt,
            4,
            &[7, 3, 2, 1],
        );
    }
}

#[test]
fn synthetic_kimi_k3_and_k31_refuse_metal_and_ep_backends() {
    for (tag, spec) in [
        ("kimi-k3", k3_default_spec()),
        ("kimi-k31", k31_default_spec()),
    ] {
        let model = kimi_k3_model(spec);
        let tmp = TempGguf::write(&format!("{tag}-refusal"), &model);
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
            .expect_err("Metal must refuse kimi-k3/kimi-k31")
            .to_string();
        assert!(
            metal_err.contains("not yet implemented")
                || metal_err.contains("the Metal backend is not available in this build"),
            "{tag} metal: {metal_err}"
        );
        #[cfg(vulkan_backend)]
        {
            let ep_err = seam
                .generate_ep_ids(&[0, 1], SHORT_PROMPT, 1, |_| {})
                .expect_err("expert_parallel must refuse kimi-k3/kimi-k31")
                .to_string();
            assert!(
                ep_err.contains(tag) && ep_err.contains("not yet implemented"),
                "{tag} ep: {ep_err}"
            );
        }
    }
}

#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn synthetic_kimi_k3_and_k31_vulkan_matches_cpu() {
    let Some(_vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let prof_ops = infr_testkit::env_config().prof.ops;
    if prof_ops {
        infr_prof_rt::arm_device_report();
    }
    let decode_tokens: [u32; 4] = [14, 29, 7, 52];

    for (tag, spec, kv, bound, is_quant) in [
        ("kimi-k3-f32", k3_default_spec(), "f16", 1.5e-2f32, false),
        ("kimi-k31-f32", k31_default_spec(), "f16", 1.5e-2f32, false),
        (
            "kimi-k3-q8",
            ModelSpec {
                expert_dtype: DType::Q8_0,
                ..k3_default_spec()
            },
            "f16",
            3.0e-2f32,
            true,
        ),
        (
            "kimi-k31-q8",
            ModelSpec {
                expert_dtype: DType::Q8_0,
                ..k31_default_spec()
            },
            "f16",
            3.0e-2f32,
            true,
        ),
    ] {
        let model = kimi_k3_model(spec);
        let tmp = TempGguf::write(tag, &model);
        let loaded = load(&tmp, kv).expect("kimi-k3 model loads");
        if !is_quant {
            for prompt in PROMPTS {
                let cpu_p = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
                let vk_p = loaded
                    .prefill_logits_vulkan(prompt)
                    .expect("vulkan prefill");
                let err = max_abs_diff(&cpu_p, &vk_p);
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
                    if is_quant {
                        c.kernels.vulkan.tune.pin("mmv_mrow.enabled", "false");
                        c.kernels.vulkan.tune.pin("gemm.mmq", "false");
                        c.kernels.vulkan.tune.pin("moe.int8_experts", "false");
                    }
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
fn synthetic_kimi_k3_regenerate_llama_cpp_fixtures() {
    let Ok(exe) = std::env::var("INFR_LLAMA_DEBUG") else {
        infr_testkit::note_skip(&"INFR_LLAMA_DEBUG not set");
        return;
    };
    let version = llama_cpp_version(&exe);
    let args: [&std::ffi::OsStr; 8] = [
        "--cache-type-k".as_ref(),
        ORACLE_KV.as_ref(),
        "--cache-type-v".as_ref(),
        ORACLE_KV.as_ref(),
        "--flash-attn".as_ref(),
        "off".as_ref(),
        "--device".as_ref(),
        "none".as_ref(),
    ];
    for (arch, spec, fixtures) in [
        ("kimi-k3", k3_default_spec(), K3_FIXTURES),
        ("kimi-k31", k31_default_spec(), K31_FIXTURES),
    ] {
        let model = kimi_k3_model(spec);
        let tmp = TempGguf::write(&format!("{arch}-oracle-regen"), &model);
        for (prompt, fixture) in PROMPTS.into_iter().zip(fixtures) {
            let text: String = prompt.iter().map(|&i| token_text(i)).collect();
            let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &text, &args);
            assert_eq!(tokens, prompt, "llama.cpp read the prompt as other ids");
            assert_eq!(logits.len(), VOCAB);
            let ours = cpu_logits(&format!("{arch}-regen-cpu"), &model, prompt);
            let mut out = format!(
                "# llama.cpp logits for the synthetic {arch} of synthetic_kimi_k3.rs at the\n\
                 # last position of its prompt, one per vocabulary id.\n\
                 # llama.cpp {version}, on the CPU (`--device none`).\n\
                 # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
                 #   -p infr-llama --test synthetic_kimi_k3 -- --ignored \\\n\
                 #   synthetic_kimi_k3_regenerate_llama_cpp_fixtures\n\
                 # which runs: llama-debug -m <synthetic gguf> -p <prompt as text> --save-logits \\\n\
                 #   --logits-output-dir <dir> --cache-type-k f32 --cache-type-v f32 --flash-attn off \\\n\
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
}
