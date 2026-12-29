//! Synthetic-GGUF harness for `nemotron_h` and `nemotron_h_moe` (NVIDIA Nemotron-H / Nemotron-3):
//! Mamba-2 selective scan (`ssm_in`, causal `conv1d` with optional `ssm_conv1d.bias`, `ssm_a`,
//! `ssm_d`, `ssm_dt.bias`, grouped RMSNorm `ssm_norm`, `ssm_out`), NoPE GQA attention (split
//! Q/K/V with biases or fused `attn_qkv`, optional `attn_output.bias`), ungated ReLU² dense FFN
//! with optional biases, sigmoid-gated ReLU² MoE with optional latent projections (`moe_latent_size`)
//! and ungated ReLU² shared expert, plus inline NextN blocks skipped at inference.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_nemotron_h --locked
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_nemotron_h -- --ignored \
//!     synthetic_nemotron_h_regenerate_llama_cpp_fixtures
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

const NE: usize = 64;
const VOCAB: usize = 64;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const HD: usize = 16;

const D_CONV: usize = 4;
const D_STATE: usize = 8;
const N_GROUP: usize = 2;
const DT_RANK: usize = 4;
const D_INNER: usize = 32;
const CC: usize = D_INNER + 2 * N_GROUP * D_STATE; // 64
const D_IN_PROJ: usize = 2 * D_INNER + 2 * N_GROUP * D_STATE + DT_RANK; // 100

const DENSE_NFF: usize = 96;
const MOE_NFF: usize = 48;
const N_EXPERT: usize = 6;
const N_USED: usize = 2;
const N_FF_EXP: usize = 32;
const SHEXP_FF: usize = 32;
const MOE_LATENT: usize = 32;

const NORM_EPS: f32 = 1.0e-5;
const RMS_EPS: f32 = 1.0e-6;
const WEIGHTS_SCALE: f32 = 1.75;

const SHORT_PROMPT: &[u32] = &[3];
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61];
const PROMPTS: [&[u32]; 2] = [SHORT_PROMPT, LONG_PROMPT];

const DENSE_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_nemotron_h_dense_short_llama_cpp.txt",
    "tests/fixtures/synthetic_nemotron_h_dense_llama_cpp.txt",
];
const MOE_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_nemotron_h_moe_short_llama_cpp.txt",
    "tests/fixtures/synthetic_nemotron_h_moe_llama_cpp.txt",
];

const ORACLE_MAX_ABS: f32 = 1.0e-4;
const MOVE_MIN_ABS: f32 = 5.0e-2;
const ORACLE_KV: &str = "f32";

fn varied_gain(n: usize, phase: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.65 + 0.25 * (((i * 7 + phase) % 11) as f32 - 5.0) / 5.0)
        .collect()
}

fn common_tokenizer_meta() -> Vec<(String, Meta)> {
    vec![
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
    ]
}

fn push_mamba2_tensors(
    tensors: &mut Vec<TensorSpec>,
    l: usize,
    with_conv_bias: bool,
    matrix_fill: impl Fn(f32) -> Fill,
) {
    let p = |n: &str| format!("blk.{l}.{n}");
    let decays: Vec<f32> = (0..DT_RANK).map(|h| -0.65 - 0.15 * h as f32).collect();
    let skip_d: Vec<f32> = (0..DT_RANK).map(|h| 0.4 + 0.2 * h as f32).collect();
    let dt_bias: Vec<f32> = (0..DT_RANK).map(|h| -1.5 + 1.1 * h as f32).collect();
    tensors.push(TensorSpec::new(
        p("ssm_in.weight"),
        vec![NE, D_IN_PROJ],
        matrix_fill(0.25),
    ));
    tensors.push(TensorSpec::new(
        p("ssm_conv1d.weight"),
        vec![D_CONV, CC],
        Fill::Rand(0.25),
    ));
    if with_conv_bias {
        tensors.push(TensorSpec::new(
            p("ssm_conv1d.bias"),
            vec![CC],
            Fill::Rand(0.15),
        ));
    }
    tensors.push(TensorSpec::new(
        p("ssm_dt.bias"),
        vec![DT_RANK],
        Fill::Exact(dt_bias),
    ));
    tensors.push(TensorSpec::new(
        p("ssm_a"),
        vec![1, DT_RANK],
        Fill::Exact(decays),
    ));
    tensors.push(TensorSpec::new(
        p("ssm_d"),
        vec![1, DT_RANK],
        Fill::Exact(skip_d),
    ));
    tensors.push(TensorSpec::new(
        p("ssm_norm.weight"),
        vec![D_INNER / N_GROUP, N_GROUP],
        Fill::Exact(varied_gain(D_INNER, l * 5 + 1)),
    ));
    tensors.push(TensorSpec::new(
        p("ssm_out.weight"),
        vec![D_INNER, NE],
        matrix_fill(0.25),
    ));
}

/// 4 trunk layers: [0] Mamba2, [1] NoPE Attention (split Q/K/V + biases + `attn_output.bias`),
/// [2] Mamba2, [3] Dense ReLU² FFN (with biases).
/// Tied `output.weight` fallback and `layer_norm_rms_epsilon` fallback to `layer_norm_epsilon`.
fn nemotron_h_dense_model(matrix_dtype: DType) -> SyntheticModel {
    let arch = "nemotron_h";
    let mk = |k: &str| format!("{arch}.{k}");
    let fill_mat = |scale: f32| {
        if matrix_dtype == DType::F32 {
            Fill::Rand(scale)
        } else {
            Fill::Quant(matrix_dtype)
        }
    };

    let mut meta = vec![
        ("general.architecture".into(), Meta::Str(arch.into())),
        (mk("block_count"), Meta::U32(4)),
        (mk("context_length"), Meta::U32(128)),
        (mk("embedding_length"), Meta::U32(NE as u32)),
        (mk("attention.head_count"), Meta::U32(N_HEAD as u32)),
        (
            mk("attention.head_count_kv"),
            Meta::U32Arr(vec![0, N_KV as u32, 0, 0]),
        ),
        (
            mk("feed_forward_length"),
            Meta::U32Arr(vec![0, 0, 0, DENSE_NFF as u32]),
        ),
        (mk("attention.key_length"), Meta::U32(HD as u32)),
        (mk("attention.value_length"), Meta::U32(HD as u32)),
        (mk("attention.layer_norm_epsilon"), Meta::F32(NORM_EPS)),
        (mk("ssm.conv_kernel"), Meta::U32(D_CONV as u32)),
        (mk("ssm.inner_size"), Meta::U32(D_INNER as u32)),
        (mk("ssm.state_size"), Meta::U32(D_STATE as u32)),
        (mk("ssm.time_step_rank"), Meta::U32(DT_RANK as u32)),
        (mk("ssm.group_count"), Meta::U32(N_GROUP as u32)),
    ];
    meta.extend(common_tokenizer_meta());

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.45)),
        TensorSpec::new(
            "output_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, 13)),
        ),
    ];

    for l in 0..4 {
        let p = |n: &str| format!("blk.{l}.{n}");
        tensors.push(TensorSpec::new(
            p("attn_norm.weight"),
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 3 + 2)),
        ));
        match l {
            0 | 2 => push_mamba2_tensors(&mut tensors, l, true, fill_mat),
            1 => {
                tensors.push(TensorSpec::new(
                    p("attn_q.weight"),
                    vec![NE, N_HEAD * HD],
                    fill_mat(0.35),
                ));
                tensors.push(TensorSpec::new(
                    p("attn_k.weight"),
                    vec![NE, N_KV * HD],
                    fill_mat(0.35),
                ));
                tensors.push(TensorSpec::new(
                    p("attn_v.weight"),
                    vec![NE, N_KV * HD],
                    fill_mat(0.35),
                ));
                tensors.push(TensorSpec::new(
                    p("attn_q.bias"),
                    vec![N_HEAD * HD],
                    Fill::Rand(0.15),
                ));
                tensors.push(TensorSpec::new(
                    p("attn_k.bias"),
                    vec![N_KV * HD],
                    Fill::Rand(0.15),
                ));
                tensors.push(TensorSpec::new(
                    p("attn_v.bias"),
                    vec![N_KV * HD],
                    Fill::Rand(0.15),
                ));
                tensors.push(TensorSpec::new(
                    p("attn_output.weight"),
                    vec![N_HEAD * HD, NE],
                    fill_mat(0.3),
                ));
                tensors.push(TensorSpec::new(
                    p("attn_output.bias"),
                    vec![NE],
                    Fill::Rand(0.15),
                ));
            }
            3 => {
                tensors.push(TensorSpec::new(
                    p("ffn_up.weight"),
                    vec![NE, DENSE_NFF],
                    fill_mat(0.4),
                ));
                tensors.push(TensorSpec::new(
                    p("ffn_up.bias"),
                    vec![DENSE_NFF],
                    Fill::Rand(0.15),
                ));
                tensors.push(TensorSpec::new(
                    p("ffn_down.weight"),
                    vec![DENSE_NFF, NE],
                    fill_mat(0.3),
                ));
                tensors.push(TensorSpec::new(
                    p("ffn_down.bias"),
                    vec![NE],
                    Fill::Rand(0.15),
                ));
            }
            _ => unreachable!(),
        }
    }

    SyntheticModel { meta, tensors }
}

/// 4 trunk layers + 1 trailing skipped NextN block:
/// [0] Mamba2 (with conv bias), [1] NoPE Attention (fused `attn_qkv.weight` + `attn_output.bias`),
/// [2] Mamba2 (with conv bias), [3] Latent Sigmoid MoE (`moe_latent_size`, `exp_probs_b.bias`,
/// `expert_weights_norm=true`, `expert_weights_scale`, shared ReLU² expert), [4] skipped NextN block.
fn nemotron_h_moe_model(matrix_dtype: DType, with_latent: bool) -> SyntheticModel {
    let arch = "nemotron_h_moe";
    let mk = |k: &str| format!("{arch}.{k}");
    let fill_mat = |scale: f32| {
        if matrix_dtype == DType::F32 {
            Fill::Rand(scale)
        } else {
            Fill::Quant(matrix_dtype)
        }
    };
    let moe_ne = if with_latent { MOE_LATENT } else { NE };

    let mut meta = vec![
        ("general.architecture".into(), Meta::Str(arch.into())),
        (mk("block_count"), Meta::U32(5)),
        (mk("nextn_predict_layers"), Meta::U32(1)),
        (mk("context_length"), Meta::U32(128)),
        (mk("embedding_length"), Meta::U32(NE as u32)),
        (mk("attention.head_count"), Meta::U32(N_HEAD as u32)),
        (
            mk("attention.head_count_kv"),
            Meta::U32Arr(vec![0, N_KV as u32, 0, 0, N_KV as u32]),
        ),
        (
            mk("feed_forward_length"),
            Meta::U32Arr(vec![0, 0, 0, MOE_NFF as u32, MOE_NFF as u32]),
        ),
        (mk("attention.key_length"), Meta::U32(HD as u32)),
        (mk("attention.value_length"), Meta::U32(HD as u32)),
        (mk("attention.layer_norm_epsilon"), Meta::F32(NORM_EPS)),
        (mk("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        (mk("ssm.conv_kernel"), Meta::U32(D_CONV as u32)),
        (mk("ssm.inner_size"), Meta::U32(D_INNER as u32)),
        (mk("ssm.state_size"), Meta::U32(D_STATE as u32)),
        (mk("ssm.time_step_rank"), Meta::U32(DT_RANK as u32)),
        (mk("ssm.group_count"), Meta::U32(N_GROUP as u32)),
        (mk("expert_count"), Meta::U32(N_EXPERT as u32)),
        (mk("expert_used_count"), Meta::U32(N_USED as u32)),
        (mk("expert_feed_forward_length"), Meta::U32(N_FF_EXP as u32)),
        (
            mk("expert_shared_feed_forward_length"),
            Meta::U32(SHEXP_FF as u32),
        ),
        (mk("expert_weights_norm"), Meta::Bool(true)),
        (mk("expert_weights_scale"), Meta::F32(WEIGHTS_SCALE)),
    ];
    if with_latent {
        meta.push((mk("moe_latent_size"), Meta::U32(MOE_LATENT as u32)));
    }
    meta.extend(common_tokenizer_meta());

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.45)),
        TensorSpec::new(
            "output_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, 19)),
        ),
        TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.35)),
    ];

    for l in 0..5 {
        let p = |n: &str| format!("blk.{l}.{n}");
        tensors.push(TensorSpec::new(
            p("attn_norm.weight"),
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 3 + 1)),
        ));
        match l {
            0 | 2 => push_mamba2_tensors(&mut tensors, l, true, fill_mat),
            1 => {
                tensors.push(TensorSpec::new(
                    p("attn_qkv.weight"),
                    vec![NE, (N_HEAD + 2 * N_KV) * HD],
                    fill_mat(0.35),
                ));
                tensors.push(TensorSpec::new(
                    p("attn_output.weight"),
                    vec![N_HEAD * HD, NE],
                    fill_mat(0.3),
                ));
                tensors.push(TensorSpec::new(
                    p("attn_output.bias"),
                    vec![NE],
                    Fill::Rand(0.15),
                ));
            }
            3 => {
                tensors.push(TensorSpec::new(
                    p("ffn_gate_inp.weight"),
                    vec![NE, N_EXPERT],
                    Fill::Rand(0.6),
                ));
                tensors.push(TensorSpec::new(
                    p("exp_probs_b.bias"),
                    vec![N_EXPERT],
                    Fill::Exact((0..N_EXPERT).map(|e| (e as f32 - 2.5) * 0.55).collect()),
                ));
                if with_latent {
                    tensors.push(TensorSpec::new(
                        p("ffn_latent_down.weight"),
                        vec![NE, MOE_LATENT],
                        fill_mat(0.35),
                    ));
                    tensors.push(TensorSpec::new(
                        p("ffn_latent_up.weight"),
                        vec![MOE_LATENT, NE],
                        fill_mat(0.35),
                    ));
                }
                tensors.push(TensorSpec::new(
                    p("ffn_up_exps.weight"),
                    vec![moe_ne, N_FF_EXP, N_EXPERT],
                    fill_mat(0.45),
                ));
                tensors.push(TensorSpec::new(
                    p("ffn_down_exps.weight"),
                    vec![N_FF_EXP, moe_ne, N_EXPERT],
                    fill_mat(0.35),
                ));
                tensors.push(TensorSpec::new(
                    p("ffn_up_shexp.weight"),
                    vec![NE, SHEXP_FF],
                    fill_mat(0.4),
                ));
                tensors.push(TensorSpec::new(
                    p("ffn_down_shexp.weight"),
                    vec![SHEXP_FF, NE],
                    fill_mat(0.3),
                ));
            }
            4 => {
                // Skipped NextN/MTP draft block tensors so llama.cpp's loader accepts the GGUF.
                tensors.push(TensorSpec::new(
                    p("nextn.enorm.weight"),
                    vec![NE],
                    Fill::Gain,
                ));
                tensors.push(TensorSpec::new(
                    p("nextn.hnorm.weight"),
                    vec![NE],
                    Fill::Gain,
                ));
                tensors.push(TensorSpec::new(
                    p("nextn.eh_proj.weight"),
                    vec![2 * NE, NE],
                    Fill::Rand(0.2),
                ));
                tensors.push(TensorSpec::new(
                    p("nextn.shared_head_norm.weight"),
                    vec![NE],
                    Fill::Gain,
                ));
                tensors.push(TensorSpec::new(
                    p("attn_qkv.weight"),
                    vec![NE, (N_HEAD + 2 * N_KV) * HD],
                    Fill::Rand(0.2),
                ));
                tensors.push(TensorSpec::new(
                    p("attn_output.weight"),
                    vec![N_HEAD * HD, NE],
                    Fill::Rand(0.2),
                ));
                tensors.push(TensorSpec::new(
                    p("post_attention_norm.weight"),
                    vec![NE],
                    Fill::Gain,
                ));
                tensors.push(TensorSpec::new(
                    p("ffn_gate_inp.weight"),
                    vec![NE, N_EXPERT],
                    Fill::Rand(0.2),
                ));
                tensors.push(TensorSpec::new(
                    p("exp_probs_b.bias"),
                    vec![N_EXPERT],
                    Fill::Exact(vec![0.0; N_EXPERT]),
                ));
                if with_latent {
                    tensors.push(TensorSpec::new(
                        p("ffn_latent_down.weight"),
                        vec![NE, MOE_LATENT],
                        Fill::Rand(0.2),
                    ));
                    tensors.push(TensorSpec::new(
                        p("ffn_latent_up.weight"),
                        vec![MOE_LATENT, NE],
                        Fill::Rand(0.2),
                    ));
                }
                tensors.push(TensorSpec::new(
                    p("ffn_up_exps.weight"),
                    vec![moe_ne, N_FF_EXP, N_EXPERT],
                    Fill::Rand(0.2),
                ));
                tensors.push(TensorSpec::new(
                    p("ffn_down_exps.weight"),
                    vec![N_FF_EXP, moe_ne, N_EXPERT],
                    Fill::Rand(0.2),
                ));
                tensors.push(TensorSpec::new(
                    p("ffn_up_shexp.weight"),
                    vec![NE, SHEXP_FF],
                    Fill::Rand(0.2),
                ));
                tensors.push(TensorSpec::new(
                    p("ffn_down_shexp.weight"),
                    vec![SHEXP_FF, NE],
                    Fill::Rand(0.2),
                ));
            }
            _ => unreachable!(),
        }
    }

    SyntheticModel { meta, tensors }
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
        .expect("synthetic model load")
        .prefill_logits_cpu(prompt)
        .expect("cpu prefill")
}

#[test]
fn synthetic_nemotron_h_dense_cpu_logits_match_llama_cpp() {
    let model = nemotron_h_dense_model(DType::F32);
    let tmp = TempGguf::write("nemotron-h-dense-oracle", &model);
    let loaded = load(&tmp, ORACLE_KV).expect("synthetic nemotron_h dense load");

    for (prompt, fixture_rel) in PROMPTS.into_iter().zip(DENSE_FIXTURES) {
        let got = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
        let (fixture_tokens, want) = llama_fixture::read_oracle_fixture(fixture_rel);
        assert_eq!(fixture_tokens, prompt, "fixture token mismatch");
        assert_eq!(want.len(), VOCAB, "fixture logit length mismatch");
        let err = max_abs_diff(&want, &got);
        println!(
            "synthetic nemotron_h dense at {} tokens vs llama.cpp max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "CPU logits at {} tokens miss llama.cpp by {err} (bound {ORACLE_MAX_ABS})",
            prompt.len()
        );
    }
}

#[test]
fn synthetic_nemotron_h_moe_cpu_logits_match_llama_cpp() {
    let model = nemotron_h_moe_model(DType::F32, true);
    let tmp = TempGguf::write("nemotron-h-moe-oracle", &model);
    let loaded = load(&tmp, ORACLE_KV).expect("synthetic nemotron_h_moe load");

    for (prompt, fixture_rel) in PROMPTS.into_iter().zip(MOE_FIXTURES) {
        let got = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
        let (fixture_tokens, want) = llama_fixture::read_oracle_fixture(fixture_rel);
        assert_eq!(fixture_tokens, prompt, "fixture token mismatch");
        assert_eq!(want.len(), VOCAB, "fixture logit length mismatch");
        let err = max_abs_diff(&want, &got);
        println!(
            "synthetic nemotron_h_moe at {} tokens vs llama.cpp max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "CPU logits at {} tokens miss llama.cpp by {err} (bound {ORACLE_MAX_ABS})",
            prompt.len()
        );
    }
}

#[test]
fn synthetic_nemotron_h_ablations_move_logits() {
    let dense_base = nemotron_h_dense_model(DType::F32);
    let dense_want = cpu_logits("nh-dense-base", &dense_base, LONG_PROMPT);

    let zero_tensor = |mut m: SyntheticModel, suffix: &str| {
        for t in m.tensors.iter_mut().filter(|t| t.name.ends_with(suffix)) {
            t.fill = Fill::Exact(vec![0.0; t.numel()]);
        }
        m
    };

    for (label, suffix) in [
        ("ssm_a", ".ssm_a"),
        ("ssm_d", ".ssm_d"),
        ("ssm_dt.bias", ".ssm_dt.bias"),
        ("ssm_conv1d.bias", ".ssm_conv1d.bias"),
        ("attn_output.bias", ".attn_output.bias"),
        ("ffn_up.bias", ".ffn_up.bias"),
        ("ffn_down.bias", ".ffn_down.bias"),
    ] {
        let ablated = zero_tensor(nemotron_h_dense_model(DType::F32), suffix);
        let moved = max_abs_diff(
            &dense_want,
            &cpu_logits(&format!("nh-dense-zero-{label}"), &ablated, LONG_PROMPT),
        );
        println!("synthetic nemotron_h dense zeroed {label}: max|Δ| {moved:e}");
        assert!(moved > MOVE_MIN_ABS, "{label} moved logits by {moved}");
    }

    // Mamba2 grouped RMSNorm ablation: replacing varied weights with 1.0 moves logits.
    let mut flat_norm = nemotron_h_dense_model(DType::F32);
    for t in flat_norm
        .tensors
        .iter_mut()
        .filter(|t| t.name.ends_with("ssm_norm.weight"))
    {
        t.fill = Fill::Exact(vec![1.0; t.numel()]);
    }
    let moved = max_abs_diff(
        &dense_want,
        &cpu_logits("nh-dense-flat-ssm-norm", &flat_norm, LONG_PROMPT),
    );
    println!("synthetic nemotron_h dense flattened ssm_norm: max|Δ| {moved:e}");
    assert!(moved > MOVE_MIN_ABS, "ssm_norm moved logits by {moved}");

    // MoE ablations: latent projections, shared expert, and router selection bias.
    let moe_want = cpu_logits(
        "nh-moe-base",
        &nemotron_h_moe_model(DType::F32, true),
        LONG_PROMPT,
    );

    for (label, suffix) in [
        ("ffn_latent_up", ".ffn_latent_up.weight"),
        ("ffn_down_shexp", ".ffn_down_shexp.weight"),
        ("exp_probs_b", ".exp_probs_b.bias"),
    ] {
        let ablated = zero_tensor(nemotron_h_moe_model(DType::F32, true), suffix);
        let moved = max_abs_diff(
            &moe_want,
            &cpu_logits(&format!("nh-moe-zero-{label}"), &ablated, LONG_PROMPT),
        );
        println!("synthetic nemotron_h_moe zeroed {label}: max|Δ| {moved:e}");
        assert!(moved > MOVE_MIN_ABS, "{label} moved logits by {moved}");
    }

    // Unlatent MoE variant and conv-bias-free Mamba2 variant load cleanly and produce finite
    // logits.
    let mut no_conv_bias = nemotron_h_dense_model(DType::F32);
    no_conv_bias
        .tensors
        .retain(|t| !t.name.ends_with("ssm_conv1d.bias"));
    let no_cb_logits = cpu_logits("nh-dense-no-conv-bias", &no_conv_bias, LONG_PROMPT);
    assert_eq!(no_cb_logits.len(), VOCAB);
    assert!(no_cb_logits.iter().all(|v| v.is_finite()));

    let unlatent = nemotron_h_moe_model(DType::F32, false);
    let unlatent_logits = cpu_logits("nh-moe-unlatent", &unlatent, LONG_PROMPT);
    assert_eq!(unlatent_logits.len(), VOCAB);
    assert!(unlatent_logits.iter().all(|v| v.is_finite()));
}

#[test]
fn synthetic_nemotron_h_cpu_rows_give_the_same_bits_in_any_chunks() {
    let prompt: Vec<u32> = (0..16).map(|i| (i * 11 + 5) % VOCAB as u32).collect();

    let dense_tmp = TempGguf::write("nh-dense-rows", &nemotron_h_dense_model(DType::Q8_0));
    let load_dense =
        |cfg| infr_llama::SeamModel::load_with(dense_tmp.path(), None, cfg).expect("dense load");
    row_identity::assert_row_count_identity(
        "synthetic nemotron_h dense",
        &load_dense,
        &infr_llama::EngineConfig::default(),
        &prompt,
        4,
        &[5, 3, 2, 1],
    );

    let moe_tmp = TempGguf::write("nh-moe-rows", &nemotron_h_moe_model(DType::Q8_0, true));
    let load_moe =
        |cfg| infr_llama::SeamModel::load_with(moe_tmp.path(), None, cfg).expect("moe load");
    row_identity::assert_row_count_identity(
        "synthetic nemotron_h_moe",
        &load_moe,
        &infr_llama::EngineConfig::default(),
        &prompt,
        4,
        &[5, 3, 2, 1],
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn synthetic_nemotron_h_vulkan_matches_cpu() {
    if infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()).is_none() {
        return;
    }
    let decode_tokens: [u32; 4] = [9, 17, 25, 33];
    let prof_ops = std::env::var("INFR_PROF_OPS").is_ok_and(|v| v != "0" && !v.is_empty());
    for (tag, model, kv, bound, is_quant) in [
        (
            "nh-dense-f32-vk",
            nemotron_h_dense_model(DType::F32),
            "f16",
            5.0e-3f32,
            false,
        ),
        (
            "nh-dense-q8-vk",
            nemotron_h_dense_model(DType::Q8_0),
            "f16",
            6.0e-2f32,
            true,
        ),
        (
            "nh-moe-latent-f32-vk",
            nemotron_h_moe_model(DType::F32, true),
            "f16",
            5.0e-3f32,
            false,
        ),
        (
            "nh-moe-latent-q8-vk",
            nemotron_h_moe_model(DType::Q8_0, true),
            "f16",
            5.0e-3f32,
            true,
        ),
        (
            "nh-moe-unlatent-q8-vk",
            nemotron_h_moe_model(DType::Q8_0, false),
            "f16",
            5.0e-3f32,
            true,
        ),
    ] {
        let tmp = TempGguf::write(tag, &model);
        let loaded = load(&tmp, kv).expect("nemotron_h model loads");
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
        // Multi-step decode parity (prefill + 4 teacher-forced decode steps) via `forced_logits`.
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
fn synthetic_nemotron_h_regenerate_llama_cpp_fixtures() {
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

    for (tag, arch_label, model, fixtures) in [
        (
            "nh-dense-oracle-regen",
            "nemotron_h",
            nemotron_h_dense_model(DType::F32),
            DENSE_FIXTURES,
        ),
        (
            "nh-moe-oracle-regen",
            "nemotron_h_moe",
            nemotron_h_moe_model(DType::F32, true),
            MOE_FIXTURES,
        ),
    ] {
        let tmp = TempGguf::write(tag, &model);
        for (prompt, fixture) in PROMPTS.into_iter().zip(fixtures) {
            let text: String = prompt.iter().map(|&i| token_text(i)).collect();
            let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &text, &args);
            assert_eq!(tokens, prompt, "llama.cpp read the prompt as other ids");
            assert_eq!(logits.len(), VOCAB);
            let ours = cpu_logits(&format!("{tag}-cpu"), &model, prompt);
            let mut out = format!(
                "# llama.cpp logits for the synthetic {arch_label} of synthetic_nemotron_h.rs at\n\
                 # the last position of its prompt, one per vocabulary id.\n\
                 # llama.cpp {version}, on the CPU (`--device none`).\n\
                 # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
                 #   -p infr-llama --test synthetic_nemotron_h -- --ignored \\\n\
                 #   synthetic_nemotron_h_regenerate_llama_cpp_fixtures\n\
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
