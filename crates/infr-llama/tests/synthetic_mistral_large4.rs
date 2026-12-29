//! Synthetic-GGUF harness for `mistral-large4` (Mistral Large 4): lite direct `attn_q` MLA,
//! per-head position-dependent SSMax on attention Q and indexer Q (before ReLU/RoPE), per-layer
//! `attention.rope_pattern` with zero-padded NoPE tails, cross-layer `attention.kv_source_map`,
//! `attention.indexer.types` (`full` vs `shared` mask reuse), `LayerNorm` indexer Q with
//! `attention.layer_norm_epsilon` and NORM RoPE, learned `rope_freqs.weight` + YaRN ramp with
//! raw `yarn_log_multiplier`, plain `1/sqrt(key_length_mla)` score scale, `final_logit_softcapping`,
//! leading dense SiLU blocks, sigmoid MoE without `exp_probs_b`, and required `output.weight`.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_mistral_large4
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_mistral_large4 -- --ignored \
//!     mistral_large4_regenerate_llama_cpp_fixtures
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

const NE: usize = 32;
const N_HEAD: usize = 4;
const NFF: usize = 48;
const VOCAB: usize = 64;

const KV_LORA_RANK: usize = 16;
const QK_ROPE_DIM: usize = 8;
const KEY_LENGTH_MLA: usize = 24;
const VALUE_LENGTH_MLA: usize = 16;
const QK_NOPE_ROPE: usize = KEY_LENGTH_MLA - QK_ROPE_DIM;

const IX_N_HEAD: usize = 2;
const IX_HEAD_SIZE: usize = 64;
const IX_TOP_K: usize = 3;
const UNRESTRICTED_TOP_K: usize = 64;

const N_EXPERT: usize = 6;
const N_USED: usize = 2;
const NFF_EXP: usize = 32;
const N_EXPERT_SHARED: usize = 1;
const NFF_SHEXP: usize = NFF_EXP * N_EXPERT_SHARED;

const ROPE_THETA: f32 = 10_000.0;
const RMS_EPS: f32 = 1.0e-5;
const NORM_EPS: f32 = 1.0e-5;
const YARN_FACTOR: f32 = 40.0;
const YARN_ORIG_CTX: usize = 64;
const YARN_LOG_MUL: f32 = 0.0707;
const FINAL_SOFTCAP: f32 = 5.0;

const SHORT_PROMPT: &[u32] = &[3];
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61];
const PROMPTS: [&[u32]; 2] = [SHORT_PROMPT, LONG_PROMPT];

const UNIFORM_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_mistral_large4_uniform_short_llama_cpp.txt",
    "tests/fixtures/synthetic_mistral_large4_uniform_llama_cpp.txt",
];
const MIXED_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_mistral_large4_mixed_short_llama_cpp.txt",
    "tests/fixtures/synthetic_mistral_large4_mixed_llama_cpp.txt",
];

const ORACLE_MAX_ABS: f32 = 1e-4;
const ORACLE_KV: &str = "f32";
#[cfg(not(target_os = "macos"))]
const VULKAN_MAX_ABS: f32 = 2e-4;

#[derive(Clone)]
struct ModelSpec {
    rope_pattern: Vec<bool>,
    kv_source_map: Vec<usize>,
    indexer_types: Vec<bool>,
    dense_lead: usize,
    top_k: usize,
    rope_theta: f32,
    rope_freqs: Vec<f32>,
    final_softcap: f32,
    attn_ssmax_identity: bool,
    ix_ssmax_identity: bool,
    quantize_exps: bool,
}

fn default_rope_freqs() -> Vec<f32> {
    vec![1.0, 1.3, 0.85, 1.6]
}

fn uniform_spec() -> ModelSpec {
    ModelSpec {
        rope_pattern: vec![true, true, true],
        kv_source_map: vec![0, 1, 2],
        indexer_types: vec![true, true, true],
        dense_lead: 1,
        top_k: IX_TOP_K,
        rope_theta: ROPE_THETA,
        rope_freqs: default_rope_freqs(),
        final_softcap: FINAL_SOFTCAP,
        attn_ssmax_identity: false,
        ix_ssmax_identity: false,
        quantize_exps: false,
    }
}

fn mixed_spec() -> ModelSpec {
    ModelSpec {
        rope_pattern: vec![true, false, true, false, true],
        kv_source_map: vec![0, 1, 0, 1, 0],
        indexer_types: vec![true, false, true, true, false],
        dense_lead: 1,
        top_k: IX_TOP_K,
        rope_theta: ROPE_THETA,
        rope_freqs: default_rope_freqs(),
        final_softcap: FINAL_SOFTCAP,
        attn_ssmax_identity: false,
        ix_ssmax_identity: false,
        quantize_exps: false,
    }
}

fn mistral_large4_model(spec: &ModelSpec) -> SyntheticModel {
    let n_layer = spec.rope_pattern.len();
    assert_eq!(spec.kv_source_map.len(), n_layer);
    assert_eq!(spec.indexer_types.len(), n_layer);
    assert_eq!(spec.rope_freqs.len(), QK_ROPE_DIM / 2);

    let k = |key: &str| format!("mistral-large4.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let f = |key: &str, v: f32| (k(key), Meta::F32(v));

    let mut meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("mistral-large4".to_string()),
        ),
        u("block_count", n_layer),
        u("context_length", 128),
        u("embedding_length", NE),
        u("feed_forward_length", NFF),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", 1),
        u("attention.key_length", KV_LORA_RANK + QK_ROPE_DIM),
        u("attention.value_length", KV_LORA_RANK),
        f("attention.layer_norm_rms_epsilon", RMS_EPS),
        f("attention.layer_norm_epsilon", NORM_EPS),
        u("attention.kv_lora_rank", KV_LORA_RANK),
        u("attention.key_length_mla", KEY_LENGTH_MLA),
        u("attention.value_length_mla", VALUE_LENGTH_MLA),
        u("rope.dimension_count", QK_ROPE_DIM),
        f("rope.freq_base", spec.rope_theta),
        (k("rope.scaling.type"), Meta::Str("yarn".to_string())),
        f("rope.scaling.factor", YARN_FACTOR),
        u("rope.scaling.original_context_length", YARN_ORIG_CTX),
        f("rope.scaling.yarn_log_multiplier", YARN_LOG_MUL),
        u("leading_dense_block_count", spec.dense_lead),
        u("expert_count", N_EXPERT),
        u("expert_used_count", N_USED),
        u("expert_feed_forward_length", NFF_EXP),
        u("expert_shared_count", N_EXPERT_SHARED),
        (k("expert_weights_norm"), Meta::Bool(true)),
        f("expert_weights_scale", 2.5),
        u("expert_gating_func", 2),
        u("attention.indexer.head_count", IX_N_HEAD),
        u("attention.indexer.key_length", IX_HEAD_SIZE),
        u("attention.indexer.top_k", spec.top_k),
        (
            k("attention.rope_pattern"),
            Meta::BoolArr(spec.rope_pattern.clone()),
        ),
        (
            k("attention.kv_source_map"),
            Meta::U32Arr(spec.kv_source_map.iter().map(|&v| v as u32).collect()),
        ),
        (
            k("attention.indexer.types"),
            Meta::U32Arr(spec.indexer_types.iter().map(|&b| u32::from(b)).collect()),
        ),
        f("final_logit_softcapping", spec.final_softcap),
        (
            "tokenizer.ggml.model".to_string(),
            Meta::Str("gpt2".to_string()),
        ),
        (
            "tokenizer.ggml.tokens".to_string(),
            Meta::StrArr(
                (0..VOCAB as u32)
                    .map(|i| token_text(i).to_string())
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.merges".to_string(),
            Meta::StrArr(Vec::new()),
        ),
        ("tokenizer.ggml.eos_token_id".to_string(), Meta::U32(2)),
        (
            "tokenizer.ggml.add_bos_token".to_string(),
            Meta::Bool(false),
        ),
    ];
    if spec.final_softcap == 0.0 {
        meta.retain(|(key, _)| key != &k("final_logit_softcapping"));
    }

    let w = Fill::Rand(0.25);
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.4)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
        TensorSpec::new("output.weight", vec![NE, VOCAB], w.clone()),
        TensorSpec::new(
            "rope_freqs.weight",
            vec![QK_ROPE_DIM / 2],
            Fill::Exact(spec.rope_freqs.clone()),
        ),
    ];

    for l in 0..n_layer {
        let mut t = |name: &str, shape: Vec<usize>, fill: Fill| {
            tensors.push(TensorSpec::new(format!("blk.{l}.{name}"), shape, fill));
        };
        let use_rope = spec.rope_pattern[l];
        let qk_nope = if use_rope {
            QK_NOPE_ROPE
        } else {
            KEY_LENGTH_MLA
        };
        let n_rot_l = if use_rope { QK_ROPE_DIM } else { 0 };

        t("attn_norm.weight", vec![NE], Fill::Gain);
        t(
            "attn_q.weight",
            vec![NE, N_HEAD * KEY_LENGTH_MLA],
            w.clone(),
        );
        if spec.kv_source_map[l] == l {
            t(
                "attn_kv_a_mqa.weight",
                vec![NE, KV_LORA_RANK + n_rot_l],
                w.clone(),
            );
            t("attn_kv_a_norm.weight", vec![KV_LORA_RANK], Fill::Gain);
        }
        t(
            "attn_k_b.weight",
            vec![qk_nope, KV_LORA_RANK, N_HEAD],
            w.clone(),
        );
        t(
            "attn_v_b.weight",
            vec![KV_LORA_RANK, VALUE_LENGTH_MLA, N_HEAD],
            w.clone(),
        );
        t(
            "attn_output.weight",
            vec![N_HEAD * VALUE_LENGTH_MLA, NE],
            w.clone(),
        );

        let (attn_s, attn_b) = if spec.attn_ssmax_identity {
            (vec![0.0; N_HEAD], vec![1.0; N_HEAD])
        } else {
            (
                vec![-0.45 + 0.1 * l as f32, 0.35, -0.25, 0.65],
                vec![0.85, 1.15, 0.55 - 0.05 * l as f32, 0.95],
            )
        };
        t("attn_ssmax.weight", vec![N_HEAD], Fill::Exact(attn_s));
        t("attn_ssmax.bias", vec![N_HEAD], Fill::Exact(attn_b));

        if spec.indexer_types[l] {
            t("indexer.q_norm.weight", vec![NE], Fill::Gain);
            let qb: Vec<f32> = (0..NE)
                .map(|i| 0.04 * (((i + l * 5) % 7) as f32 - 3.0))
                .collect();
            t("indexer.q_norm.bias", vec![NE], Fill::Exact(qb));
            t(
                "indexer.attn_q_b.weight",
                vec![NE, IX_N_HEAD * IX_HEAD_SIZE],
                Fill::Rand(0.35),
            );
            t(
                "indexer.attn_k.weight",
                vec![NE, IX_HEAD_SIZE],
                Fill::Rand(0.35),
            );
            t("indexer.k_norm.weight", vec![IX_HEAD_SIZE], Fill::Gain);
            let kb: Vec<f32> = (0..IX_HEAD_SIZE)
                .map(|i| 0.05 * (((i + l * 3) % 5) as f32 - 2.0))
                .collect();
            t("indexer.k_norm.bias", vec![IX_HEAD_SIZE], Fill::Exact(kb));
            let proj_w: Vec<f32> = (0..NE * IX_N_HEAD)
                .map(|i| 0.04 * (((i * 7 + l * 5) % 11) as f32 - 2.0))
                .collect();
            t(
                "indexer.proj.weight",
                vec![NE, IX_N_HEAD],
                Fill::Exact(proj_w),
            );

            let (ix_s, ix_b) = if spec.ix_ssmax_identity {
                (vec![0.0; IX_N_HEAD], vec![1.0; IX_N_HEAD])
            } else {
                (
                    vec![-0.55 - 0.05 * l as f32, 0.7],
                    vec![0.4, 0.9 - 0.05 * l as f32],
                )
            };
            t("indexer.ssmax.weight", vec![IX_N_HEAD], Fill::Exact(ix_s));
            t("indexer.ssmax.bias", vec![IX_N_HEAD], Fill::Exact(ix_b));
        }

        t("ffn_norm.weight", vec![NE], Fill::Gain);
        if l < spec.dense_lead {
            t("ffn_gate.weight", vec![NE, NFF], Fill::Rand(0.25));
            t("ffn_up.weight", vec![NE, NFF], Fill::Rand(0.25));
            t("ffn_down.weight", vec![NFF, NE], Fill::Rand(0.2));
        } else {
            t("ffn_gate_inp.weight", vec![NE, N_EXPERT], Fill::Rand(0.55));
            let exps_fill = if spec.quantize_exps {
                Fill::Quant(DType::Q8_0)
            } else {
                w.clone()
            };
            t(
                "ffn_gate_exps.weight",
                vec![NE, NFF_EXP, N_EXPERT],
                exps_fill.clone(),
            );
            t(
                "ffn_up_exps.weight",
                vec![NE, NFF_EXP, N_EXPERT],
                exps_fill.clone(),
            );
            t(
                "ffn_down_exps.weight",
                vec![NFF_EXP, NE, N_EXPERT],
                exps_fill,
            );
            t(
                "ffn_gate_shexp.weight",
                vec![NE, NFF_SHEXP],
                Fill::Rand(0.22),
            );
            t("ffn_up_shexp.weight", vec![NE, NFF_SHEXP], Fill::Rand(0.22));
            t(
                "ffn_down_shexp.weight",
                vec![NFF_SHEXP, NE],
                Fill::Rand(0.18),
            );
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
        .expect("synthetic mistral-large4 load")
        .prefill_logits_cpu(prompt)
        .expect("cpu prefill")
}

/// Independent analytical f32 reference matching `mistral-large4.cpp`: lite `attn_q`,
/// per-head SSMax on attention Q and indexer Q, mixed RoPE/NoPE with zero-padded tails,
/// `kv_source_map`, full/shared indexer with `LayerNorm(eps=NORM_EPS)` and NORM RoPE,
/// `rope_freqs.weight` + YaRN ramp with raw `yarn_log_multiplier`, plain `1/sqrt(KEY_LENGTH_MLA)`,
/// leading dense SiLU, sigmoid MoE without `exp_probs_b`, and `final_logit_softcapping`.
fn analytical_mistral_large4_forward(tmp: &TempGguf, prompt: &[u32], spec: &ModelSpec) -> Vec<f32> {
    use infr_core::WeightSource;
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open gguf");
    let tensor = |name: &str| -> Vec<f32> {
        let info = g
            .tensors()
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("missing {name}"));
        let bytes = g.tensor_bytes_arc(name).expect("read bytes");
        infr_gguf::dequant::dequant_block(info.dtype, &bytes).expect("dequant")
    };
    let rms_norm = |x: &[f32], w: &[f32]| -> Vec<f32> {
        let n = w.len();
        let ss = x.iter().map(|&v| v * v).sum::<f32>() / n as f32;
        let inv = 1.0 / (ss + RMS_EPS).sqrt();
        (0..n).map(|i| x[i] * inv * w[i]).collect()
    };
    let layer_norm = |x: &[f32], w: &[f32], b: &[f32]| -> Vec<f32> {
        let n = w.len();
        let mean = x.iter().sum::<f32>() / n as f32;
        let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
        let inv = 1.0 / (var + NORM_EPS).sqrt();
        (0..n).map(|i| (x[i] - mean) * inv * w[i] + b[i]).collect()
    };
    let linear = |x: &[f32], w: &[f32], in_f: usize, out_f: usize| -> Vec<f32> {
        (0..out_f)
            .map(|o| {
                let row = &w[o * in_f..(o + 1) * in_f];
                row.iter().zip(x).map(|(&wi, &xi)| wi * xi).sum()
            })
            .collect()
    };
    let rope_freqs = tensor("rope_freqs.weight");
    let combined_ff: Vec<f32> = {
        let hi = (QK_ROPE_DIM - 1) as i64;
        let corr_dim = |beta: f32| {
            (QK_ROPE_DIM as f32) * (YARN_ORIG_CTX as f32 / (beta * std::f32::consts::TAU)).ln()
                / (2.0 * spec.rope_theta.ln())
        };
        let start = (corr_dim(32.0).floor() as i64).clamp(0, hi);
        let end = (corr_dim(1.0).ceil() as i64).clamp(0, hi);
        let span = ((end - start) as f32).max(0.001);
        let freq_scale = 1.0 / YARN_FACTOR;
        (0..(QK_ROPE_DIM / 2))
            .map(|p| {
                let ramp = 1.0 - (((p as f32) - start as f32) / span).clamp(0.0, 1.0);
                let eff_scale = freq_scale + (1.0 - freq_scale) * ramp;
                rope_freqs[p] / eff_scale
            })
            .collect()
    };
    let get_mscale = |m: f32| 0.1 * m * infr_core::math::ln(YARN_FACTOR) + 1.0;
    let mscale = get_mscale(1.0) / get_mscale(YARN_LOG_MUL);
    let rope_norm = |x: &mut [f32], pos: usize| {
        for p in 0..(QK_ROPE_DIM / 2) {
            let freq = spec.rope_theta.powf(-2.0 * p as f32 / QK_ROPE_DIM as f32) / combined_ff[p];
            let angle = pos as f32 * freq;
            let (sin, cos) = angle.sin_cos();
            let a = x[2 * p];
            let b = x[2 * p + 1];
            x[2 * p] = (a * cos - b * sin) * mscale;
            x[2 * p + 1] = (a * sin + b * cos) * mscale;
        }
    };
    let ssmax_factor =
        |s: f32, b: f32, pos: usize| -> f32 { s * infr_core::math::ln((pos + 1) as f32) + b };
    let silu = |x: f32| x / (1.0 + (-x).exp());
    let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());

    let tok_embd = tensor("token_embd.weight");
    let out_norm = tensor("output_norm.weight");
    let out_w = tensor("output.weight");

    let mut hidden: Vec<Vec<f32>> = prompt
        .iter()
        .map(|&id| {
            let s = id as usize * NE;
            tok_embd[s..s + NE].to_vec()
        })
        .collect();

    let n_layer = spec.rope_pattern.len();
    let mla_scale = 1.0 / (KEY_LENGTH_MLA as f32).sqrt();
    let mut prev_masks: Vec<Vec<f32>> = Vec::new();
    type LayerKv = (Vec<Vec<f32>>, Vec<Vec<f32>>);
    let mut layer_kv: Vec<Option<LayerKv>> = vec![None; n_layer];

    for l in 0..n_layer {
        let use_rope = spec.rope_pattern[l];
        let qk_nope = if use_rope {
            QK_NOPE_ROPE
        } else {
            KEY_LENGTH_MLA
        };
        let n_rot_l = if use_rope { QK_ROPE_DIM } else { 0 };
        let kv_src = spec.kv_source_map[l];

        let attn_norm = tensor(&format!("blk.{l}.attn_norm.weight"));
        let wq = tensor(&format!("blk.{l}.attn_q.weight"));
        let wk_b = tensor(&format!("blk.{l}.attn_k_b.weight"));
        let wv_b = tensor(&format!("blk.{l}.attn_v_b.weight"));
        let wo = tensor(&format!("blk.{l}.attn_output.weight"));
        let attn_ss_s = tensor(&format!("blk.{l}.attn_ssmax.weight"));
        let attn_ss_b = tensor(&format!("blk.{l}.attn_ssmax.bias"));
        let ffn_norm = tensor(&format!("blk.{l}.ffn_norm.weight"));

        let mut xns = Vec::with_capacity(prompt.len());
        let mut q_heads_all = Vec::with_capacity(prompt.len());

        for (pos, h) in hidden.iter().enumerate() {
            let xn = rms_norm(h, &attn_norm);
            let q_raw = linear(&xn, &wq, NE, N_HEAD * KEY_LENGTH_MLA);
            let mut q_heads = Vec::with_capacity(N_HEAD);
            for head in 0..N_HEAD {
                let qh = &q_raw[head * KEY_LENGTH_MLA..(head + 1) * KEY_LENGTH_MLA];
                let q_nope = &qh[..qk_nope];
                let mut q_abs = vec![0.0f32; KV_LORA_RANK];
                let wk_head = &wk_b[head * KV_LORA_RANK * qk_nope..];
                for j in 0..KV_LORA_RANK {
                    let row = &wk_head[j * qk_nope..(j + 1) * qk_nope];
                    q_abs[j] = row.iter().zip(q_nope).map(|(&a, &b)| a * b).sum();
                }
                let mut q_pe = if use_rope {
                    let mut p = qh[qk_nope..].to_vec();
                    rope_norm(&mut p, pos);
                    p
                } else {
                    vec![0.0; QK_ROPE_DIM]
                };
                let fac = ssmax_factor(attn_ss_s[head], attn_ss_b[head], pos);
                for v in &mut q_abs {
                    *v *= fac;
                }
                for v in &mut q_pe {
                    *v *= fac;
                }
                q_heads.push((q_abs, q_pe));
            }
            xns.push(xn);
            q_heads_all.push(q_heads);
        }

        let masks: Vec<Vec<f32>> = if spec.indexer_types[l] {
            let ix_qn = tensor(&format!("blk.{l}.indexer.q_norm.weight"));
            let ix_qnb = tensor(&format!("blk.{l}.indexer.q_norm.bias"));
            let ix_qb = tensor(&format!("blk.{l}.indexer.attn_q_b.weight"));
            let ix_k_w = tensor(&format!("blk.{l}.indexer.attn_k.weight"));
            let ix_kn = tensor(&format!("blk.{l}.indexer.k_norm.weight"));
            let ix_knb = tensor(&format!("blk.{l}.indexer.k_norm.bias"));
            let ix_proj = tensor(&format!("blk.{l}.indexer.proj.weight"));
            let ix_ss_s = tensor(&format!("blk.{l}.indexer.ssmax.weight"));
            let ix_ss_b = tensor(&format!("blk.{l}.indexer.ssmax.bias"));
            let ix_scale = 1.0 / ((IX_HEAD_SIZE * IX_N_HEAD) as f32).sqrt();

            let mut ix_ks = Vec::with_capacity(prompt.len());
            let mut ix_qs = Vec::with_capacity(prompt.len());
            let mut ix_ws = Vec::with_capacity(prompt.len());
            for (pos, xn) in xns.iter().enumerate() {
                let mut k = layer_norm(&linear(xn, &ix_k_w, NE, IX_HEAD_SIZE), &ix_kn, &ix_knb);
                if use_rope {
                    rope_norm(&mut k[..QK_ROPE_DIM], pos);
                }
                let qn = layer_norm(xn, &ix_qn, &ix_qnb);
                let mut q = linear(&qn, &ix_qb, NE, IX_N_HEAD * IX_HEAD_SIZE);
                for h in 0..IX_N_HEAD {
                    let fac = ssmax_factor(ix_ss_s[h], ix_ss_b[h], pos);
                    let qh = &mut q[h * IX_HEAD_SIZE..(h + 1) * IX_HEAD_SIZE];
                    for v in qh.iter_mut() {
                        *v *= fac;
                    }
                    if use_rope {
                        rope_norm(&mut qh[..QK_ROPE_DIM], pos);
                    }
                }
                let w: Vec<f32> = linear(xn, &ix_proj, NE, IX_N_HEAD)
                    .into_iter()
                    .map(|v| v * ix_scale)
                    .collect();
                ix_ks.push(k);
                ix_qs.push(q);
                ix_ws.push(w);
            }
            let mut layer_masks = Vec::with_capacity(prompt.len());
            for pos in 0..prompt.len() {
                let kv_len = pos + 1;
                let mut scores = Vec::with_capacity(kv_len);
                for (kp, ix_k_row) in ix_ks.iter().enumerate().take(kv_len) {
                    let mut s = 0.0f32;
                    for h in 0..IX_N_HEAD {
                        let qh = &ix_qs[pos][h * IX_HEAD_SIZE..(h + 1) * IX_HEAD_SIZE];
                        let dot: f32 = qh.iter().zip(ix_k_row).map(|(&a, &b)| a * b).sum();
                        s += ix_ws[pos][h] * dot.max(0.0);
                    }
                    scores.push((kp, s));
                }
                let mut order = scores;
                order.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.0.cmp(&b.0))
                });
                let keep = spec.top_k.min(kv_len);
                let mut mask = vec![f32::NEG_INFINITY; kv_len];
                for &(idx, _) in &order[..keep] {
                    mask[idx] = 0.0;
                }
                layer_masks.push(mask);
            }
            prev_masks.clone_from(&layer_masks);
            layer_masks
        } else {
            prev_masks.clone()
        };

        if kv_src == l {
            let wkv_a = tensor(&format!("blk.{l}.attn_kv_a_mqa.weight"));
            let kv_a_norm = tensor(&format!("blk.{l}.attn_kv_a_norm.weight"));
            let mut k_latents = Vec::with_capacity(prompt.len());
            let mut k_pes = Vec::with_capacity(prompt.len());
            for (pos, xn) in xns.iter().enumerate() {
                let kv_raw = linear(xn, &wkv_a, NE, KV_LORA_RANK + n_rot_l);
                let k_lat = rms_norm(&kv_raw[..KV_LORA_RANK], &kv_a_norm);
                let k_pe = if use_rope {
                    let mut p = kv_raw[KV_LORA_RANK..].to_vec();
                    rope_norm(&mut p, pos);
                    p
                } else {
                    vec![0.0; QK_ROPE_DIM]
                };
                k_latents.push(k_lat);
                k_pes.push(k_pe);
            }
            layer_kv[l] = Some((k_latents, k_pes));
        }

        let (k_latents, k_pes) = layer_kv[kv_src]
            .as_ref()
            .expect("source KV layer must precede consumer");

        let is_moe = l >= spec.dense_lead;
        for pos in 0..prompt.len() {
            let mut attn_out = vec![0.0f32; N_HEAD * VALUE_LENGTH_MLA];
            for head in 0..N_HEAD {
                let (q_abs, q_pe) = &q_heads_all[pos][head];
                let mut scores: Vec<f32> = (0..=pos)
                    .map(|kp| {
                        let dot_abs: f32 =
                            q_abs.iter().zip(&k_latents[kp]).map(|(&a, &b)| a * b).sum();
                        let dot_pe: f32 = q_pe.iter().zip(&k_pes[kp]).map(|(&a, &b)| a * b).sum();
                        (dot_abs + dot_pe) * mla_scale + masks[pos][kp]
                    })
                    .collect();
                let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_e = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                let mut v_lat = vec![0.0f32; KV_LORA_RANK];
                for (kp, &w_p) in scores.iter().enumerate() {
                    let prob = w_p / sum_e;
                    for j in 0..KV_LORA_RANK {
                        v_lat[j] += prob * k_latents[kp][j];
                    }
                }
                let wv_head = &wv_b[head * VALUE_LENGTH_MLA * KV_LORA_RANK..];
                for v in 0..VALUE_LENGTH_MLA {
                    let row = &wv_head[v * KV_LORA_RANK..(v + 1) * KV_LORA_RANK];
                    attn_out[head * VALUE_LENGTH_MLA + v] =
                        row.iter().zip(&v_lat).map(|(&a, &b)| a * b).sum();
                }
            }
            let sa = linear(&attn_out, &wo, N_HEAD * VALUE_LENGTH_MLA, NE);
            let ffn_inp: Vec<f32> = hidden[pos].iter().zip(&sa).map(|(&a, &b)| a + b).collect();
            let fn_x = rms_norm(&ffn_inp, &ffn_norm);

            let ffn_out = if !is_moe {
                let wg = tensor(&format!("blk.{l}.ffn_gate.weight"));
                let wu = tensor(&format!("blk.{l}.ffn_up.weight"));
                let wd = tensor(&format!("blk.{l}.ffn_down.weight"));
                let g_proj = linear(&fn_x, &wg, NE, NFF);
                let u_proj = linear(&fn_x, &wu, NE, NFF);
                let act: Vec<f32> = g_proj
                    .iter()
                    .zip(&u_proj)
                    .map(|(&gv, &uv)| silu(gv) * uv)
                    .collect();
                linear(&act, &wd, NFF, NE)
            } else {
                let router = tensor(&format!("blk.{l}.ffn_gate_inp.weight"));
                let gate_exps = tensor(&format!("blk.{l}.ffn_gate_exps.weight"));
                let up_exps = tensor(&format!("blk.{l}.ffn_up_exps.weight"));
                let down_exps = tensor(&format!("blk.{l}.ffn_down_exps.weight"));

                let r_logits = linear(&fn_x, &router, NE, N_EXPERT);
                let probs: Vec<f32> = r_logits.iter().copied().map(sigmoid).collect();
                let mut order: Vec<usize> = (0..N_EXPERT).collect();
                order.sort_by(|&a, &b| {
                    probs[b]
                        .partial_cmp(&probs[a])
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.cmp(&b))
                });
                let picked = &order[..N_USED];
                let mut w: Vec<f32> = picked.iter().map(|&e| probs[e]).collect();
                let sum = w.iter().sum::<f32>().max(2.0f32.powi(-14));
                for wi in &mut w {
                    *wi = (*wi / sum) * 2.5;
                }

                let mut moe_out = vec![0.0f32; NE];
                for (&e, &we) in picked.iter().zip(&w) {
                    let base = e * NFF_EXP * NE;
                    let ge = &gate_exps[base..base + NFF_EXP * NE];
                    let ue = &up_exps[base..base + NFF_EXP * NE];
                    let de = &down_exps[base..base + NFF_EXP * NE];
                    let g_proj = linear(&fn_x, ge, NE, NFF_EXP);
                    let u_proj = linear(&fn_x, ue, NE, NFF_EXP);
                    let act: Vec<f32> = g_proj
                        .iter()
                        .zip(&u_proj)
                        .map(|(&gv, &uv)| silu(gv) * uv)
                        .collect();
                    let d_proj = linear(&act, de, NFF_EXP, NE);
                    for i in 0..NE {
                        moe_out[i] += we * d_proj[i];
                    }
                }

                let sg = tensor(&format!("blk.{l}.ffn_gate_shexp.weight"));
                let su = tensor(&format!("blk.{l}.ffn_up_shexp.weight"));
                let sd = tensor(&format!("blk.{l}.ffn_down_shexp.weight"));
                let g_proj = linear(&fn_x, &sg, NE, NFF_SHEXP);
                let u_proj = linear(&fn_x, &su, NE, NFF_SHEXP);
                let act: Vec<f32> = g_proj
                    .iter()
                    .zip(&u_proj)
                    .map(|(&gv, &uv)| silu(gv) * uv)
                    .collect();
                let sh_out = linear(&act, &sd, NFF_SHEXP, NE);
                for i in 0..NE {
                    moe_out[i] += sh_out[i];
                }
                moe_out
            };

            for d in 0..NE {
                hidden[pos][d] = ffn_inp[d] + ffn_out[d];
            }
        }
    }

    let last = rms_norm(hidden.last().expect("non-empty"), &out_norm);
    let mut logits = linear(&last, &out_w, NE, VOCAB);
    if spec.final_softcap > 0.0 {
        for v in &mut logits {
            *v = spec.final_softcap * (*v / spec.final_softcap).tanh();
        }
    }
    logits
}

#[test]
fn mistral_large4_parses_configs() {
    let tmp = TempGguf::write("ml4-parse-mixed", &mistral_large4_model(&mixed_spec()));
    let model = load(&tmp, ORACLE_KV).expect("mixed mistral-large4 load");
    let cfg = model.config();
    assert!(cfg.mistral_large4 && cfg.deepseek2 && cfg.is_lite && cfg.rope_freq_factors);
    assert_eq!(cfg.rope_pattern, vec![true, false, true, false, true]);
    assert_eq!(cfg.kv_source_map, vec![0, 1, 0, 1, 0]);
    assert_eq!(cfg.indexer_types, vec![true, false, true, true, false]);
    assert_eq!(cfg.final_softcap, FINAL_SOFTCAP);
    assert_eq!(cfg.norm_eps, NORM_EPS);
    assert_eq!(cfg.rope_yarn_log_mul, YARN_LOG_MUL);
}

#[test]
fn mistral_large4_uniform_cpu_matches_llama_cpp() {
    let model = mistral_large4_model(&uniform_spec());
    for (prompt, fixture) in PROMPTS.into_iter().zip(UNIFORM_FIXTURES) {
        let (tokens, want) = llama_fixture::read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "{fixture} is for another prompt");
        assert_eq!(want.len(), VOCAB, "{fixture} is for another vocabulary");
        let got = cpu_logits("ml4-uniform-oracle", &model, prompt);
        let err = max_abs_diff(&want, &got);
        println!(
            "synthetic mistral-large4 uniform at {} tokens, cpu-vs-llama.cpp max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "infr's CPU misses llama.cpp by {err} at {} tokens (uniform)",
            prompt.len()
        );
    }
}

#[test]
fn mistral_large4_mixed_cpu_matches_llama_cpp() {
    let model = mistral_large4_model(&mixed_spec());
    for (prompt, fixture) in PROMPTS.into_iter().zip(MIXED_FIXTURES) {
        let (tokens, want) = llama_fixture::read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "{fixture} is for another prompt");
        assert_eq!(want.len(), VOCAB, "{fixture} is for another vocabulary");
        let got = cpu_logits("ml4-mixed-oracle", &model, prompt);
        let err = max_abs_diff(&want, &got);
        println!(
            "synthetic mistral-large4 mixed at {} tokens, cpu-vs-llama.cpp max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "infr's CPU misses llama.cpp by {err} at {} tokens (mixed)",
            prompt.len()
        );
    }
}

#[test]
fn mistral_large4_matches_analytical_forward() {
    for (tag, spec) in [
        ("uniform", uniform_spec()),
        ("mixed", mixed_spec()),
        (
            "identity-ssmax-no-softcap",
            ModelSpec {
                attn_ssmax_identity: true,
                ix_ssmax_identity: true,
                final_softcap: 0.0,
                ..mixed_spec()
            },
        ),
    ] {
        let model = mistral_large4_model(&spec);
        let tmp = TempGguf::write(&format!("ml4-ana-{tag}"), &model);
        let want = analytical_mistral_large4_forward(&tmp, LONG_PROMPT, &spec);
        let got = load(&tmp, ORACLE_KV)
            .expect("load")
            .prefill_logits_cpu(LONG_PROMPT)
            .expect("prefill");
        let err = max_abs_diff(&want, &got);
        println!("mistral-large4 analytical {tag}: max|diff| = {err:e}");
        assert!(
            err < ORACLE_MAX_ABS,
            "analytical reference {tag} diverged by {err}"
        );
    }
}

#[test]
fn mistral_large4_planted_ablations_move_logits() {
    let base_spec = mixed_spec();
    let base_logits = cpu_logits(
        "ml4-ablation-base",
        &mistral_large4_model(&base_spec),
        LONG_PROMPT,
    );

    // 1. Attention SSMax (identity vs learned negative/positive scales).
    let attn_ss_id = cpu_logits(
        "ml4-ablation-attn-ssmax",
        &mistral_large4_model(&ModelSpec {
            attn_ssmax_identity: true,
            ..base_spec.clone()
        }),
        LONG_PROMPT,
    );
    assert!(max_abs_diff(&base_logits, &attn_ss_id) > 1e-2);

    // 2. Indexer SSMax (identity vs negative/positive scales affecting top-k selection).
    let ix_ss_id = cpu_logits(
        "ml4-ablation-ix-ssmax",
        &mistral_large4_model(&ModelSpec {
            ix_ssmax_identity: true,
            ..base_spec.clone()
        }),
        LONG_PROMPT,
    );
    assert!(max_abs_diff(&base_logits, &ix_ss_id) > 1e-2);

    // 3. Learned `rope_freqs.weight` vs unit `[1.0; ...]`.
    let unit_rf = cpu_logits(
        "ml4-ablation-rope-freqs",
        &mistral_large4_model(&ModelSpec {
            rope_freqs: vec![1.0; QK_ROPE_DIM / 2],
            ..base_spec.clone()
        }),
        LONG_PROMPT,
    );
    assert!(max_abs_diff(&base_logits, &unit_rf) > 1e-2);

    // 4. `final_logit_softcapping`: verify exact `cap * tanh(raw / cap)` relationship.
    let uncap_logits = cpu_logits(
        "ml4-ablation-uncap",
        &mistral_large4_model(&ModelSpec {
            final_softcap: 0.0,
            ..base_spec.clone()
        }),
        LONG_PROMPT,
    );
    assert!(max_abs_diff(&base_logits, &uncap_logits) > 1e-2);
    let expected_capped: Vec<f32> = uncap_logits
        .iter()
        .map(|&v| FINAL_SOFTCAP * (v / FINAL_SOFTCAP).tanh())
        .collect();
    assert!(max_abs_diff(&base_logits, &expected_capped) < 1e-5);

    // 5. All-NoPE layers are bit-invariant to `rope.freq_base`, whereas RoPE layers move.
    let nope_spec = ModelSpec {
        rope_pattern: vec![false, false, false],
        kv_source_map: vec![0, 1, 2],
        indexer_types: vec![true, true, true],
        ..uniform_spec()
    };
    let nope_a = cpu_logits(
        "ml4-nope-theta-a",
        &mistral_large4_model(&nope_spec),
        LONG_PROMPT,
    );
    let nope_b = cpu_logits(
        "ml4-nope-theta-b",
        &mistral_large4_model(&ModelSpec {
            rope_theta: 500_000.0,
            ..nope_spec
        }),
        LONG_PROMPT,
    );
    assert_eq!(
        max_abs_diff(&nope_a, &nope_b),
        0.0,
        "all-NoPE model must ignore rope.freq_base"
    );
    let rope_theta_b = cpu_logits(
        "ml4-rope-theta-b",
        &mistral_large4_model(&ModelSpec {
            rope_theta: 500_000.0,
            ..base_spec.clone()
        }),
        LONG_PROMPT,
    );
    assert!(max_abs_diff(&base_logits, &rope_theta_b) > 1e-2);

    // 6. Shared indexer layers: match all-full when `top_k >= kv_len`, diverge when `top_k < kv_len`.
    let shared_spec = ModelSpec {
        rope_pattern: vec![true, true, true, true],
        kv_source_map: vec![0, 1, 2, 3],
        indexer_types: vec![true, false, true, false],
        ..uniform_spec()
    };
    let allfull_spec = ModelSpec {
        indexer_types: vec![true, true, true, true],
        ..shared_spec.clone()
    };
    let unres_shared = cpu_logits(
        "ml4-ix-unres-shared",
        &mistral_large4_model(&ModelSpec {
            top_k: UNRESTRICTED_TOP_K,
            ..shared_spec.clone()
        }),
        LONG_PROMPT,
    );
    let unres_full = cpu_logits(
        "ml4-ix-unres-full",
        &mistral_large4_model(&ModelSpec {
            top_k: UNRESTRICTED_TOP_K,
            ..allfull_spec.clone()
        }),
        LONG_PROMPT,
    );
    assert!(
        max_abs_diff(&unres_shared, &unres_full) < 1e-5,
        "unrestricted shared vs full indexer diverged"
    );
    let res_shared = cpu_logits(
        "ml4-ix-res-shared",
        &mistral_large4_model(&shared_spec),
        LONG_PROMPT,
    );
    let res_full = cpu_logits(
        "ml4-ix-res-full",
        &mistral_large4_model(&allfull_spec),
        LONG_PROMPT,
    );
    assert!(max_abs_diff(&res_shared, &res_full) > 1e-2);

    // 7. `kv_source_map` mechanism proof: zero layer 0's `attn_output.weight` so layer 0 cannot
    // affect later layers via its residual output, then perturb `blk.0.attn_kv_a_mqa.weight`.
    // Without KV sharing (independent [0, 1, 2]), perturbation gives 0.0 diff; with sharing
    // ([0, 1, 0]), downstream logits move.
    let zero_out0 = |m: &mut SyntheticModel| {
        for t in &mut m.tensors {
            if t.name == "blk.0.attn_output.weight" {
                t.fill = Fill::Exact(vec![0.0; t.numel()]);
            }
        }
    };
    let perturb_kv0 = |m: &mut SyntheticModel| {
        for t in &mut m.tensors {
            if t.name == "blk.0.attn_kv_a_mqa.weight" {
                t.fill = Fill::Exact(vec![0.15; t.numel()]);
            }
        }
    };

    let indep_spec = ModelSpec {
        rope_pattern: vec![true, true, true],
        kv_source_map: vec![0, 1, 2],
        indexer_types: vec![true, true, true],
        ..uniform_spec()
    };
    let mut indep_a = mistral_large4_model(&indep_spec);
    zero_out0(&mut indep_a);
    let mut indep_b = mistral_large4_model(&indep_spec);
    zero_out0(&mut indep_b);
    perturb_kv0(&mut indep_b);
    let indep_diff = max_abs_diff(
        &cpu_logits("ml4-kv-indep-a", &indep_a, LONG_PROMPT),
        &cpu_logits("ml4-kv-indep-b", &indep_b, LONG_PROMPT),
    );
    assert_eq!(indep_diff, 0.0);

    let kv_share_spec = ModelSpec {
        kv_source_map: vec![0, 1, 0],
        ..indep_spec
    };
    let mut share_a = mistral_large4_model(&kv_share_spec);
    zero_out0(&mut share_a);
    let mut share_b = mistral_large4_model(&kv_share_spec);
    zero_out0(&mut share_b);
    perturb_kv0(&mut share_b);
    let share_diff = max_abs_diff(
        &cpu_logits("ml4-kv-share-a", &share_a, LONG_PROMPT),
        &cpu_logits("ml4-kv-share-b", &share_b, LONG_PROMPT),
    );
    println!("mistral-large4 kv_source_map planted KV perturbation: max|diff| = {share_diff:e}");
    assert!(
        share_diff > 1e-2,
        "shared KV perturbation did not reach downstream layers: {share_diff}"
    );
}

#[test]
fn mistral_large4_cpu_rows_give_the_same_bits_in_any_chunks() {
    let prompt: Vec<u32> = (0..16).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
    for (tag, spec) in [
        (
            "uniform",
            ModelSpec {
                quantize_exps: true,
                ..uniform_spec()
            },
        ),
        (
            "mixed",
            ModelSpec {
                quantize_exps: true,
                ..mixed_spec()
            },
        ),
    ] {
        let mut model = mistral_large4_model(&spec);
        for (k, v) in &mut model.meta {
            if k == "tokenizer.ggml.eos_token_id" {
                *v = Meta::U32(VOCAB as u32);
            }
        }
        let tmp = TempGguf::write(&format!("ml4-rows-{tag}"), &model);
        let load_fn = |cfg| {
            infr_llama::SeamModel::load_with(tmp.path(), None, cfg).expect("synthetic model load")
        };
        row_identity::assert_row_count_identity(
            &format!("synthetic mistral-large4 {tag}"),
            &load_fn,
            &infr_llama::EngineConfig::default(),
            &prompt,
            4,
            &[5, 3, 2, 1],
        );
    }
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn mistral_large4_vulkan_matches_cpu() {
    let Some(_vk) = infr_testkit::gpu_or_skip(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    for (label, spec) in [("uniform", uniform_spec()), ("mixed", mixed_spec())] {
        let model = mistral_large4_model(&spec);
        let tmp = TempGguf::write(&format!("ml4-vk-{label}"), &model);
        let mut cfg = kv_config("f16");
        cfg.kernels.cpu.reference = true;
        cfg.prof.ops = infr_testkit::env_config().prof.ops;
        let loaded = infr_llama::SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(cfg))
            .expect("synthetic mistral-large4 load");
        for prompt in PROMPTS {
            let want = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
            let got = loaded
                .prefill_logits_vulkan(prompt)
                .expect("vulkan prefill");
            let err = max_abs_diff(&want, &got);
            println!(
                "synthetic mistral-large4 {label} at {} tokens, vulkan-vs-cpu max |logit diff| \
                 {err:e}",
                prompt.len()
            );
            assert!(
                err < VULKAN_MAX_ABS,
                "Vulkan misses the CPU by {err} on {label} ({} tokens)",
                prompt.len()
            );
        }

        // Multi-step decode via persistent Vulkan session against CPU greedy decode.
        let mut cpu_ids = Vec::new();
        loaded
            .generate_cpu_ids(LONG_PROMPT, 4, |id| cpu_ids.push(id))
            .expect("cpu generate");
        let mut session = loaded.vulkan_session(64).expect("vulkan session");
        let mut vk_ids = Vec::new();
        loaded
            .generate_vulkan_session_ids(&mut session, LONG_PROMPT, 4, |id| vk_ids.push(id))
            .expect("vulkan session generate");
        assert_eq!(
            vk_ids, cpu_ids,
            "mistral-large4 {label} Vulkan decode ids differ from CPU"
        );
    }
}

#[test]
#[ignore = "recomputes the llama.cpp fixtures: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn mistral_large4_regenerate_llama_cpp_fixtures() {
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
    for (label, spec, fixtures) in [
        ("uniform", uniform_spec(), UNIFORM_FIXTURES),
        ("mixed", mixed_spec(), MIXED_FIXTURES),
    ] {
        let model = mistral_large4_model(&spec);
        let tmp = TempGguf::write(&format!("ml4-oracle-regen-{label}"), &model);
        for (prompt, fixture) in PROMPTS.into_iter().zip(fixtures) {
            let text: String = prompt.iter().map(|&i| token_text(i)).collect();
            let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &text, &args);
            assert_eq!(tokens, prompt, "llama.cpp read the prompt as other ids");
            assert_eq!(logits.len(), VOCAB);
            let ours = cpu_logits(&format!("ml4-regen-{label}"), &model, prompt);
            let mut out = format!(
                "# llama.cpp logits for the synthetic mistral-large4 ({label}) of \
                 synthetic_mistral_large4.rs\n\
                 # at the last position of its prompt, one per vocabulary id.\n\
                 # llama.cpp {version}, on the CPU (`--device none`).\n\
                 # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
                 #   -p infr-llama --test synthetic_mistral_large4 -- --ignored \\\n\
                 #   mistral_large4_regenerate_llama_cpp_fixtures\n\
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
