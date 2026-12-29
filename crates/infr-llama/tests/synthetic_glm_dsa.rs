//! Synthetic-GGUF harness for `glm-dsa` (Z.ai GLM-5 / GLM-5.2): absorbed MLA with mandatory
//! `q_lora_rank`, DSA lightning indexer with NORM RoPE (`[rope | nope]`) and `f_norm_eps = 0.0`,
//! per-layer `attention.indexer.types` (`full` vs `shared` mask-reusing layers), leading dense
//! SiLU blocks, default-sigmoid MoE with optional `exp_probs_b.bias` + ungated shared expert,
//! optional `output.weight` fallback, and skipped trailing NextN/MTP blocks.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_glm_dsa
//! cargo test -p infr-llama --test synthetic_glm_dsa -- --include-ignored   # + Vulkan
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_glm_dsa -- --ignored \
//!     glm_dsa_regenerate_llama_cpp_fixtures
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

const Q_LORA_RANK: usize = 16;
const KV_LORA_RANK: usize = 16;
const QK_ROPE_DIM: usize = 8;
const KEY_LENGTH_MLA: usize = 24;
const VALUE_LENGTH_MLA: usize = 16;
const QK_NOPE_DIM: usize = KEY_LENGTH_MLA - QK_ROPE_DIM;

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
const YARN_FACTOR: f32 = 40.0;
const YARN_ORIG_CTX: usize = 64;

const SHORT_PROMPT: &[u32] = &[3];
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61];
const PROMPTS: [&[u32]; 2] = [SHORT_PROMPT, LONG_PROMPT];

const FULL_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_glm_dsa_full_short_llama_cpp.txt",
    "tests/fixtures/synthetic_glm_dsa_full_llama_cpp.txt",
];
const SHARED_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_glm_dsa_shared_short_llama_cpp.txt",
    "tests/fixtures/synthetic_glm_dsa_shared_llama_cpp.txt",
];

const ORACLE_MAX_ABS: f32 = 1e-4;
const ORACLE_KV: &str = "f32";

#[derive(Clone)]
struct ModelSpec {
    indexer_types: Vec<bool>,
    explicit_indexer_types: bool,
    n_ctx_train: usize,
    dense_lead: usize,
    top_k: usize,
    include_shared_ix_tensors: bool,
    tied_output: bool,
    quantize_exps: bool,
}

fn full_spec() -> ModelSpec {
    ModelSpec {
        indexer_types: vec![true, true, true],
        explicit_indexer_types: false,
        n_ctx_train: 128,
        dense_lead: 1,
        top_k: IX_TOP_K,
        include_shared_ix_tensors: false,
        tied_output: false,
        quantize_exps: false,
    }
}

fn shared_spec() -> ModelSpec {
    ModelSpec {
        indexer_types: vec![true, false, true, false, false],
        explicit_indexer_types: true,
        n_ctx_train: 128,
        dense_lead: 1,
        top_k: IX_TOP_K,
        include_shared_ix_tensors: false,
        tied_output: false,
        quantize_exps: false,
    }
}

fn glm_dsa_model(spec: &ModelSpec) -> SyntheticModel {
    let n_layer = spec.indexer_types.len();
    let k = |key: &str| format!("glm-dsa.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let f = |key: &str, v: f32| (k(key), Meta::F32(v));

    let mut meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("glm-dsa".to_string()),
        ),
        u("block_count", n_layer),
        u("context_length", spec.n_ctx_train),
        u("embedding_length", NE),
        u("feed_forward_length", NFF),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", 1),
        u("attention.key_length", KV_LORA_RANK + QK_ROPE_DIM),
        u("attention.value_length", KV_LORA_RANK),
        f("attention.layer_norm_rms_epsilon", RMS_EPS),
        u("attention.q_lora_rank", Q_LORA_RANK),
        u("attention.kv_lora_rank", KV_LORA_RANK),
        u("attention.key_length_mla", KEY_LENGTH_MLA),
        u("attention.value_length_mla", VALUE_LENGTH_MLA),
        u("rope.dimension_count", QK_ROPE_DIM),
        f("rope.freq_base", ROPE_THETA),
        (k("rope.scaling.type"), Meta::Str("yarn".to_string())),
        f("rope.scaling.factor", YARN_FACTOR),
        u("rope.scaling.original_context_length", YARN_ORIG_CTX),
        u("leading_dense_block_count", spec.dense_lead),
        u("expert_count", N_EXPERT),
        u("expert_used_count", N_USED),
        u("expert_feed_forward_length", NFF_EXP),
        u("expert_shared_count", N_EXPERT_SHARED),
        (k("expert_weights_norm"), Meta::Bool(true)),
        f("expert_weights_scale", 2.5),
        u("attention.indexer.head_count", IX_N_HEAD),
        u("attention.indexer.key_length", IX_HEAD_SIZE),
        u("attention.indexer.top_k", spec.top_k),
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
    if spec.explicit_indexer_types {
        meta.push((
            k("attention.indexer.types"),
            Meta::U32Arr(spec.indexer_types.iter().map(|&b| u32::from(b)).collect()),
        ));
    }

    let w = Fill::Rand(0.25);
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.4)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
    ];
    if !spec.tied_output {
        tensors.push(TensorSpec::new("output.weight", vec![NE, VOCAB], w.clone()));
    }
    for l in 0..n_layer {
        let mut t = |name: &str, shape: Vec<usize>, fill: Fill| {
            tensors.push(TensorSpec::new(format!("blk.{l}.{name}"), shape, fill));
        };
        t("attn_norm.weight", vec![NE], Fill::Gain);
        t("attn_q_a.weight", vec![NE, Q_LORA_RANK], w.clone());
        t("attn_q_a_norm.weight", vec![Q_LORA_RANK], Fill::Gain);
        t(
            "attn_q_b.weight",
            vec![Q_LORA_RANK, N_HEAD * KEY_LENGTH_MLA],
            w.clone(),
        );
        t(
            "attn_kv_a_mqa.weight",
            vec![NE, KV_LORA_RANK + QK_ROPE_DIM],
            w.clone(),
        );
        t("attn_kv_a_norm.weight", vec![KV_LORA_RANK], Fill::Gain);
        t(
            "attn_k_b.weight",
            vec![QK_NOPE_DIM, KV_LORA_RANK, N_HEAD],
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

        if spec.indexer_types[l] || spec.include_shared_ix_tensors {
            t("indexer.k_norm.weight", vec![IX_HEAD_SIZE], Fill::Gain);
            let kb: Vec<f32> = (0..IX_HEAD_SIZE)
                .map(|i| 0.05 * (((i + l * 3) % 5) as f32 - 2.0))
                .collect();
            t("indexer.k_norm.bias", vec![IX_HEAD_SIZE], Fill::Exact(kb));
            t("indexer.proj.weight", vec![NE, IX_N_HEAD], Fill::Rand(0.35));
            t(
                "indexer.attn_k.weight",
                vec![NE, IX_HEAD_SIZE],
                Fill::Rand(0.35),
            );
            t(
                "indexer.attn_q_b.weight",
                vec![Q_LORA_RANK, IX_N_HEAD * IX_HEAD_SIZE],
                Fill::Rand(0.35),
            );
        }

        t("ffn_norm.weight", vec![NE], Fill::Gain);
        if l < spec.dense_lead {
            t("ffn_gate.weight", vec![NE, NFF], Fill::Rand(0.25));
            t("ffn_up.weight", vec![NE, NFF], Fill::Rand(0.25));
            t("ffn_down.weight", vec![NFF, NE], Fill::Rand(0.2));
        } else {
            t("ffn_gate_inp.weight", vec![NE, N_EXPERT], Fill::Rand(0.55));
            let epb: Vec<f32> = (0..N_EXPERT)
                .map(|e| 0.3 * (((e + l * 2) % 5) as f32 - 2.0))
                .collect();
            t("exp_probs_b.bias", vec![N_EXPERT], Fill::Exact(epb));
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
        .expect("synthetic glm-dsa load")
        .prefill_logits_cpu(prompt)
        .expect("cpu prefill")
}

/// Independent analytical f32 reference implementing `glm-dsa.cpp`: absorbed MLA with YaRN
/// scaling (`get_mscale(f, 1)`), DSA lightning indexer with mean-centered `LayerNorm(eps=0.0)`,
/// NORM RoPE over `[rope | nope]`, `top_k` selection mask reused on shared layers, leading dense
/// SiLU FFN, sigmoid MoE with `exp_probs_b.bias`, weight renorm, weight scale, ungated shared
/// expert, and optional `output.weight` fallback.
fn analytical_glm_dsa_forward(tmp: &TempGguf, prompt: &[u32], spec: &ModelSpec) -> Vec<f32> {
    use infr_core::WeightSource;
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open gguf");
    let has = |name: &str| g.tensors().iter().any(|t| t.name == name);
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
        let inv = 1.0 / var.sqrt();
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
    let yarn_ff: Vec<f32> = {
        let hi = (QK_ROPE_DIM - 1) as i64;
        let corr_dim = |beta: f32| {
            (QK_ROPE_DIM as f32) * (YARN_ORIG_CTX as f32 / (beta * std::f32::consts::TAU)).ln()
                / (2.0 * ROPE_THETA.ln())
        };
        let start = (corr_dim(32.0).floor() as i64).clamp(0, hi);
        let end = (corr_dim(1.0).ceil() as i64).clamp(0, hi);
        let span = ((end - start) as f32).max(0.001);
        let freq_scale = 1.0 / YARN_FACTOR;
        (0..(QK_ROPE_DIM / 2))
            .map(|p| {
                let ramp = 1.0 - (((p as f32) - start as f32) / span).clamp(0.0, 1.0);
                let eff_scale = freq_scale + (1.0 - freq_scale) * ramp;
                1.0 / eff_scale
            })
            .collect()
    };
    let mscale = 1.0 + 0.1 * infr_core::math::ln(YARN_FACTOR);
    let rope_norm = |x: &mut [f32], pos: usize| {
        for p in 0..(QK_ROPE_DIM / 2) {
            let freq = ROPE_THETA.powf(-2.0 * p as f32 / QK_ROPE_DIM as f32) / yarn_ff[p];
            let angle = pos as f32 * freq;
            let (sin, cos) = angle.sin_cos();
            let a = x[2 * p];
            let b = x[2 * p + 1];
            x[2 * p] = (a * cos - b * sin) * mscale;
            x[2 * p + 1] = (a * sin + b * cos) * mscale;
        }
    };
    let silu = |x: f32| x / (1.0 + (-x).exp());
    let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());

    let tok_embd = tensor("token_embd.weight");
    let out_norm = tensor("output_norm.weight");
    let out_w = if has("output.weight") {
        tensor("output.weight")
    } else {
        tok_embd.clone()
    };

    let mut hidden: Vec<Vec<f32>> = prompt
        .iter()
        .map(|&id| {
            let s = id as usize * NE;
            tok_embd[s..s + NE].to_vec()
        })
        .collect();

    let n_layer = spec.indexer_types.len();
    let mla_scale = (mscale * mscale) / (KEY_LENGTH_MLA as f32).sqrt();
    let mut prev_masks: Vec<Vec<f32>> = Vec::new();

    for l in 0..n_layer {
        let attn_norm = tensor(&format!("blk.{l}.attn_norm.weight"));
        let wq_a = tensor(&format!("blk.{l}.attn_q_a.weight"));
        let q_a_norm = tensor(&format!("blk.{l}.attn_q_a_norm.weight"));
        let wq_b = tensor(&format!("blk.{l}.attn_q_b.weight"));
        let wkv_a = tensor(&format!("blk.{l}.attn_kv_a_mqa.weight"));
        let kv_a_norm = tensor(&format!("blk.{l}.attn_kv_a_norm.weight"));
        let wk_b = tensor(&format!("blk.{l}.attn_k_b.weight"));
        let wv_b = tensor(&format!("blk.{l}.attn_v_b.weight"));
        let wo = tensor(&format!("blk.{l}.attn_output.weight"));
        let ffn_norm = tensor(&format!("blk.{l}.ffn_norm.weight"));

        let mut xns = Vec::with_capacity(prompt.len());
        let mut qrs = Vec::with_capacity(prompt.len());
        let mut k_latents = Vec::with_capacity(prompt.len());
        let mut k_pes = Vec::with_capacity(prompt.len());
        let mut q_heads_all = Vec::with_capacity(prompt.len());

        for (pos, h) in hidden.iter().enumerate() {
            let xn = rms_norm(h, &attn_norm);
            let qr = rms_norm(&linear(&xn, &wq_a, NE, Q_LORA_RANK), &q_a_norm);
            let q_raw = linear(&qr, &wq_b, Q_LORA_RANK, N_HEAD * KEY_LENGTH_MLA);
            let kv_raw = linear(&xn, &wkv_a, NE, KV_LORA_RANK + QK_ROPE_DIM);
            let k_lat = rms_norm(&kv_raw[..KV_LORA_RANK], &kv_a_norm);
            let mut k_pe = kv_raw[KV_LORA_RANK..].to_vec();
            rope_norm(&mut k_pe, pos);

            let mut q_heads = Vec::with_capacity(N_HEAD);
            for head in 0..N_HEAD {
                let qh = &q_raw[head * KEY_LENGTH_MLA..(head + 1) * KEY_LENGTH_MLA];
                let q_nope = &qh[..QK_NOPE_DIM];
                let mut q_pe = qh[QK_NOPE_DIM..].to_vec();
                rope_norm(&mut q_pe, pos);
                // q_nope_absorbed[kv_lora] = sum_k q_nope[k] * wk_b[head, kv_lora, k]
                let mut q_abs = vec![0.0f32; KV_LORA_RANK];
                let wk_head = &wk_b[head * KV_LORA_RANK * QK_NOPE_DIM..];
                for j in 0..KV_LORA_RANK {
                    let row = &wk_head[j * QK_NOPE_DIM..(j + 1) * QK_NOPE_DIM];
                    q_abs[j] = row.iter().zip(q_nope).map(|(&a, &b)| a * b).sum();
                }
                q_heads.push((q_abs, q_pe));
            }
            xns.push(xn);
            qrs.push(qr);
            k_latents.push(k_lat);
            k_pes.push(k_pe);
            q_heads_all.push(q_heads);
        }

        let masks: Vec<Vec<f32>> = if spec.indexer_types[l] {
            let ix_kn = tensor(&format!("blk.{l}.indexer.k_norm.weight"));
            let ix_knb = tensor(&format!("blk.{l}.indexer.k_norm.bias"));
            let ix_proj = tensor(&format!("blk.{l}.indexer.proj.weight"));
            let ix_k_w = tensor(&format!("blk.{l}.indexer.attn_k.weight"));
            let ix_qb = tensor(&format!("blk.{l}.indexer.attn_q_b.weight"));
            let ix_scale = 1.0 / ((IX_HEAD_SIZE * IX_N_HEAD) as f32).sqrt();

            let mut ix_ks = Vec::with_capacity(prompt.len());
            let mut ix_qs = Vec::with_capacity(prompt.len());
            let mut ix_ws = Vec::with_capacity(prompt.len());
            for pos in 0..prompt.len() {
                let mut k = layer_norm(
                    &linear(&xns[pos], &ix_k_w, NE, IX_HEAD_SIZE),
                    &ix_kn,
                    &ix_knb,
                );
                rope_norm(&mut k[..QK_ROPE_DIM], pos);
                let mut q = linear(&qrs[pos], &ix_qb, Q_LORA_RANK, IX_N_HEAD * IX_HEAD_SIZE);
                for h in 0..IX_N_HEAD {
                    rope_norm(
                        &mut q[h * IX_HEAD_SIZE..h * IX_HEAD_SIZE + QK_ROPE_DIM],
                        pos,
                    );
                }
                let w: Vec<f32> = linear(&xns[pos], &ix_proj, NE, IX_N_HEAD)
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
                let mut order = scores.clone();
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
                // out[v] = sum_j v_lat[j] * wv_b[head, v, j]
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
                let epb = tensor(&format!("blk.{l}.exp_probs_b.bias"));
                let gate_exps = tensor(&format!("blk.{l}.ffn_gate_exps.weight"));
                let up_exps = tensor(&format!("blk.{l}.ffn_up_exps.weight"));
                let down_exps = tensor(&format!("blk.{l}.ffn_down_exps.weight"));

                let r_logits = linear(&fn_x, &router, NE, N_EXPERT);
                let probs: Vec<f32> = r_logits.iter().copied().map(sigmoid).collect();
                let sel_probs: Vec<f32> = probs.iter().zip(&epb).map(|(&p, &bi)| p + bi).collect();
                let mut order: Vec<usize> = (0..N_EXPERT).collect();
                order.sort_by(|&a, &b| {
                    sel_probs[b]
                        .partial_cmp(&sel_probs[a])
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
    linear(&last, &out_w, NE, VOCAB)
}

#[test]
fn glm_dsa_parses_full_and_shared_configs_and_flags() {
    let full_tmp = TempGguf::write("glm-dsa-full-parse", &glm_dsa_model(&full_spec()));
    let full_model = load(&full_tmp, ORACLE_KV).expect("full glm-dsa load");
    let fc = full_model.config();
    assert!(fc.glm_dsa && fc.deepseek2 && !fc.deepseek32 && !fc.is_lite);
    assert!(fc.has_indexer() && !fc.has_shared_indexer());
    assert_eq!(fc.norm_eps, 0.0);
    assert_eq!(fc.rms_eps, RMS_EPS);
    assert_eq!(fc.indexer_types, vec![true, true, true]);
    assert_eq!(fc.shexp_ff, NFF_SHEXP);
    assert!(!fc.shexp_gated && fc.optional_router_bias);
    assert!(!fc.is_moe_layer(0) && fc.is_moe_layer(1) && fc.is_moe_layer(2));
    let mc = fc.moe.expect("glm-dsa moe");
    assert_eq!(mc.gating, infr_core::graph::MoeGating::Sigmoid);
    assert!(mc.norm_w && !mc.weight_before && mc.scale == 2.5);

    let shared_tmp = TempGguf::write("glm-dsa-shared-parse", &glm_dsa_model(&shared_spec()));
    let shared_model = load(&shared_tmp, ORACLE_KV).expect("shared glm-dsa load");
    let sc = shared_model.config();
    assert!(sc.has_indexer() && sc.has_shared_indexer());
    assert_eq!(sc.indexer_types, vec![true, false, true, false, false]);
    assert!(sc.has_full_indexer(0) && !sc.has_full_indexer(1) && sc.has_full_indexer(2));
    assert!(!sc.has_full_indexer(3) && !sc.has_full_indexer(4));
}

#[test]
fn glm_dsa_full_indexer_cpu_matches_llama_cpp() {
    let model = glm_dsa_model(&full_spec());
    for (prompt, fixture) in PROMPTS.into_iter().zip(FULL_FIXTURES) {
        let (tokens, want) = llama_fixture::read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "{fixture} is for another prompt");
        assert_eq!(want.len(), VOCAB, "{fixture} is for another vocabulary");
        let got = cpu_logits("glm-dsa-full-oracle", &model, prompt);
        let err = max_abs_diff(&want, &got);
        println!(
            "synthetic glm-dsa full at {} tokens, cpu-vs-llama.cpp max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "infr's CPU misses llama.cpp by {err} at {} tokens (full indexer)",
            prompt.len()
        );
    }
}

#[test]
fn glm_dsa_shared_indexer_cpu_matches_llama_cpp() {
    let model = glm_dsa_model(&shared_spec());
    for (prompt, fixture) in PROMPTS.into_iter().zip(SHARED_FIXTURES) {
        let (tokens, want) = llama_fixture::read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "{fixture} is for another prompt");
        assert_eq!(want.len(), VOCAB, "{fixture} is for another vocabulary");
        let got = cpu_logits("glm-dsa-shared-oracle", &model, prompt);
        let err = max_abs_diff(&want, &got);
        println!(
            "synthetic glm-dsa shared at {} tokens, cpu-vs-llama.cpp max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "infr's CPU misses llama.cpp by {err} at {} tokens (shared indexer)",
            prompt.len()
        );
    }
}

#[test]
fn glm_dsa_full_and_shared_match_analytical_forward() {
    for (tag, spec) in [
        ("full", full_spec()),
        ("shared", shared_spec()),
        (
            "shared-tied",
            ModelSpec {
                tied_output: true,
                ..shared_spec()
            },
        ),
    ] {
        let model = glm_dsa_model(&spec);
        let tmp = TempGguf::write(&format!("glm-dsa-ana-{tag}"), &model);
        let want = analytical_glm_dsa_forward(&tmp, LONG_PROMPT, &spec);
        let got = load(&tmp, ORACLE_KV)
            .expect("load")
            .prefill_logits_cpu(LONG_PROMPT)
            .expect("prefill");
        let err = max_abs_diff(&want, &got);
        println!("glm-dsa analytical {tag}: max|diff| = {err:e}");
        assert!(
            err < ORACLE_MAX_ABS,
            "analytical reference {tag} diverged by {err}"
        );
    }
}

#[test]
fn glm_dsa_top_k_restricts_attention_and_shared_diverges_from_all_full() {
    // Full model: top_k = 3 (< prompt len 7) differs from top_k = 64.
    let full_restricted = cpu_logits("glm-dsa-full-r", &glm_dsa_model(&full_spec()), LONG_PROMPT);
    let full_unrestricted = cpu_logits(
        "glm-dsa-full-u",
        &glm_dsa_model(&ModelSpec {
            top_k: UNRESTRICTED_TOP_K,
            ..full_spec()
        }),
        LONG_PROMPT,
    );
    let d_full = max_abs_diff(&full_restricted, &full_unrestricted);
    assert!(
        d_full > 1e-2,
        "full-indexer top_k=3 vs top_k>=kv_len moved by only {d_full}"
    );

    // 5-layer shared vs 5-layer all-full with identical weights:
    // At top_k >= kv_len, masks are all 0.0 so shared and all-full must match closely.
    let all_full_unres = ModelSpec {
        indexer_types: vec![true; 5],
        explicit_indexer_types: true,
        top_k: UNRESTRICTED_TOP_K,
        ..shared_spec()
    };
    let shared_unres = ModelSpec {
        top_k: UNRESTRICTED_TOP_K,
        ..shared_spec()
    };
    let a = cpu_logits(
        "glm-dsa-allfull-u",
        &glm_dsa_model(&all_full_unres),
        LONG_PROMPT,
    );
    let b = cpu_logits(
        "glm-dsa-shared-u",
        &glm_dsa_model(&shared_unres),
        LONG_PROMPT,
    );
    let d_unres = max_abs_diff(&a, &b);
    assert!(
        d_unres < 1e-5,
        "unrestricted all-full vs shared diverged by {d_unres}"
    );

    // At top_k = 3 < kv_len = 7, shared reuses earlier layer's selection and diverges from
    // computing a fresh indexer mask on layers 1, 3, 4.
    let all_full_res = ModelSpec {
        indexer_types: vec![true; 5],
        explicit_indexer_types: true,
        ..shared_spec()
    };
    let r_full = cpu_logits(
        "glm-dsa-allfull-r",
        &glm_dsa_model(&all_full_res),
        LONG_PROMPT,
    );
    let r_shared = cpu_logits(
        "glm-dsa-shared-r",
        &glm_dsa_model(&shared_spec()),
        LONG_PROMPT,
    );
    let d_shared = max_abs_diff(&r_full, &r_shared);
    println!("glm-dsa 5-layer top_k=3 all-full vs shared: max|diff| = {d_shared:e}");
    assert!(
        d_shared > 1e-2,
        "shared indexer layers did not diverge from full layers at top_k=3: {d_shared}"
    );
}

#[test]
fn glm_dsa_planted_indexer_and_shared_expert_ablations_move_logits() {
    let base = glm_dsa_model(&shared_spec());
    let want = cpu_logits("glm-dsa-plant-base", &base, LONG_PROMPT);

    for (tag, mutator) in [
        (
            "indexer-k-norm-bias",
            Box::new(|t: &mut TensorSpec| {
                if t.name == "blk.2.indexer.k_norm.bias" {
                    t.fill = Fill::Exact(vec![0.8; IX_HEAD_SIZE]);
                }
            }) as Box<dyn Fn(&mut TensorSpec)>,
        ),
        (
            "indexer-proj",
            Box::new(|t: &mut TensorSpec| {
                if t.name == "blk.2.indexer.proj.weight" {
                    t.fill = Fill::Exact(vec![0.0; t.numel()]);
                }
            }),
        ),
        (
            "indexer-q-b",
            Box::new(|t: &mut TensorSpec| {
                if t.name == "blk.0.indexer.attn_q_b.weight" {
                    t.fill = Fill::Exact(vec![0.0; t.numel()]);
                }
            }),
        ),
        (
            "exp-probs-b",
            Box::new(|t: &mut TensorSpec| {
                if t.name == "blk.1.exp_probs_b.bias" {
                    t.fill = Fill::Exact(vec![10.0, -10.0, 0.0, 0.0, 0.0, 0.0]);
                }
            }),
        ),
        (
            "shexp",
            Box::new(|t: &mut TensorSpec| {
                if t.name == "blk.1.ffn_down_shexp.weight" {
                    t.fill = Fill::Exact(vec![0.0; t.numel()]);
                }
            }),
        ),
    ] {
        let mut planted = glm_dsa_model(&shared_spec());
        for t in &mut planted.tensors {
            mutator(t);
        }
        let got = cpu_logits(&format!("glm-dsa-plant-{tag}"), &planted, LONG_PROMPT);
        let moved = max_abs_diff(&want, &got);
        println!("synthetic glm-dsa planted {tag}: max|Δ| {moved:e}");
        assert!(
            moved > 1e-2,
            "planted ablation {tag} moved logits by only {moved}"
        );
    }
}

#[test]
fn glm_dsa_nextn_blocks_are_skipped_without_changing_logits() {
    let base = glm_dsa_model(&shared_spec());
    let want = cpu_logits("glm-dsa-nextn-base", &base, LONG_PROMPT);

    let n_layer = shared_spec().indexer_types.len();
    let mut with_nextn = base;
    for (k, v) in &mut with_nextn.meta {
        if k == "glm-dsa.block_count" {
            *v = Meta::U32((n_layer + 1) as u32);
        }
    }
    with_nextn
        .meta
        .push(("glm-dsa.nextn_predict_layers".into(), Meta::U32(1)));
    let l = n_layer;
    for (name, shape, fill) in [
        ("attn_norm.weight", vec![NE], Fill::Gain),
        ("attn_q_a.weight", vec![NE, Q_LORA_RANK], Fill::Rand(0.2)),
        ("attn_q_a_norm.weight", vec![Q_LORA_RANK], Fill::Gain),
        (
            "attn_q_b.weight",
            vec![Q_LORA_RANK, N_HEAD * KEY_LENGTH_MLA],
            Fill::Rand(0.2),
        ),
        (
            "attn_kv_a_mqa.weight",
            vec![NE, KV_LORA_RANK + QK_ROPE_DIM],
            Fill::Rand(0.2),
        ),
        ("attn_kv_a_norm.weight", vec![KV_LORA_RANK], Fill::Gain),
        (
            "attn_k_b.weight",
            vec![QK_NOPE_DIM, KV_LORA_RANK, N_HEAD],
            Fill::Rand(0.2),
        ),
        (
            "attn_v_b.weight",
            vec![KV_LORA_RANK, VALUE_LENGTH_MLA, N_HEAD],
            Fill::Rand(0.2),
        ),
        (
            "attn_output.weight",
            vec![N_HEAD * VALUE_LENGTH_MLA, NE],
            Fill::Rand(0.2),
        ),
        ("ffn_norm.weight", vec![NE], Fill::Gain),
        ("ffn_gate_inp.weight", vec![NE, N_EXPERT], Fill::Rand(0.3)),
        (
            "ffn_gate_exps.weight",
            vec![NE, NFF_EXP, N_EXPERT],
            Fill::Rand(0.2),
        ),
        (
            "ffn_up_exps.weight",
            vec![NE, NFF_EXP, N_EXPERT],
            Fill::Rand(0.2),
        ),
        (
            "ffn_down_exps.weight",
            vec![NFF_EXP, NE, N_EXPERT],
            Fill::Rand(0.2),
        ),
        (
            "ffn_gate_shexp.weight",
            vec![NE, NFF_SHEXP],
            Fill::Rand(0.2),
        ),
        ("ffn_up_shexp.weight", vec![NE, NFF_SHEXP], Fill::Rand(0.2)),
        (
            "ffn_down_shexp.weight",
            vec![NFF_SHEXP, NE],
            Fill::Rand(0.2),
        ),
        ("nextn.eh_proj.weight", vec![2 * NE, NE], Fill::Rand(0.2)),
        ("nextn.enorm.weight", vec![NE], Fill::Gain),
        ("nextn.hnorm.weight", vec![NE], Fill::Gain),
    ] {
        with_nextn
            .tensors
            .push(TensorSpec::new(format!("blk.{l}.{name}"), shape, fill));
    }

    let tmp = TempGguf::write("glm-dsa-nextn", &with_nextn);
    let loaded = load(&tmp, ORACLE_KV).expect("glm-dsa with nextn load");
    assert_eq!(loaded.config().n_layer, n_layer);
    assert_eq!(loaded.config().n_layer_nextn, 1);
    let got = loaded
        .prefill_logits_cpu(LONG_PROMPT)
        .expect("glm-dsa with nextn prefill");
    assert_eq!(max_abs_diff(&want, &got), 0.0);
}

#[test]
fn glm_dsa_cpu_rows_give_the_same_bits_in_any_chunks() {
    let prompt: Vec<u32> = (0..16).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
    for (tag, spec) in [
        (
            "full",
            ModelSpec {
                quantize_exps: true,
                ..full_spec()
            },
        ),
        (
            "shared",
            ModelSpec {
                quantize_exps: true,
                ..shared_spec()
            },
        ),
    ] {
        let mut model = glm_dsa_model(&spec);
        // Avoid early EOS stop so all 4 decode steps run across every chunk height.
        for (k, v) in &mut model.meta {
            if k == "tokenizer.ggml.eos_token_id" {
                *v = Meta::U32(VOCAB as u32);
            }
        }
        let tmp = TempGguf::write(&format!("glm-dsa-rows-{tag}"), &model);
        let load_fn = |cfg| {
            infr_llama::SeamModel::load_with(tmp.path(), None, cfg).expect("synthetic model load")
        };
        row_identity::assert_row_count_identity(
            &format!("synthetic glm-dsa {tag}"),
            &load_fn,
            &infr_llama::EngineConfig::default(),
            &prompt,
            4,
            &[5, 3, 2, 1],
        );
    }
}

#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn glm_dsa_vulkan_matches_cpu() {
    let Some(_) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let prof_ops =
        infr_testkit::switch("INFR_PROF_OPS", std::env::var_os("INFR_PROF_OPS")) == Some(true);
    if prof_ops {
        infr_prof_rt::arm_device_report();
    }
    let decode_tokens: [u32; 4] = [9, 17, 25, 33];
    for (label, spec, is_quant, bound) in [
        ("full-f32", full_spec(), false, 2.0e-3f32),
        ("shared-f32", shared_spec(), false, 2.0e-3f32),
        (
            "full-q8",
            ModelSpec {
                quantize_exps: true,
                ..full_spec()
            },
            true,
            5.0e-3f32,
        ),
        (
            "shared-q8",
            ModelSpec {
                quantize_exps: true,
                ..shared_spec()
            },
            true,
            5.0e-3f32,
        ),
    ] {
        let model = glm_dsa_model(&spec);
        let tmp = TempGguf::write(&format!("glm-dsa-vk-{label}"), &model);
        let loaded = load(&tmp, "f16").expect("synthetic model load");
        if !is_quant {
            for prompt in PROMPTS {
                let want = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
                let got = loaded
                    .prefill_logits_vulkan(prompt)
                    .expect("vulkan prefill");
                let err = max_abs_diff(&want, &got);
                println!(
                    "synthetic glm-dsa ({label}, {} tok) prefill vulkan-vs-cpu max |logit diff| {err:e}",
                    prompt.len()
                );
                assert!(
                    err < bound,
                    "Vulkan misses the CPU by {err} on {label} ({} tok)",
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
            "synthetic glm-dsa ({label}) prefill+{}-decode: max |logit diff| {err:e} (max |logit| {mag:e}, rel {rel:e})",
            decode_tokens.len()
        );
        if is_quant {
            assert!(
                rel < bound,
                "glm-dsa ({label}) prefill+{}-decode rel diff on Vulkan: {rel:e} (bound {bound:e})",
                decode_tokens.len()
            );
        } else {
            assert!(
                err < bound,
                "glm-dsa ({label}) prefill+{}-decode diverges on Vulkan: {err:e} (bound {bound:e})",
                decode_tokens.len()
            );
        }
    }
}

#[test]
#[ignore = "recomputes the llama.cpp fixtures: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn glm_dsa_regenerate_llama_cpp_fixtures() {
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
        ("full", full_spec(), FULL_FIXTURES),
        ("shared", shared_spec(), SHARED_FIXTURES),
    ] {
        let model = glm_dsa_model(&spec);
        let tmp = TempGguf::write(&format!("glm-dsa-oracle-regen-{label}"), &model);
        for (prompt, fixture) in PROMPTS.into_iter().zip(fixtures) {
            let text: String = prompt.iter().map(|&i| token_text(i)).collect();
            let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &text, &args);
            assert_eq!(tokens, prompt, "llama.cpp read the prompt as other ids");
            assert_eq!(logits.len(), VOCAB);
            let ours = cpu_logits(&format!("glm-dsa-regen-{label}"), &model, prompt);
            let mut out = format!(
                "# llama.cpp logits for the synthetic glm-dsa ({label}) of synthetic_glm_dsa.rs\n\
                 # at the last position of its prompt, one per vocabulary id.\n\
                 # llama.cpp {version}, on the CPU (`--device none`).\n\
                 # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
                 #   -p infr-llama --test synthetic_glm_dsa -- --ignored \\\n\
                 #   glm_dsa_regenerate_llama_cpp_fixtures\n\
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
