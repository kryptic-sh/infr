//! Synthetic-GGUF harness for `hy_v3` (Tencent Hy3 / Hy-MT3): GQA with per-head pre-RoPE Q/K
//! RMSNorm and NEOX RoPE, leading dense SiLU blocks (`leading_dense_block_count`), routed MoE with
//! sigmoid router + `exp_probs_b` selection bias + fused `ffn_gate_up_exps` (or split
//! `ffn_gate_exps`/`ffn_up_exps`), ungated shared SiLU expert summed in parallel, optional
//! `output.weight` fallback, and inline NextN/MTP block skipping.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_hy_v3
//! cargo test -p infr-llama --test synthetic_hy_v3 -- --include-ignored   # + Vulkan
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_hy_v3 -- --ignored \
//!     synthetic_hy_v3_regenerate_llama_cpp_fixtures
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

const N_LAYER: usize = 3;
const DENSE_LEAD: usize = 1;
const NE: usize = 64;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const HD: usize = 16;
const NFF: usize = 96;
const NFF_EXP: usize = 32;
const NFF_SHEXP: usize = 48;
const N_EXPERT: usize = 6;
const N_USED: usize = 2;
const VOCAB: usize = 64;
const ROPE_THETA: f32 = 10_000.0;
const RMS_EPS: f32 = 1.0e-6;

const SHORT_PROMPT: &[u32] = &[3];
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61];
const PROMPTS: [&[u32]; 2] = [SHORT_PROMPT, LONG_PROMPT];
const ORACLE_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_hy_v3_short_llama_cpp.txt",
    "tests/fixtures/synthetic_hy_v3_llama_cpp.txt",
];
const ORACLE_MAX_ABS: f32 = 1e-4;
const VULKAN_MAX_ABS: f32 = 2e-2;
const ORACLE_KV: &str = "f32";

/// Non-uniform positive norm gains so per-head Q/K RMSNorms materially shape logits.
fn varied_gain(n: usize, phase: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.6 + 0.25 * (((i * 7 + phase) % 11) as f32 - 5.0) / 5.0)
        .collect()
}

fn hy_v3_model(fused_exps: bool) -> SyntheticModel {
    let k = |key: &str| format!("hy_v3.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("hy_v3".to_string()),
        ),
        u("block_count", N_LAYER),
        u("context_length", 128),
        u("embedding_length", NE),
        u("feed_forward_length", NFF),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", N_KV),
        u("attention.key_length", HD),
        u("attention.value_length", HD),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        u("rope.dimension_count", HD),
        (k("rope.freq_base"), Meta::F32(ROPE_THETA)),
        u("leading_dense_block_count", DENSE_LEAD),
        u("expert_count", N_EXPERT),
        u("expert_used_count", N_USED),
        u("expert_feed_forward_length", NFF_EXP),
        u("expert_shared_feed_forward_length", NFF_SHEXP),
        (k("expert_weights_norm"), Meta::Bool(true)),
        (k("expert_weights_scale"), Meta::F32(1.25)),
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
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
        TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.3)),
    ];
    for l in 0..N_LAYER {
        let mut t = |name: &str, shape: Vec<usize>, fill: Fill| {
            tensors.push(TensorSpec::new(format!("blk.{l}.{name}"), shape, fill));
        };
        t("attn_norm.weight", vec![NE], Fill::Gain);
        t("attn_q.weight", vec![NE, N_HEAD * HD], Fill::Rand(0.35));
        t("attn_k.weight", vec![NE, N_KV * HD], Fill::Rand(0.35));
        t("attn_v.weight", vec![NE, N_KV * HD], Fill::Rand(0.35));
        t(
            "attn_output.weight",
            vec![N_HEAD * HD, NE],
            Fill::Rand(0.25),
        );
        t(
            "attn_q_norm.weight",
            vec![HD],
            Fill::Exact(varied_gain(HD, l * 3 + 1)),
        );
        t(
            "attn_k_norm.weight",
            vec![HD],
            Fill::Exact(varied_gain(HD, l * 5 + 2)),
        );
        t("ffn_norm.weight", vec![NE], Fill::Gain);
        if l < DENSE_LEAD {
            t("ffn_gate.weight", vec![NE, NFF], Fill::Rand(0.3));
            t("ffn_up.weight", vec![NE, NFF], Fill::Rand(0.3));
            t("ffn_down.weight", vec![NFF, NE], Fill::Rand(0.2));
        } else {
            t("ffn_gate_inp.weight", vec![NE, N_EXPERT], Fill::Rand(0.6));
            let epb = (0..N_EXPERT)
                .map(|e| 0.35 * (((e + l * 3) % 5) as f32 - 2.0))
                .collect();
            t("exp_probs_b", vec![N_EXPERT], Fill::Exact(epb));
            if fused_exps {
                // Fused `ffn_gate_up_exps` has shape [NE, 2 * NFF_EXP, N_EXPERT]: per expert,
                // NFF_EXP gate rows followed by NFF_EXP up rows.
                t(
                    "ffn_gate_up_exps.weight",
                    vec![NE, 2 * NFF_EXP, N_EXPERT],
                    Fill::Rand(0.35),
                );
            } else {
                t(
                    "ffn_gate_exps.weight",
                    vec![NE, NFF_EXP, N_EXPERT],
                    Fill::Rand(0.35),
                );
                t(
                    "ffn_up_exps.weight",
                    vec![NE, NFF_EXP, N_EXPERT],
                    Fill::Rand(0.35),
                );
            }
            t(
                "ffn_down_exps.weight",
                vec![NFF_EXP, NE, N_EXPERT],
                Fill::Rand(0.15),
            );
            t(
                "ffn_gate_shexp.weight",
                vec![NE, NFF_SHEXP],
                Fill::Rand(0.25),
            );
            t("ffn_up_shexp.weight", vec![NE, NFF_SHEXP], Fill::Rand(0.25));
            t(
                "ffn_down_shexp.weight",
                vec![NFF_SHEXP, NE],
                Fill::Rand(0.18),
            );
        }
    }
    SyntheticModel { meta, tensors }
}

/// Convert a fused `hy_v3_model(true)` into split `ffn_gate_exps` / `ffn_up_exps` with identical
/// weights so fused and split paths are directly comparable.
fn split_from_fused(fused: &SyntheticModel) -> SyntheticModel {
    let tmp = TempGguf::write("hyv3-split-src", fused);
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open fused gguf");
    let mut out = SyntheticModel {
        meta: fused.meta.clone(),
        tensors: Vec::new(),
    };
    for t in &fused.tensors {
        if let Some(prefix) = t.name.strip_suffix("ffn_gate_up_exps.weight") {
            let bytes = g.tensor_bytes_arc(&t.name).expect("read fused");
            let vals =
                infr_gguf::dequant::dequant_block(DType::F32, &bytes).expect("dequant f32 fused");
            let expert_stride = 2 * NFF_EXP * NE;
            let half = NFF_EXP * NE;
            let mut gate = Vec::with_capacity(N_EXPERT * half);
            let mut up = Vec::with_capacity(N_EXPERT * half);
            for e in 0..N_EXPERT {
                let base = e * expert_stride;
                gate.extend_from_slice(&vals[base..base + half]);
                up.extend_from_slice(&vals[base + half..base + 2 * half]);
            }
            out.tensors.push(TensorSpec::new(
                format!("{prefix}ffn_gate_exps.weight"),
                vec![NE, NFF_EXP, N_EXPERT],
                Fill::Exact(gate),
            ));
            out.tensors.push(TensorSpec::new(
                format!("{prefix}ffn_up_exps.weight"),
                vec![NE, NFF_EXP, N_EXPERT],
                Fill::Exact(up),
            ));
        } else {
            out.tensors.push(t.clone());
        }
    }
    out
}

fn hy_v3_q8_model() -> SyntheticModel {
    let mut model = hy_v3_model(true);
    for t in &mut model.tensors {
        if t.name.ends_with("_exps.weight") {
            t.fill = Fill::Quant(DType::Q8_0);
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
    load(&tmp, ORACLE_KV)
        .expect("synthetic model load")
        .prefill_logits_cpu(prompt)
        .expect("cpu prefill")
}

/// Independent analytical f32 reference implementing `hy-v3.cpp` directly: pre-RoPE per-head Q/K
/// RMSNorm, NEOX RoPE, GQA causal attention, leading dense SiLU FFN, sigmoid MoE with
/// `exp_probs_b` selection bias + normalization + scaling + ungated shared expert, and optional
/// `output.weight` fallback.
fn analytical_hy_v3_forward(
    tmp: &TempGguf,
    prompt: &[u32],
    weights_norm: bool,
    weights_scale: f32,
) -> Vec<f32> {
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
    let linear = |x: &[f32], w: &[f32], in_f: usize, out_f: usize| -> Vec<f32> {
        (0..out_f)
            .map(|o| {
                let row = &w[o * in_f..(o + 1) * in_f];
                row.iter().zip(x).map(|(&wi, &xi)| wi * xi).sum()
            })
            .collect()
    };
    let rope_neox = |x: &mut [f32], pos: usize| {
        let half = HD / 2;
        for p in 0..half {
            let freq = ROPE_THETA.powf(-2.0 * p as f32 / HD as f32);
            let angle = pos as f32 * freq;
            let (sin, cos) = angle.sin_cos();
            let a = x[p];
            let b = x[p + half];
            x[p] = a * cos - b * sin;
            x[p + half] = a * sin + b * cos;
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

    for l in 0..N_LAYER {
        let attn_norm = tensor(&format!("blk.{l}.attn_norm.weight"));
        let wq = tensor(&format!("blk.{l}.attn_q.weight"));
        let wk = tensor(&format!("blk.{l}.attn_k.weight"));
        let wv = tensor(&format!("blk.{l}.attn_v.weight"));
        let qn = tensor(&format!("blk.{l}.attn_q_norm.weight"));
        let kn = tensor(&format!("blk.{l}.attn_k_norm.weight"));
        let wo = tensor(&format!("blk.{l}.attn_output.weight"));
        let ffn_norm = tensor(&format!("blk.{l}.ffn_norm.weight"));

        let mut qs = Vec::with_capacity(prompt.len());
        let mut ks = Vec::with_capacity(prompt.len());
        let mut vs = Vec::with_capacity(prompt.len());
        for (pos, h) in hidden.iter().enumerate() {
            let xn = rms_norm(h, &attn_norm);
            let mut q = linear(&xn, &wq, NE, N_HEAD * HD);
            let mut k = linear(&xn, &wk, NE, N_KV * HD);
            let v = linear(&xn, &wv, NE, N_KV * HD);
            for head in 0..N_HEAD {
                let slice = &mut q[head * HD..(head + 1) * HD];
                let normed = rms_norm(slice, &qn);
                slice.copy_from_slice(&normed);
                rope_neox(slice, pos);
            }
            for head in 0..N_KV {
                let slice = &mut k[head * HD..(head + 1) * HD];
                let normed = rms_norm(slice, &kn);
                slice.copy_from_slice(&normed);
                rope_neox(slice, pos);
            }
            qs.push(q);
            ks.push(k);
            vs.push(v);
        }

        let scale = 1.0 / (HD as f32).sqrt();
        let gqa_group = N_HEAD / N_KV;
        let is_moe = has(&format!("blk.{l}.ffn_gate_inp.weight"));

        for pos in 0..prompt.len() {
            let mut attn_out = vec![0.0f32; N_HEAD * HD];
            for head in 0..N_HEAD {
                let kv_h = head / gqa_group;
                let q_h = &qs[pos][head * HD..(head + 1) * HD];
                let mut scores: Vec<f32> = (0..=pos)
                    .map(|kp| {
                        let k_h = &ks[kp][kv_h * HD..(kv_h + 1) * HD];
                        q_h.iter().zip(k_h).map(|(&a, &b)| a * b).sum::<f32>() * scale
                    })
                    .collect();
                let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_e = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                for (kp, &w_p) in scores.iter().enumerate() {
                    let prob = w_p / sum_e;
                    let v_h = &vs[kp][kv_h * HD..(kv_h + 1) * HD];
                    for d in 0..HD {
                        attn_out[head * HD + d] += prob * v_h[d];
                    }
                }
            }
            let sa = linear(&attn_out, &wo, N_HEAD * HD, NE);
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
                let epb = has(&format!("blk.{l}.exp_probs_b"))
                    .then(|| tensor(&format!("blk.{l}.exp_probs_b")));
                let down_exps = tensor(&format!("blk.{l}.ffn_down_exps.weight"));
                let fused_gu = has(&format!("blk.{l}.ffn_gate_up_exps.weight"));
                let gu_exps = fused_gu.then(|| tensor(&format!("blk.{l}.ffn_gate_up_exps.weight")));
                let gate_exps =
                    (!fused_gu).then(|| tensor(&format!("blk.{l}.ffn_gate_exps.weight")));
                let up_exps = (!fused_gu).then(|| tensor(&format!("blk.{l}.ffn_up_exps.weight")));

                let r_logits = linear(&fn_x, &router, NE, N_EXPERT);
                let probs: Vec<f32> = r_logits.iter().copied().map(sigmoid).collect();
                let sel_probs: Vec<f32> = match &epb {
                    Some(b) => probs.iter().zip(b).map(|(&p, &bi)| p + bi).collect(),
                    None => probs.clone(),
                };
                let mut order: Vec<usize> = (0..N_EXPERT).collect();
                order.sort_by(|&a, &b| {
                    sel_probs[b]
                        .partial_cmp(&sel_probs[a])
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.cmp(&b))
                });
                let picked = &order[..N_USED];
                let mut w: Vec<f32> = picked.iter().map(|&e| probs[e]).collect();
                if weights_norm {
                    let sum = w.iter().sum::<f32>().max(2.0f32.powi(-14));
                    for wi in &mut w {
                        *wi /= sum;
                    }
                }
                if weights_scale != 0.0 && weights_scale != 1.0 {
                    for wi in &mut w {
                        *wi *= weights_scale;
                    }
                }

                let mut moe_out = vec![0.0f32; NE];
                for (&e, &we) in picked.iter().zip(&w) {
                    let (ge, ue) = if let Some(gu) = &gu_exps {
                        let base = e * 2 * NFF_EXP * NE;
                        let half = NFF_EXP * NE;
                        (&gu[base..base + half], &gu[base + half..base + 2 * half])
                    } else {
                        let base = e * NFF_EXP * NE;
                        let gs = gate_exps.as_ref().unwrap();
                        let us = up_exps.as_ref().unwrap();
                        (
                            &gs[base..base + NFF_EXP * NE],
                            &us[base..base + NFF_EXP * NE],
                        )
                    };
                    let de = &down_exps[e * NFF_EXP * NE..(e + 1) * NFF_EXP * NE];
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

                if has(&format!("blk.{l}.ffn_gate_shexp.weight")) {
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
fn synthetic_hy_v3_parses_config_and_flags() {
    let tmp = TempGguf::write("hyv3-synth-parse", &hy_v3_model(true));
    let model = load(&tmp, "f16").expect("synthetic hy_v3 load");
    let c = model.config();
    assert!(c.hy_v3 && c.qk_norm && !c.full_proj_qk_norm && !c.permute_qk_neox);
    assert_eq!(
        (c.n_layer, c.n_layer_dense_lead, c.n_ff, c.shexp_ff),
        (N_LAYER, DENSE_LEAD, NFF, NFF_SHEXP)
    );
    assert!(!c.shexp_gated && c.optional_router_bias);
    assert!(!c.is_moe_layer(0) && c.is_moe_layer(1) && c.is_moe_layer(2));
    assert!(c.is_fused_exps_layer(1) && c.is_fused_exps_layer(2));
    let mc = c.moe.expect("hy_v3 MoE");
    assert_eq!(mc.gating, infr_core::graph::MoeGating::Sigmoid);
    assert!(mc.norm_w && !mc.weight_before && mc.scale == 1.25);
}

#[test]
fn synthetic_hy_v3_cpu_matches_llama_cpp() {
    let model = hy_v3_model(true);
    for (prompt, fixture) in PROMPTS.into_iter().zip(ORACLE_FIXTURES) {
        let (tokens, want) = llama_fixture::read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "{fixture} is for another prompt");
        assert_eq!(want.len(), VOCAB, "{fixture} is for another vocabulary");
        let got = cpu_logits("hyv3-oracle-cpu", &model, prompt);
        let err = max_abs_diff(&want, &got);
        println!(
            "synthetic hy_v3 at {} tokens, cpu-vs-llama.cpp max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "infr's CPU misses llama.cpp by {err} at {} tokens",
            prompt.len()
        );
    }
}

#[test]
fn synthetic_hy_v3_fused_and_split_banks_match_analytical_forward() {
    let fused = hy_v3_model(true);
    let fused_tmp = TempGguf::write("hyv3-fused", &fused);
    let fused_want = analytical_hy_v3_forward(&fused_tmp, LONG_PROMPT, true, 1.25);
    let fused_got = load(&fused_tmp, ORACLE_KV)
        .expect("fused load")
        .prefill_logits_cpu(LONG_PROMPT)
        .expect("fused cpu prefill");
    let fused_err = max_abs_diff(&fused_want, &fused_got);
    assert!(
        fused_err < ORACLE_MAX_ABS,
        "fused hy_v3 CPU misses analytical reference by {fused_err}"
    );

    let split = split_from_fused(&fused);
    let split_tmp = TempGguf::write("hyv3-split", &split);
    let split_loaded = load(&split_tmp, ORACLE_KV).expect("split load");
    assert!(!split_loaded.config().is_fused_exps_layer(1));
    let split_got = split_loaded
        .prefill_logits_cpu(LONG_PROMPT)
        .expect("split cpu prefill");
    let fused_vs_split = max_abs_diff(&fused_got, &split_got);
    assert!(
        fused_vs_split < 1e-6,
        "fused vs split expert banks diverged by {fused_vs_split}"
    );

    // Tied output fallback (`output.weight` absent -> `token_embd.weight`).
    let mut tied = hy_v3_model(true);
    tied.tensors.retain(|t| t.name != "output.weight");
    let tied_tmp = TempGguf::write("hyv3-tied", &tied);
    let tied_want = analytical_hy_v3_forward(&tied_tmp, LONG_PROMPT, true, 1.25);
    let tied_got = load(&tied_tmp, ORACLE_KV)
        .expect("tied load")
        .prefill_logits_cpu(LONG_PROMPT)
        .expect("tied cpu prefill");
    assert!(max_abs_diff(&tied_want, &tied_got) < ORACLE_MAX_ABS);
    assert!(max_abs_diff(&fused_got, &tied_got) > 0.5);
}

#[test]
fn synthetic_hy_v3_nextn_block_is_skipped_without_changing_logits() {
    let base = hy_v3_model(true);
    let want = cpu_logits("hyv3-nextn-base", &base, LONG_PROMPT);

    let mut with_nextn = base;
    for (k, v) in &mut with_nextn.meta {
        if k == "hy_v3.block_count" {
            *v = Meta::U32((N_LAYER + 1) as u32);
        }
    }
    with_nextn
        .meta
        .push(("hy_v3.nextn_predict_layers".into(), Meta::U32(1)));
    let l = N_LAYER;
    for (name, shape, fill) in [
        ("attn_norm.weight", vec![NE], Fill::Gain),
        ("attn_q.weight", vec![NE, N_HEAD * HD], Fill::Rand(0.2)),
        ("attn_k.weight", vec![NE, N_KV * HD], Fill::Rand(0.2)),
        ("attn_v.weight", vec![NE, N_KV * HD], Fill::Rand(0.2)),
        ("attn_output.weight", vec![N_HEAD * HD, NE], Fill::Rand(0.2)),
        ("attn_q_norm.weight", vec![HD], Fill::Gain),
        ("attn_k_norm.weight", vec![HD], Fill::Gain),
        ("ffn_norm.weight", vec![NE], Fill::Gain),
        ("ffn_gate_inp.weight", vec![NE, N_EXPERT], Fill::Rand(0.3)),
        (
            "exp_probs_b",
            vec![N_EXPERT],
            Fill::Exact(vec![0.1; N_EXPERT]),
        ),
        (
            "ffn_gate_up_exps.weight",
            vec![NE, 2 * NFF_EXP, N_EXPERT],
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
        ("nextn.shared_head_norm.weight", vec![NE], Fill::Gain),
    ] {
        with_nextn
            .tensors
            .push(TensorSpec::new(format!("blk.{l}.{name}"), shape, fill));
    }
    let tmp = TempGguf::write("hyv3-with-nextn", &with_nextn);
    let loaded = load(&tmp, ORACLE_KV).expect("hy_v3 with nextn load");
    assert_eq!(loaded.config().n_layer, N_LAYER);
    assert_eq!(loaded.config().n_layer_nextn, 1);
    let got = loaded
        .prefill_logits_cpu(LONG_PROMPT)
        .expect("hy_v3 with nextn prefill");
    assert_eq!(max_abs_diff(&want, &got), 0.0);
}

#[test]
fn synthetic_hy_v3_planted_changes_move_logits() {
    let base = hy_v3_model(true);
    let want = cpu_logits("hyv3-plant-base", &base, LONG_PROMPT);

    for (tag, mutator) in [
        (
            "q-norm",
            Box::new(|t: &mut TensorSpec| {
                if t.name.ends_with("attn_q_norm.weight") {
                    t.fill = Fill::Exact(vec![1.0; HD]);
                }
            }) as Box<dyn Fn(&mut TensorSpec)>,
        ),
        (
            "k-norm",
            Box::new(|t: &mut TensorSpec| {
                if t.name.ends_with("attn_k_norm.weight") {
                    t.fill = Fill::Exact(vec![1.0; HD]);
                }
            }),
        ),
        (
            "exp-probs-b",
            Box::new(|t: &mut TensorSpec| {
                if t.name.ends_with("exp_probs_b") {
                    t.fill = Fill::Exact(vec![10.0, -10.0, 0.0, 0.0, 0.0, 0.0]);
                }
            }),
        ),
        (
            "shexp",
            Box::new(|t: &mut TensorSpec| {
                if t.name.ends_with("ffn_down_shexp.weight") {
                    t.fill = Fill::Exact(vec![0.0; t.numel()]);
                }
            }),
        ),
    ] {
        let mut planted = hy_v3_model(true);
        for t in &mut planted.tensors {
            mutator(t);
        }
        let got = cpu_logits(&format!("hyv3-plant-{tag}"), &planted, LONG_PROMPT);
        let moved = max_abs_diff(&want, &got);
        println!("synthetic hy_v3 planted {tag}: max|Δ| {moved:e}");
        assert!(
            moved > 10.0 * VULKAN_MAX_ABS,
            "{tag} moved logits by only {moved}"
        );
    }
}

#[test]
fn synthetic_hy_v3_cpu_rows_give_the_same_bits_in_any_chunks() {
    let mut model = hy_v3_q8_model();
    // Avoid early EOS stop so all 4 decode steps execute across every chunk height.
    for (k, v) in &mut model.meta {
        if k == "tokenizer.ggml.eos_token_id" {
            *v = Meta::U32(VOCAB as u32);
        }
    }
    let tmp = TempGguf::write("hyv3-rows", &model);
    let load = |cfg| {
        infr_llama::SeamModel::load_with(tmp.path(), None, cfg).expect("synthetic model load")
    };
    let prompt: Vec<u32> = (0..16).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
    row_identity::assert_row_count_identity(
        "synthetic hy_v3",
        &load,
        &infr_llama::EngineConfig::default(),
        &prompt,
        4,
        &[5, 3, 2, 1],
    );
}

#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn synthetic_hy_v3_vulkan_matches_cpu() {
    let Some(_) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let prof_ops =
        infr_testkit::switch("INFR_PROF_OPS", std::env::var_os("INFR_PROF_OPS")) == Some(true);
    if prof_ops {
        infr_prof_rt::arm_device_report();
    }
    let decode_tokens: [u32; 4] = [9, 17, 25, 33];
    let fused_f32 = hy_v3_model(true);
    let split_f32 = split_from_fused(&fused_f32);
    for (label, model, is_quant, bound) in [
        ("f32-fused", fused_f32, false, 2.0e-3f32),
        ("f32-split", split_f32, false, 2.0e-3f32),
        ("Q8_0-fused", hy_v3_q8_model(), true, 5.0e-3f32),
    ] {
        let tmp = TempGguf::write(&format!("hyv3-vk-{label}"), &model);
        let loaded = load(&tmp, "f16").expect("synthetic model load");
        if !is_quant {
            for prompt in PROMPTS {
                let want = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
                let got = loaded
                    .prefill_logits_vulkan(prompt)
                    .expect("vulkan prefill");
                let err = max_abs_diff(&want, &got);
                println!(
                    "synthetic hy_v3 ({label}, {} tok) prefill vulkan-vs-cpu max |logit diff| {err:e}",
                    prompt.len()
                );
                assert!(
                    err < bound,
                    "Vulkan misses the CPU by {err} with {label} ({} tok)",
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
            "synthetic hy_v3 ({label}) prefill+{}-decode: max |logit diff| {err:e} (max |logit| {mag:e}, rel {rel:e})",
            decode_tokens.len()
        );
        if is_quant {
            assert!(
                rel < bound,
                "hy_v3 ({label}) prefill+{}-decode rel diff on Vulkan: {rel:e} (bound {bound:e})",
                decode_tokens.len()
            );
        } else {
            assert!(
                err < bound,
                "hy_v3 ({label}) prefill+{}-decode diverges on Vulkan: {err:e} (bound {bound:e})",
                decode_tokens.len()
            );
        }
    }
}

#[test]
#[ignore = "recomputes the llama.cpp fixtures: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn synthetic_hy_v3_regenerate_llama_cpp_fixtures() {
    let Ok(exe) = std::env::var("INFR_LLAMA_DEBUG") else {
        infr_testkit::note_skip(&"INFR_LLAMA_DEBUG not set");
        return;
    };
    let model = hy_v3_model(true);
    let tmp = TempGguf::write("hyv3-oracle-regen", &model);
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
    for (prompt, fixture) in PROMPTS.into_iter().zip(ORACLE_FIXTURES) {
        let text: String = prompt.iter().map(|&i| token_text(i)).collect();
        let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &text, &args);
        assert_eq!(tokens, prompt, "llama.cpp read the prompt as other ids");
        assert_eq!(logits.len(), VOCAB);
        let ours = cpu_logits("hyv3-regen-cpu", &model, prompt);
        let mut out = format!(
            "# llama.cpp logits for the synthetic hy_v3 of synthetic_hy_v3.rs at the last\n\
             # position of its prompt, one per vocabulary id.\n\
             # llama.cpp {version}, on the CPU (`--device none`).\n\
             # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
             #   -p infr-llama --test synthetic_hy_v3 -- --ignored \\\n\
             #   synthetic_hy_v3_regenerate_llama_cpp_fixtures\n\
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
