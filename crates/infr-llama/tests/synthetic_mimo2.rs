//! Synthetic-GGUF harness for `mimo2`: alternating SWA and full-attention layers with
//! heterogeneous KV head counts and dual RoPE bases, partial NEOX RoPE (`rope_dim < head_dim`),
//! optional per-layer `attn_sinks.weight`, `attention.value_scale`, mixed fused `attn_qkv.weight`
//! and split `attn_q/k/v.weight` layers, dense lead + sigmoid-routed MoE (with weight
//! renormalization and optional per-layer `exp_probs_b.bias`), and skipped inline NextN blocks.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_mimo2
//! cargo test -p infr-llama --test synthetic_mimo2 -- --include-ignored   # + Vulkan
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_mimo2 -- --ignored \
//!     synthetic_mimo2_regenerate_llama_cpp_fixtures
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

const N_LAYER: usize = 4;
const NE: usize = 32;
const N_HEAD: usize = 4;
const N_KV_FULL: usize = 1;
const N_KV_SWA: usize = 2;
const HD: usize = 16;
const ROPE_DIM: usize = 8; // partial NEOX RoPE (ROPE_DIM < HD)
const NFF_DENSE: usize = 64;
const N_EXPERT: usize = 6;
const N_USED: usize = 2;
const N_FF_EXP: usize = 32;
const VOCAB: usize = 64;
const WINDOW: usize = 4;
const ROPE_THETA: f32 = 1.0e6;
const SWA_ROPE_THETA: f32 = 1.0e4;
const VALUE_SCALE: f32 = 0.75;
const RMS_EPS: f32 = 1.0e-6;

const SHORT_PROMPT: &[u32] = &[3];
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61, 14, 33, 20, 47];
const PROMPTS: [&[u32]; 2] = [SHORT_PROMPT, LONG_PROMPT];
const ORACLE_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_mimo2_short_llama_cpp.txt",
    "tests/fixtures/synthetic_mimo2_llama_cpp.txt",
];
const ORACLE_MAX_ABS: f32 = 1e-4;
const ORACLE_KV: &str = "f32";

/// SWA pattern: layers 0, 2 are SWA; layers 1, 3 are full attention.
const SWA_PATTERN: [bool; N_LAYER] = [true, false, true, false];
/// Layers 1, 2 carry fused `attn_qkv.weight`; layers 0, 3 carry split `attn_q/k/v.weight`.
const FUSED_QKV: [bool; N_LAYER] = [false, true, true, false];
/// Layers 0, 2, 3 carry optional `attn_sinks.weight`; layer 1 omits it.
const HAS_SINKS: [bool; N_LAYER] = [true, false, true, true];
/// Layer 0 is dense; layers 1, 2, 3 are routed MoE.
const IS_DENSE: [bool; N_LAYER] = [true, false, false, false];
/// MoE layers 1, 3 carry optional `exp_probs_b.bias`; layer 2 omits it.
const HAS_EPB: [bool; N_LAYER] = [false, true, false, true];

fn layer_n_kv(l: usize) -> usize {
    if SWA_PATTERN[l] { N_KV_SWA } else { N_KV_FULL }
}

fn deterministic_vec(len: usize, seed: usize, amp: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = ((i * 37 + seed * 13 + 7) % 97) as f32 / 48.0 - 1.0;
            x * amp
        })
        .collect()
}

fn mimo2_model_with_nextn(n_nextn: usize) -> SyntheticModel {
    let n_layer_all = N_LAYER + n_nextn;
    let mut pattern: Vec<u32> = SWA_PATTERN.iter().map(|&b| u32::from(b)).collect();
    let mut kv_arr: Vec<u32> = (0..N_LAYER).map(|l| layer_n_kv(l) as u32).collect();
    for _ in 0..n_nextn {
        pattern.push(1);
        kv_arr.push(N_KV_SWA as u32);
    }

    let k = |key: &str| format!("mimo2.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("mimo2".to_string()),
        ),
        u("block_count", n_layer_all),
        u("context_length", 128),
        u("embedding_length", NE),
        u("feed_forward_length", NFF_DENSE),
        u("attention.head_count", N_HEAD),
        (k("attention.head_count_kv"), Meta::U32Arr(kv_arr)),
        u("attention.key_length", HD),
        u("attention.value_length", HD),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        u("attention.sliding_window", WINDOW),
        (k("attention.sliding_window_pattern"), Meta::U32Arr(pattern)),
        (k("attention.value_scale"), Meta::F32(VALUE_SCALE)),
        u("rope.dimension_count", ROPE_DIM),
        (k("rope.freq_base"), Meta::F32(ROPE_THETA)),
        (k("rope.freq_base_swa"), Meta::F32(SWA_ROPE_THETA)),
        u("expert_count", N_EXPERT),
        u("expert_used_count", N_USED),
        (
            k("expert_feed_forward_length"),
            Meta::U32Arr(vec![N_FF_EXP as u32; n_layer_all]),
        ),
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
    if n_nextn > 0 {
        meta.push(u("nextn_predict_layers", n_nextn));
    }

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
        TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.3)),
    ];
    for l in 0..N_LAYER {
        let nkv = layer_n_kv(l);
        let mut t = |name: &str, shape: Vec<usize>, fill: Fill| {
            tensors.push(TensorSpec::new(format!("blk.{l}.{name}"), shape, fill));
        };
        t("attn_norm.weight", vec![NE], Fill::Gain);
        if FUSED_QKV[l] {
            let qkv_out = (N_HEAD + 2 * nkv) * HD;
            t(
                "attn_qkv.weight",
                vec![NE, qkv_out],
                Fill::Exact(deterministic_vec(NE * qkv_out, l * 10 + 1, 0.35)),
            );
        } else {
            t("attn_q.weight", vec![NE, N_HEAD * HD], Fill::Rand(0.35));
            t("attn_k.weight", vec![NE, nkv * HD], Fill::Rand(0.35));
            t("attn_v.weight", vec![NE, nkv * HD], Fill::Rand(0.35));
        }
        t(
            "attn_output.weight",
            vec![N_HEAD * HD, NE],
            Fill::Rand(0.25),
        );
        if HAS_SINKS[l] {
            let sinks = (0..N_HEAD)
                .map(|h| 1.2 + (l * 2 + h) as f32 * 0.5)
                .collect();
            t("attn_sinks.weight", vec![N_HEAD], Fill::Exact(sinks));
        }
        t("ffn_norm.weight", vec![NE], Fill::Gain);
        if IS_DENSE[l] {
            t("ffn_gate.weight", vec![NE, NFF_DENSE], Fill::Rand(0.3));
            t("ffn_up.weight", vec![NE, NFF_DENSE], Fill::Rand(0.3));
            t("ffn_down.weight", vec![NFF_DENSE, NE], Fill::Rand(0.2));
        } else {
            t(
                "ffn_gate_inp.weight",
                vec![NE, N_EXPERT],
                Fill::Exact(deterministic_vec(NE * N_EXPERT, l * 10 + 2, 0.6)),
            );
            t(
                "ffn_gate_exps.weight",
                vec![NE, N_FF_EXP, N_EXPERT],
                Fill::Rand(0.35),
            );
            t(
                "ffn_up_exps.weight",
                vec![NE, N_FF_EXP, N_EXPERT],
                Fill::Rand(0.35),
            );
            t(
                "ffn_down_exps.weight",
                vec![N_FF_EXP, NE, N_EXPERT],
                Fill::Rand(0.15),
            );
            if HAS_EPB[l] {
                let epb = (0..N_EXPERT)
                    .map(|e| ((e as f32) - 2.5) * 0.45 + (l as f32) * 0.1)
                    .collect();
                t("exp_probs_b.bias", vec![N_EXPERT], Fill::Exact(epb));
            }
        }
    }
    for l in N_LAYER..n_layer_all {
        let mut t = |name: &str, shape: Vec<usize>, fill: Fill| {
            tensors.push(TensorSpec::new(format!("blk.{l}.{name}"), shape, fill));
        };
        t("nextn.eh_proj.weight", vec![2 * NE, NE], Fill::Rand(0.2));
        t("nextn.enorm.weight", vec![NE], Fill::Gain);
        t("nextn.hnorm.weight", vec![NE], Fill::Gain);
        t("attn_norm.weight", vec![NE], Fill::Gain);
        t(
            "attn_qkv.weight",
            vec![NE, (N_HEAD + 2 * N_KV_SWA) * HD],
            Fill::Rand(0.2),
        );
        t("attn_output.weight", vec![N_HEAD * HD, NE], Fill::Rand(0.2));
        t("ffn_norm.weight", vec![NE], Fill::Gain);
        t("ffn_gate.weight", vec![NE, NFF_DENSE], Fill::Rand(0.2));
        t("ffn_up.weight", vec![NE, NFF_DENSE], Fill::Rand(0.2));
        t("ffn_down.weight", vec![NFF_DENSE, NE], Fill::Rand(0.2));
    }
    SyntheticModel { meta, tensors }
}

fn mimo2_model() -> SyntheticModel {
    mimo2_model_with_nextn(0)
}

fn mimo2_q8_model() -> SyntheticModel {
    let mut model = mimo2_model();
    for t in &mut model.tensors {
        if t.name.starts_with("blk.")
            && (t.name.contains("attn_") || t.name.contains("ffn_"))
            && t.name.ends_with(".weight")
            && !t.name.ends_with("attn_norm.weight")
            && !t.name.ends_with("ffn_norm.weight")
            && !t.name.ends_with("attn_sinks.weight")
            && !t.name.ends_with("ffn_gate_inp.weight")
        {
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

/// Independent analytical f32 reference implementing `mimo2.cpp` on raw unpermuted GGUF tensors:
/// partial NEOX RoPE, dual RoPE bases (`SWA_ROPE_THETA` vs `ROPE_THETA`), SWA masking, optional
/// `attn_sinks`, `attention.value_scale`, fused `attn_qkv` and split `attn_q/k/v`, dense lead, and
/// sigmoid MoE with weight renormalization + optional `exp_probs_b.bias`.
fn analytical_mimo2_forward(tmp: &TempGguf, prompt: &[u32]) -> Vec<f32> {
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
    let rope_neox_partial = |x: &mut [f32], pos: usize, base: f32| {
        let half = ROPE_DIM / 2;
        for p in 0..half {
            let freq = base.powf(-2.0 * p as f32 / ROPE_DIM as f32);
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
    let out_w = tensor("output.weight");

    let mut hidden: Vec<Vec<f32>> = prompt
        .iter()
        .map(|&id| {
            let s = id as usize * NE;
            tok_embd[s..s + NE].to_vec()
        })
        .collect();

    for (l, &swa) in SWA_PATTERN.iter().enumerate() {
        let nkv = layer_n_kv(l);
        let base = if swa { SWA_ROPE_THETA } else { ROPE_THETA };
        let attn_norm = tensor(&format!("blk.{l}.attn_norm.weight"));
        let wo = tensor(&format!("blk.{l}.attn_output.weight"));
        let sinks = has(&format!("blk.{l}.attn_sinks.weight"))
            .then(|| tensor(&format!("blk.{l}.attn_sinks.weight")));
        let ffn_norm = tensor(&format!("blk.{l}.ffn_norm.weight"));

        let qrow = N_HEAD * HD;
        let kvrow = nkv * HD;
        let (wq_opt, wk_opt, wv_opt, wqkv_opt) = if has(&format!("blk.{l}.attn_qkv.weight")) {
            (
                None,
                None,
                None,
                Some(tensor(&format!("blk.{l}.attn_qkv.weight"))),
            )
        } else {
            (
                Some(tensor(&format!("blk.{l}.attn_q.weight"))),
                Some(tensor(&format!("blk.{l}.attn_k.weight"))),
                Some(tensor(&format!("blk.{l}.attn_v.weight"))),
                None,
            )
        };

        let mut qs = Vec::with_capacity(prompt.len());
        let mut ks = Vec::with_capacity(prompt.len());
        let mut vs = Vec::with_capacity(prompt.len());
        for (pos, h) in hidden.iter().enumerate() {
            let xn = rms_norm(h, &attn_norm);
            let (mut q, mut k, v) = if let Some(wqkv) = wqkv_opt.as_ref() {
                let qkv = linear(&xn, wqkv, NE, qrow + 2 * kvrow);
                (
                    qkv[..qrow].to_vec(),
                    qkv[qrow..qrow + kvrow].to_vec(),
                    qkv[qrow + kvrow..].to_vec(),
                )
            } else {
                (
                    linear(&xn, wq_opt.as_ref().expect("wq"), NE, qrow),
                    linear(&xn, wk_opt.as_ref().expect("wk"), NE, kvrow),
                    linear(&xn, wv_opt.as_ref().expect("wv"), NE, kvrow),
                )
            };
            for head in 0..N_HEAD {
                rope_neox_partial(&mut q[head * HD..(head + 1) * HD], pos, base);
            }
            for head in 0..nkv {
                rope_neox_partial(&mut k[head * HD..(head + 1) * HD], pos, base);
            }
            qs.push(q);
            ks.push(k);
            vs.push(v);
        }

        let scale = 1.0 / (HD as f32).sqrt();
        let gqa_group = N_HEAD / nkv;
        for pos in 0..prompt.len() {
            let lo = if swa {
                (pos + 1).saturating_sub(WINDOW)
            } else {
                0
            };
            let mut attn_out = vec![0.0f32; qrow];
            for head in 0..N_HEAD {
                let kv_h = head / gqa_group;
                let q_h = &qs[pos][head * HD..(head + 1) * HD];
                let mut scores: Vec<f32> = (lo..=pos)
                    .map(|kp| {
                        let k_h = &ks[kp][kv_h * HD..(kv_h + 1) * HD];
                        q_h.iter().zip(k_h).map(|(&a, &b)| a * b).sum::<f32>() * scale
                    })
                    .collect();
                let mut max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                if let Some(sv) = sinks.as_ref().map(|s| s[head]) {
                    max_s = max_s.max(sv);
                }
                let mut sum_e = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                if let Some(sv) = sinks.as_ref().map(|s| s[head]) {
                    sum_e += (sv - max_s).exp();
                }
                for (idx, &w_p) in scores.iter().enumerate() {
                    let kp = lo + idx;
                    let prob = w_p / sum_e;
                    let v_h = &vs[kp][kv_h * HD..(kv_h + 1) * HD];
                    for d in 0..HD {
                        attn_out[head * HD + d] += prob * v_h[d];
                    }
                }
            }
            let mut sa = linear(&attn_out, &wo, qrow, NE);
            for v in &mut sa {
                *v *= VALUE_SCALE;
            }
            let ffn_inp: Vec<f32> = hidden[pos].iter().zip(&sa).map(|(&a, &b)| a + b).collect();
            let fn_x = rms_norm(&ffn_inp, &ffn_norm);
            let ffn_out = if !has(&format!("blk.{l}.ffn_gate_inp.weight")) {
                let wgate = tensor(&format!("blk.{l}.ffn_gate.weight"));
                let wup = tensor(&format!("blk.{l}.ffn_up.weight"));
                let wdown = tensor(&format!("blk.{l}.ffn_down.weight"));
                let gp = linear(&fn_x, &wgate, NE, NFF_DENSE);
                let up = linear(&fn_x, &wup, NE, NFF_DENSE);
                let act: Vec<f32> = gp.iter().zip(&up).map(|(&gv, &uv)| silu(gv) * uv).collect();
                linear(&act, &wdown, NFF_DENSE, NE)
            } else {
                let router = tensor(&format!("blk.{l}.ffn_gate_inp.weight"));
                let gate_exps = tensor(&format!("blk.{l}.ffn_gate_exps.weight"));
                let up_exps = tensor(&format!("blk.{l}.ffn_up_exps.weight"));
                let down_exps = tensor(&format!("blk.{l}.ffn_down_exps.weight"));
                let epb = has(&format!("blk.{l}.exp_probs_b.bias"))
                    .then(|| tensor(&format!("blk.{l}.exp_probs_b.bias")));
                let r_logits = linear(&fn_x, &router, NE, N_EXPERT);
                let probs: Vec<f32> = r_logits.into_iter().map(sigmoid).collect();
                let mut sel: Vec<(usize, f32)> = (0..N_EXPERT)
                    .map(|e| (e, probs[e] + epb.as_ref().map_or(0.0, |b| b[e])))
                    .collect();
                sel.sort_by(|a, b| b.1.total_cmp(&a.1));
                let chosen: Vec<usize> = sel.into_iter().take(N_USED).map(|(e, _)| e).collect();
                let w_sum: f32 = chosen
                    .iter()
                    .map(|&e| probs[e])
                    .sum::<f32>()
                    .max(2.0f32.powi(-14));
                let mut moe_acc = vec![0.0f32; NE];
                for e in chosen {
                    let w = probs[e] / w_sum;
                    let g_off = e * NE * N_FF_EXP;
                    let d_off = e * N_FF_EXP * NE;
                    let gp = linear(
                        &fn_x,
                        &gate_exps[g_off..g_off + NE * N_FF_EXP],
                        NE,
                        N_FF_EXP,
                    );
                    let up = linear(&fn_x, &up_exps[g_off..g_off + NE * N_FF_EXP], NE, N_FF_EXP);
                    let act: Vec<f32> =
                        gp.iter().zip(&up).map(|(&gv, &uv)| silu(gv) * uv).collect();
                    let down = linear(&act, &down_exps[d_off..d_off + N_FF_EXP * NE], N_FF_EXP, NE);
                    for d in 0..NE {
                        moe_acc[d] += w * down[d];
                    }
                }
                moe_acc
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
fn synthetic_mimo2_parses_config_and_shapes() {
    let tmp = TempGguf::write("mimo2-synth-parse", &mimo2_model());
    let model = load(&tmp, "f16").expect("synthetic mimo2 load");
    let c = model.config();
    assert!(c.mimo2 && c.permute_qk_neox && !c.qk_norm && c.optional_router_bias);
    assert_eq!((c.n_layer, c.n_embd, c.n_ff), (N_LAYER, NE, NFF_DENSE));
    assert_eq!(
        (c.n_head, c.n_kv, c.n_kv_swa),
        (N_HEAD, N_KV_FULL, N_KV_SWA)
    );
    assert_eq!((c.head_dim, c.rope_dim), (HD, ROPE_DIM));
    assert_eq!(c.swa_window, WINDOW);
    assert_eq!(
        (c.rope_theta, c.swa_rope_theta),
        (ROPE_THETA, SWA_ROPE_THETA)
    );
    assert_eq!(c.attn_value_scale, VALUE_SCALE);
    assert_eq!(c.mimo2_dense_layers, IS_DENSE);
    for l in 0..N_LAYER {
        assert_eq!(c.is_swa_layer(l), SWA_PATTERN[l]);
        assert_eq!(c.layer_n_kv(l), layer_n_kv(l));
        assert_eq!(c.is_moe_layer(l), !IS_DENSE[l]);
    }
}

#[test]
fn synthetic_mimo2_cpu_matches_llama_cpp() {
    let model = mimo2_model();
    for (prompt, fixture) in PROMPTS.into_iter().zip(ORACLE_FIXTURES) {
        let (tokens, want) = llama_fixture::read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "{fixture} is for another prompt");
        assert_eq!(want.len(), VOCAB, "{fixture} is for another vocabulary");
        let got = cpu_logits("mimo2-oracle-cpu", &model, prompt);
        let err = max_abs_diff(&want, &got);
        println!(
            "synthetic mimo2 at {} tokens, cpu-vs-llama.cpp max |logit diff| {err:e}",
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
fn synthetic_mimo2_cpu_matches_analytical_forward_and_skips_nextn() {
    let model = mimo2_model();
    let tmp = TempGguf::write("mimo2-analytical", &model);
    let want = analytical_mimo2_forward(&tmp, LONG_PROMPT);
    let got = load(&tmp, ORACLE_KV)
        .expect("mimo2 load")
        .prefill_logits_cpu(LONG_PROMPT)
        .expect("cpu prefill");
    let err = max_abs_diff(&want, &got);
    assert!(
        err < ORACLE_MAX_ABS,
        "mimo2 CPU misses analytical reference by {err}"
    );

    let with_nextn = mimo2_model_with_nextn(2);
    let nextn_got = cpu_logits("mimo2-nextn-skip", &with_nextn, LONG_PROMPT);
    let nextn_err = max_abs_diff(&got, &nextn_got);
    assert!(
        nextn_err < 1e-6,
        "inline NextN layers changed trunk logits by {nextn_err}"
    );
}

#[test]
fn synthetic_mimo2_swa_sinks_bias_value_scale_and_swa_rope_move_logits() {
    let base = mimo2_model();
    let want = cpu_logits("mimo2-ablate-base", &base, LONG_PROMPT);

    let mut wide_window = mimo2_model();
    for (k, v) in &mut wide_window.meta {
        if k == "mimo2.attention.sliding_window" {
            *v = Meta::U32(64);
        }
    }
    let swa_diff = max_abs_diff(
        &want,
        &cpu_logits("mimo2-ablate-swa", &wide_window, LONG_PROMPT),
    );
    assert!(
        swa_diff > 1e-3,
        "sliding_window moved logits by only {swa_diff}"
    );

    let mut no_sinks = mimo2_model();
    no_sinks
        .tensors
        .retain(|t| !t.name.ends_with("attn_sinks.weight"));
    let sinks_diff = max_abs_diff(
        &want,
        &cpu_logits("mimo2-ablate-sinks", &no_sinks, LONG_PROMPT),
    );
    assert!(
        sinks_diff > 1e-3,
        "attn_sinks moved logits by only {sinks_diff}"
    );

    let mut zero_epb = mimo2_model();
    for t in zero_epb
        .tensors
        .iter_mut()
        .filter(|t| t.name.ends_with("exp_probs_b.bias"))
    {
        t.fill = Fill::Exact(vec![0.0; t.numel()]);
    }
    let epb_diff = max_abs_diff(
        &want,
        &cpu_logits("mimo2-ablate-epb", &zero_epb, LONG_PROMPT),
    );
    assert!(
        epb_diff > 1e-3,
        "exp_probs_b.bias moved logits by only {epb_diff}"
    );

    let mut unit_vscale = mimo2_model();
    unit_vscale
        .meta
        .retain(|(k, _)| k != "mimo2.attention.value_scale");
    let vscale_diff = max_abs_diff(
        &want,
        &cpu_logits("mimo2-ablate-vscale", &unit_vscale, LONG_PROMPT),
    );
    assert!(
        vscale_diff > 1e-3,
        "attention.value_scale moved logits by only {vscale_diff}"
    );

    let mut same_rope_base = mimo2_model();
    for (k, v) in &mut same_rope_base.meta {
        if k == "mimo2.rope.freq_base_swa" {
            *v = Meta::F32(ROPE_THETA);
        }
    }
    let rope_diff = max_abs_diff(
        &want,
        &cpu_logits("mimo2-ablate-swa-rope", &same_rope_base, LONG_PROMPT),
    );
    assert!(
        rope_diff > 1e-3,
        "rope.freq_base_swa moved logits by only {rope_diff}"
    );
}

#[test]
fn synthetic_mimo2_cpu_rows_give_the_same_bits_in_any_chunks() {
    let tmp = TempGguf::write("mimo2-rows", &mimo2_q8_model());
    let load = |cfg| {
        infr_llama::SeamModel::load_with(tmp.path(), None, cfg).expect("synthetic model load")
    };
    let prompt: Vec<u32> = (0..16).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
    row_identity::assert_row_count_identity(
        "synthetic mimo2",
        &load,
        &infr_llama::EngineConfig::default(),
        &prompt,
        4,
        &[5, 3, 2, 1],
    );
}

#[cfg(not(target_os = "macos"))]
fn mimo2_fast_sinks_model() -> SyntheticModel {
    const FAST_HD: usize = 128;
    const FAST_ROPE_DIM: usize = 64;
    const FAST_WINDOW: usize = 192;
    let to_q8_0 = |vals: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity((vals.len() / 32) * 34);
        for chunk in vals.as_chunks::<32>().0 {
            let amax = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let d = amax / 127.0;
            let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
            out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
            for &v in chunk {
                out.push(((v * inv).round_ties_even().clamp(-127.0, 127.0) as i8) as u8);
            }
        }
        out
    };
    let mut model = mimo2_model();
    for (k, v) in &mut model.meta {
        match k.as_str() {
            "mimo2.context_length" => *v = Meta::U32(512),
            "mimo2.attention.key_length" | "mimo2.attention.value_length" => {
                *v = Meta::U32(FAST_HD as u32);
            }
            "mimo2.rope.dimension_count" => *v = Meta::U32(FAST_ROPE_DIM as u32),
            "mimo2.attention.sliding_window" => *v = Meta::U32(FAST_WINDOW as u32),
            _ => {}
        }
    }
    for t in &mut model.tensors {
        let Some(rest) = t.name.strip_prefix("blk.") else {
            continue;
        };
        let Some((layer_str, role)) = rest.split_once('.') else {
            continue;
        };
        let l: usize = layer_str.parse().expect("layer index");
        let nkv = layer_n_kv(l);
        match role {
            "attn_qkv.weight" => {
                let qkv_out = (N_HEAD + 2 * nkv) * FAST_HD;
                t.shape = vec![NE, qkv_out];
                t.fill = Fill::Exact(deterministic_vec(NE * qkv_out, l * 10 + 1, 0.35));
            }
            "attn_q.weight" => {
                t.shape = vec![NE, N_HEAD * FAST_HD];
                t.fill = Fill::Rand(0.35);
            }
            "attn_k.weight" | "attn_v.weight" => {
                t.shape = vec![NE, nkv * FAST_HD];
                t.fill = Fill::Rand(0.35);
            }
            "attn_output.weight" => {
                t.shape = vec![N_HEAD * FAST_HD, NE];
                t.fill = Fill::Rand(0.25);
            }
            "ffn_gate_exps.weight" | "ffn_up_exps.weight" => {
                let vals = deterministic_vec(t.numel(), l * 20 + role.len(), 0.25);
                t.fill = Fill::Encoded(DType::Q8_0, to_q8_0(&vals));
            }
            "ffn_down_exps.weight" => {
                let vals = deterministic_vec(t.numel(), l * 20 + 7, 0.15);
                t.fill = Fill::Encoded(DType::Q8_0, to_q8_0(&vals));
            }
            _ => {}
        }
    }
    model
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn synthetic_mimo2_vulkan_matches_cpu() {
    let Some(_) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let prof_ops = infr_testkit::env_config().prof.ops;
    if prof_ops {
        infr_prof_rt::arm_device_report();
    }
    let decode_tokens: [u32; 4] = [9, 17, 25, 33];
    for (label, model, is_quant, bound) in [
        ("f32", mimo2_model(), false, 2.0e-3f32),
        ("Q8_0", mimo2_q8_model(), true, 5.0e-3f32),
    ] {
        let tmp = TempGguf::write(&format!("mimo2-vk-{label}"), &model);
        let loaded = load(&tmp, "f16").expect("synthetic model load");
        if !is_quant {
            for prompt in PROMPTS {
                let want = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
                let got = loaded
                    .prefill_logits_vulkan(prompt)
                    .expect("vulkan prefill");
                let err = max_abs_diff(&want, &got);
                println!(
                    "synthetic mimo2 ({label}, {} tok) prefill vulkan-vs-cpu max |logit diff| {err:e}",
                    prompt.len()
                );
                assert!(
                    err < bound,
                    "Vulkan misses the CPU by {err} with {label} ({} tok)",
                    prompt.len()
                );
            }
        }
        let cpu_on = infr_llama::seam::ForcedOn::Cpu;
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
            "synthetic mimo2 ({label}) prefill+{}-decode: max |logit diff| {err:e} (max |logit| {mag:e}, rel {rel:e})",
            decode_tokens.len()
        );
        if is_quant {
            let cpu_ref = loaded
                .forced_logits(
                    infr_llama::seam::ForcedOn::CpuReference,
                    |_| {},
                    LONG_PROMPT,
                    decode_tokens.len(),
                    infr_llama::seam::PrefillHead::All,
                    None,
                    |step, _| decode_tokens[step],
                )
                .expect("cpu ref forced_logits");
            let cpu_vs_ref = max_abs_diff(&cpu_ref.logits, &cpu_f.logits);
            let vk_f32_act = loaded
                .forced_logits(
                    infr_llama::seam::ForcedOn::Vulkan,
                    |c| {
                        c.prof.ops = prof_ops;
                        c.kernels.vulkan.tune.pin("mmv_mw.decode_int8", "false");
                        c.kernels.vulkan.tune.pin("mmv_mrow.enabled", "false");
                        c.kernels.vulkan.tune.pin("mmv_decode.enabled", "false");
                        c.kernels.vulkan.tune.pin("gemm.mmq", "false");
                        c.kernels.vulkan.tune.pin("gemm.quant_coopmat", "false");
                        c.kernels.vulkan.tune.pin("moe.int8_experts", "false");
                    },
                    LONG_PROMPT,
                    decode_tokens.len(),
                    infr_llama::seam::PrefillHead::All,
                    cpu_ref.routing.as_ref(),
                    |step, _| decode_tokens[step],
                )
                .expect("vulkan f32-act forced_logits");
            let f32_err = max_abs_diff(&cpu_ref.logits, &vk_f32_act.logits);
            let f32_rel = f32_err / mag;
            println!(
                "synthetic mimo2 ({label}, f32-act) prefill+{}-decode: max |logit diff| {f32_err:e} (rel {f32_rel:e}, cpu-vs-ref {cpu_vs_ref:e})",
                decode_tokens.len()
            );
            assert!(
                f32_rel < bound,
                "mimo2 ({label}, f32-act) rel diff on Vulkan: {f32_rel:e} (bound {bound:e})"
            );
        } else {
            assert!(
                err < bound,
                "mimo2 ({label}) prefill+{}-decode diverges on Vulkan: {err:e} (bound {bound:e})",
                decode_tokens.len()
            );
        }
    }

    // Fast `attn_sinks` parity + dispatch check: HD=128, WINDOW=192, 256-token batched prefill
    // + 4-step decode across both f16 KV (fast Flash/Nonfa/SplitK sinks) and q8_0 KV (record-once
    // replay with `attn_combine_live_sinks`) must execute with zero scalar `attn_kv*` fallback.
    let fast_prompt: Vec<u32> = (0..256)
        .map(|i| ((i * 11 + 3) % (VOCAB - 3) + 3) as u32)
        .collect();
    let fast_tmp = TempGguf::write("mimo2-vk-fast-sinks", &mimo2_fast_sinks_model());
    for kv in ["f16", "q8_0"] {
        let fast_loaded = load(&fast_tmp, kv).expect("fast sinks mimo2 load");
        let cpu_ref = fast_loaded
            .forced_logits(
                infr_llama::seam::ForcedOn::CpuReference,
                |_| {},
                &fast_prompt,
                decode_tokens.len(),
                infr_llama::seam::PrefillHead::All,
                None,
                |step, _| decode_tokens[step],
            )
            .expect("cpu ref fast sinks forced_logits");
        let vk_f = fast_loaded
            .forced_logits(
                infr_llama::seam::ForcedOn::Vulkan,
                |c| {
                    c.prof.ops = prof_ops;
                },
                &fast_prompt,
                decode_tokens.len(),
                infr_llama::seam::PrefillHead::All,
                cpu_ref.routing.as_ref(),
                |step, _| decode_tokens[step],
            )
            .expect("vulkan fast sinks forced_logits");
        let vk_static = fast_loaded
            .forced_logits(
                infr_llama::seam::ForcedOn::Vulkan,
                |c| {
                    c.prof.ops = prof_ops;
                    c.kernels.vulkan.replay = false;
                },
                &fast_prompt,
                decode_tokens.len(),
                infr_llama::seam::PrefillHead::All,
                cpu_ref.routing.as_ref(),
                |step, _| decode_tokens[step],
            )
            .expect("vulkan static fast sinks forced_logits");
        let mag = cpu_ref
            .logits
            .iter()
            .fold(0.0f32, |m, &v| m.max(v.abs()))
            .max(1.0);
        let err = max_abs_diff(&cpu_ref.logits, &vk_f.logits);
        let rel = err / mag;
        let replay_diff = max_abs_diff(&vk_f.logits, &vk_static.logits);
        println!(
            "synthetic mimo2 fast-sinks (kv={kv}) prefill+{}-decode: max |logit diff| {err:e} (max |logit| {mag:e}, rel {rel:e}, replay-vs-static {replay_diff:e}), kernels={:?}",
            decode_tokens.len(),
            vk_f.kernels
        );
        let fast_bound = if kv == "f16" { 5.0e-3 } else { 5.0e-2 };
        assert!(
            rel < fast_bound,
            "mimo2 fast-sinks (kv={kv}) diverges on Vulkan: {err:e} (rel {rel:e}, bound {fast_bound:e})"
        );
        assert_eq!(
            replay_diff, 0.0,
            "mimo2 fast-sinks (kv={kv}) decode replay diverges from static: {replay_diff:e}"
        );
        assert!(
            vk_f.kernels.iter().any(|k| k.contains("sinks")),
            "expected fast sinks kernels on mimo2 (kv={kv}), got {:?}",
            vk_f.kernels
        );
        assert!(
            !vk_f.kernels.iter().any(|k| k.starts_with("attn_kv")),
            "mimo2 fast-sinks (kv={kv}) must not fall back to scalar attn_kv: {:?}",
            vk_f.kernels
        );
    }
}

#[test]
#[ignore = "recomputes the llama.cpp fixtures: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn synthetic_mimo2_regenerate_llama_cpp_fixtures() {
    let Ok(exe) = std::env::var("INFR_LLAMA_DEBUG") else {
        infr_testkit::note_skip(&"INFR_LLAMA_DEBUG not set");
        return;
    };
    let model = mimo2_model();
    let tmp = TempGguf::write("mimo2-oracle-regen", &model);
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
        let ours = cpu_logits("mimo2-regen-cpu", &model, prompt);
        let mut out = format!(
            "# llama.cpp logits for the synthetic mimo2 of synthetic_mimo2.rs at the last\n\
             # position of its prompt, one per vocabulary id.\n\
             # llama.cpp {version}, on the CPU (`--device none`).\n\
             # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
             #   -p infr-llama --test synthetic_mimo2 -- --ignored \\\n\
             #   synthetic_mimo2_regenerate_llama_cpp_fixtures\n\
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
