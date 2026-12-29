//! Synthetic-GGUF harness for `minimax-m3` (MiniMax M3): per-head pre-RoPE QK-norm, partial
//! NEOX RoPE, MiniMax Sparse Attention (MSA: `attention.indexer.*`, dedicated indexer K cache,
//! block max-pool + local-force bias + per-KV-head top-k block selection), `swigluoai` FFN
//! activation, leading dense blocks, and routed + ungated shared-expert MoE.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_minimax_m3
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_minimax_m3 -- --ignored \
//!     minimax_m3_regenerate_llama_cpp_fixtures
//! ```

#[path = "support/llama_fixture.rs"]
mod llama_fixture;
#[path = "support/row_identity.rs"]
mod row_identity;

use infr_core::graph::{SWIGLU_OAI_ALPHA, SWIGLU_OAI_LIMIT};
use infr_core::tensor::DType;
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
use infr_testkit::llama_cpp::{llama_cpp_version, llama_debug_logits, write_or_compare_fixture};
use llama_fixture::{max_abs_diff, token_text};
use std::fmt::Write as _;

const N_LAYER: usize = 4;
const DENSE_LEAD: usize = 1;
const NE: usize = 64;
const NFF: usize = 48;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const HD: usize = 16;
const ROPE_DIM: usize = 8;

const IX_N_HEAD: usize = N_KV;
const IX_HEAD_SIZE: usize = 16;
const IX_BLOCK_SIZE: usize = 3;
const IX_TOP_K: usize = 2;
const IX_LOCAL_BLOCKS: usize = 1;

const N_EXPERT: usize = 8;
const N_USED: usize = 3;
const NFF_EXP: usize = 32;
const N_EXPERT_SHARED: usize = 1;
const NFF_SHEXP: usize = NFF_EXP * N_EXPERT_SHARED;
const EXPERT_WEIGHTS_SCALE: f32 = 1.75;

const VOCAB: usize = 64;
const ROPE_THETA: f32 = 10_000.0;
const RMS_EPS: f32 = 1.0e-6;

const SHORT_PROMPT: &[u32] = &[3];
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61, 14, 33, 20, 45, 7, 19];
const PROMPTS: [&[u32]; 2] = [SHORT_PROMPT, LONG_PROMPT];
const FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_minimax_m3_short_llama_cpp.txt",
    "tests/fixtures/synthetic_minimax_m3_llama_cpp.txt",
];

const ORACLE_MAX_ABS: f32 = 1e-4;
#[cfg(not(target_os = "macos"))]
const VULKAN_MAX_ABS: f32 = 1e-3;
// `llama.cpp`'s `minimax-m3.cpp` requires `--flash-attn on` to enable MSA, and `llama-graph.cpp`'s
// `build_attn` (used for the non-MSA dense layers) casts `F32` K/V to `F16` under Flash Attention
// even when `--cache-type-k f32` is passed. Using `f16` KV for the llama.cpp oracle puts both
// engines on the same K/V/indexer-K dtype on every layer.
const ORACLE_KV: &str = "f16";

#[derive(Clone)]
struct ModelSpec {
    msa_layers: Vec<bool>,
    top_k: usize,
    local_blocks: usize,
    with_qkv_bias: bool,
    quantize_exps: bool,
    uniform_qk_norm: bool,
    zero_shexp: bool,
    zero_routed: bool,
}

fn default_spec() -> ModelSpec {
    ModelSpec {
        msa_layers: vec![false, true, false, true],
        top_k: IX_TOP_K,
        local_blocks: IX_LOCAL_BLOCKS,
        with_qkv_bias: false,
        quantize_exps: false,
        uniform_qk_norm: false,
        zero_shexp: false,
        zero_routed: false,
    }
}

fn varied_gain(n: usize, phase: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.55 + 0.20 * (((i * 7 + phase) % 11) as f32 - 5.0) / 5.0)
        .collect()
}

fn minimax_m3_model(spec: &ModelSpec) -> SyntheticModel {
    let k = |key: &str| format!("minimax-m3.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let f = |key: &str, v: f32| (k(key), Meta::F32(v));

    let meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("minimax-m3".to_string()),
        ),
        u("block_count", N_LAYER),
        u("leading_dense_block_count", DENSE_LEAD),
        u("context_length", 128),
        u("embedding_length", NE),
        u("feed_forward_length", NFF),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", N_KV),
        u("attention.key_length", HD),
        u("attention.value_length", HD),
        f("attention.layer_norm_rms_epsilon", RMS_EPS),
        u("rope.dimension_count", ROPE_DIM),
        f("rope.freq_base", ROPE_THETA),
        u("expert_count", N_EXPERT),
        u("expert_used_count", N_USED),
        u("expert_feed_forward_length", NFF_EXP),
        u("expert_shared_count", N_EXPERT_SHARED),
        (k("expert_weights_norm"), Meta::Bool(true)),
        f("expert_weights_scale", EXPERT_WEIGHTS_SCALE),
        u("expert_gating_func", 2), // LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID
        u("attention.indexer.head_count", IX_N_HEAD),
        u("attention.indexer.key_length", IX_HEAD_SIZE),
        u("attention.indexer.top_k", spec.top_k),
        u("attention.indexer.block_size", IX_BLOCK_SIZE),
        u("attention.indexer.local_blocks", spec.local_blocks),
        (
            k("attention.indexer.types"),
            Meta::BoolArr(spec.msa_layers.clone()),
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

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
        TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.3)),
    ];

    for (l, &is_msa) in spec.msa_layers.iter().enumerate() {
        let mut t = |name: &str, shape: Vec<usize>, fill: Fill| {
            tensors.push(TensorSpec::new(format!("blk.{l}.{name}"), shape, fill));
        };
        t("attn_norm.weight", vec![NE], Fill::Gain);
        t("attn_q.weight", vec![NE, N_HEAD * HD], Fill::Rand(0.45));
        t("attn_k.weight", vec![NE, N_KV * HD], Fill::Rand(0.45));
        t("attn_v.weight", vec![NE, N_KV * HD], Fill::Rand(0.45));
        if spec.with_qkv_bias {
            let qb: Vec<f32> = (0..N_HEAD * HD)
                .map(|i| 0.08 * (((i + l * 3) % 7) as f32 - 3.0))
                .collect();
            let kb: Vec<f32> = (0..N_KV * HD)
                .map(|i| -0.06 * (((i + l * 5) % 5) as f32 - 2.0))
                .collect();
            let vb: Vec<f32> = (0..N_KV * HD)
                .map(|i| 0.05 * (((i + l * 2) % 9) as f32 - 4.0))
                .collect();
            t("attn_q.bias", vec![N_HEAD * HD], Fill::Exact(qb));
            t("attn_k.bias", vec![N_KV * HD], Fill::Exact(kb));
            t("attn_v.bias", vec![N_KV * HD], Fill::Exact(vb));
        }
        t("attn_output.weight", vec![N_HEAD * HD, NE], Fill::Rand(0.3));
        let qn_fill = if spec.uniform_qk_norm {
            Fill::Exact(vec![1.0; HD])
        } else {
            Fill::Exact(varied_gain(HD, l * 3 + 1))
        };
        let kn_fill = if spec.uniform_qk_norm {
            Fill::Exact(vec![1.0; HD])
        } else {
            Fill::Exact(varied_gain(HD, l * 5 + 2))
        };
        t("attn_q_norm.weight", vec![HD], qn_fill);
        t("attn_k_norm.weight", vec![HD], kn_fill);

        if is_msa {
            t(
                "indexer.q_proj.weight",
                vec![NE, IX_N_HEAD * IX_HEAD_SIZE],
                Fill::Rand(0.6),
            );
            t(
                "indexer.k_proj.weight",
                vec![NE, IX_HEAD_SIZE],
                Fill::Rand(0.6),
            );
            t(
                "indexer.q_norm.weight",
                vec![IX_HEAD_SIZE],
                Fill::Exact(varied_gain(IX_HEAD_SIZE, l * 7 + 1)),
            );
            t(
                "indexer.k_norm.weight",
                vec![IX_HEAD_SIZE],
                Fill::Exact(varied_gain(IX_HEAD_SIZE, l * 11 + 3)),
            );
        }

        t("ffn_norm.weight", vec![NE], Fill::Gain);
        if l < DENSE_LEAD {
            t("ffn_gate.weight", vec![NE, NFF], Fill::Rand(0.45));
            t("ffn_up.weight", vec![NE, NFF], Fill::Rand(0.45));
            t("ffn_down.weight", vec![NFF, NE], Fill::Rand(0.25));
        } else {
            t("ffn_gate_inp.weight", vec![NE, N_EXPERT], Fill::Rand(0.55));
            let epb: Vec<f32> = (0..N_EXPERT)
                .map(|e| 0.3 * (((e + l * 3) % 5) as f32 - 2.0))
                .collect();
            t("exp_probs_b.bias", vec![N_EXPERT], Fill::Exact(epb));
            let exp_fill = if spec.quantize_exps {
                Fill::Quant(DType::Q8_0)
            } else {
                Fill::Rand(0.4)
            };
            t(
                "ffn_gate_exps.weight",
                vec![NE, NFF_EXP, N_EXPERT],
                exp_fill.clone(),
            );
            t(
                "ffn_up_exps.weight",
                vec![NE, NFF_EXP, N_EXPERT],
                exp_fill.clone(),
            );
            let down_exp_fill = if spec.zero_routed {
                Fill::Exact(vec![0.0; NFF_EXP * NE * N_EXPERT])
            } else if spec.quantize_exps {
                Fill::Quant(DType::Q8_0)
            } else {
                Fill::Rand(0.2)
            };
            t(
                "ffn_down_exps.weight",
                vec![NFF_EXP, NE, N_EXPERT],
                down_exp_fill,
            );
            t(
                "ffn_gate_shexp.weight",
                vec![NE, NFF_SHEXP],
                Fill::Rand(0.4),
            );
            t("ffn_up_shexp.weight", vec![NE, NFF_SHEXP], Fill::Rand(0.4));
            let down_shexp_fill = if spec.zero_shexp {
                Fill::Exact(vec![0.0; NFF_SHEXP * NE])
            } else {
                Fill::Rand(0.2)
            };
            t(
                "ffn_down_shexp.weight",
                vec![NFF_SHEXP, NE],
                down_shexp_fill,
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
        .expect("synthetic minimax-m3 load")
        .prefill_logits_cpu(prompt)
        .expect("cpu prefill")
}

/// Independent analytical f32 reference implementing `minimax-m3.cpp`: per-head QK-norm, partial
/// NEOX RoPE, MSA block-sparse selection + GQA, dense GQA, and `swigluoai` leading dense +
/// routed/shared-expert MoE.
fn analytical_minimax_m3_forward(tmp: &TempGguf, prompt: &[u32], spec: &ModelSpec) -> Vec<f32> {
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
    let linear = |x: &[f32], w: &[f32], in_f: usize, out_f: usize| -> Vec<f32> {
        (0..out_f)
            .map(|o| {
                let row = &w[o * in_f..(o + 1) * in_f];
                row.iter().zip(x).map(|(&wi, &xi)| wi * xi).sum()
            })
            .collect()
    };
    let rope_neox = |x: &mut [f32], pos: usize| {
        let half = ROPE_DIM / 2;
        for p in 0..half {
            let freq = ROPE_THETA.powf(-2.0 * p as f32 / ROPE_DIM as f32);
            let angle = pos as f32 * freq;
            let (sin, cos) = angle.sin_cos();
            let a = x[p];
            let b = x[p + half];
            x[p] = a * cos - b * sin;
            x[p + half] = a * sin + b * cos;
        }
    };
    let swigluoai = |gate: &[f32], up: &[f32]| -> Vec<f32> {
        gate.iter()
            .zip(up)
            .map(|(&g_v, &u_v)| {
                let x = g_v.min(SWIGLU_OAI_LIMIT);
                let y = u_v.clamp(-SWIGLU_OAI_LIMIT, SWIGLU_OAI_LIMIT);
                (x / (1.0 + (-SWIGLU_OAI_ALPHA * x).exp())) * (y + 1.0)
            })
            .collect()
    };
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

    let n_tokens = prompt.len();
    let n_blk = n_tokens.div_ceil(IX_BLOCK_SIZE);
    let k_sel = spec.top_k.min(n_blk);
    let gqa_group = N_HEAD / N_KV;
    let scale = 1.0 / (HD as f32).sqrt();

    for (l, &is_msa) in spec.msa_layers.iter().enumerate() {
        let attn_norm = tensor(&format!("blk.{l}.attn_norm.weight"));
        let wq = tensor(&format!("blk.{l}.attn_q.weight"));
        let wk = tensor(&format!("blk.{l}.attn_k.weight"));
        let wv = tensor(&format!("blk.{l}.attn_v.weight"));
        let qb = spec
            .with_qkv_bias
            .then(|| tensor(&format!("blk.{l}.attn_q.bias")));
        let kb = spec
            .with_qkv_bias
            .then(|| tensor(&format!("blk.{l}.attn_k.bias")));
        let vb = spec
            .with_qkv_bias
            .then(|| tensor(&format!("blk.{l}.attn_v.bias")));
        let wo = tensor(&format!("blk.{l}.attn_output.weight"));
        let qn = tensor(&format!("blk.{l}.attn_q_norm.weight"));
        let kn = tensor(&format!("blk.{l}.attn_k_norm.weight"));

        let add_bias = |mut v: Vec<f32>, b: Option<&[f32]>| -> Vec<f32> {
            if let Some(b) = b {
                for (dst, &bi) in v.iter_mut().zip(b) {
                    *dst += bi;
                }
            }
            v
        };

        let mut qs = Vec::with_capacity(n_tokens);
        let mut ks = Vec::with_capacity(n_tokens);
        let mut vs = Vec::with_capacity(n_tokens);
        let mut iqs = Vec::with_capacity(n_tokens);
        let mut iks = Vec::with_capacity(n_tokens);

        let ix_wq = is_msa.then(|| tensor(&format!("blk.{l}.indexer.q_proj.weight")));
        let ix_wk = is_msa.then(|| tensor(&format!("blk.{l}.indexer.k_proj.weight")));
        let ix_qn = is_msa.then(|| tensor(&format!("blk.{l}.indexer.q_norm.weight")));
        let ix_kn = is_msa.then(|| tensor(&format!("blk.{l}.indexer.k_norm.weight")));

        for (pos, h) in hidden.iter().enumerate() {
            let xn = rms_norm(h, &attn_norm);
            let q_proj = add_bias(linear(&xn, &wq, NE, N_HEAD * HD), qb.as_deref());
            let k_proj = add_bias(linear(&xn, &wk, NE, N_KV * HD), kb.as_deref());
            let v = add_bias(linear(&xn, &wv, NE, N_KV * HD), vb.as_deref());

            let mut q = vec![0.0f32; N_HEAD * HD];
            for head in 0..N_HEAD {
                let mut hq = rms_norm(&q_proj[head * HD..(head + 1) * HD], &qn);
                rope_neox(&mut hq, pos);
                q[head * HD..(head + 1) * HD].copy_from_slice(&hq);
            }
            let mut k = vec![0.0f32; N_KV * HD];
            for head in 0..N_KV {
                let mut hk = rms_norm(&k_proj[head * HD..(head + 1) * HD], &kn);
                rope_neox(&mut hk, pos);
                k[head * HD..(head + 1) * HD].copy_from_slice(&hk);
            }
            qs.push(q);
            ks.push(k);
            vs.push(v);

            if is_msa {
                let iq_proj = linear(
                    &xn,
                    ix_wq.as_ref().expect("ix_wq"),
                    NE,
                    IX_N_HEAD * IX_HEAD_SIZE,
                );
                let ik_proj = linear(&xn, ix_wk.as_ref().expect("ix_wk"), NE, IX_HEAD_SIZE);
                let mut iq = vec![0.0f32; IX_N_HEAD * IX_HEAD_SIZE];
                for head in 0..IX_N_HEAD {
                    let mut hiq = rms_norm(
                        &iq_proj[head * IX_HEAD_SIZE..(head + 1) * IX_HEAD_SIZE],
                        ix_qn.as_ref().expect("ix_qn"),
                    );
                    rope_neox(&mut hiq, pos);
                    iq[head * IX_HEAD_SIZE..(head + 1) * IX_HEAD_SIZE].copy_from_slice(&hiq);
                }
                let mut ik = rms_norm(&ik_proj, ix_kn.as_ref().expect("ix_kn"));
                rope_neox(&mut ik, pos);
                iqs.push(iq);
                iks.push(ik);
            }
        }

        let ffn_norm = tensor(&format!("blk.{l}.ffn_norm.weight"));
        let mut next_hidden = Vec::with_capacity(n_tokens);

        for pos in 0..n_tokens {
            let mut sel_blocks_per_kvh = vec![vec![true; n_blk]; N_KV];
            if is_msa {
                for kvh in 0..N_KV {
                    let iq_h = &iqs[pos][kvh * IX_HEAD_SIZE..(kvh + 1) * IX_HEAD_SIZE];
                    let mut bmax = vec![f32::NEG_INFINITY; n_blk];
                    for (b, bm) in bmax.iter_mut().enumerate() {
                        let j0 = b * IX_BLOCK_SIZE;
                        if j0 > pos {
                            break;
                        }
                        let j1 = ((b + 1) * IX_BLOCK_SIZE).min(pos + 1);
                        let mut mx = f32::NEG_INFINITY;
                        for ik_j in &iks[j0..j1] {
                            let s: f32 = iq_h.iter().zip(ik_j).map(|(&a, &b)| a * b).sum();
                            mx = mx.max(s);
                        }
                        *bm = mx;
                    }
                    let cur_blk = pos / IX_BLOCK_SIZE;
                    for lb in 0..spec.local_blocks {
                        if let Some(b) = cur_blk.checked_sub(lb) {
                            bmax[b] += 1e30_f32;
                        }
                    }
                    let mut ranked: Vec<(f32, usize)> = bmax
                        .iter()
                        .copied()
                        .enumerate()
                        .map(|(b, s)| (s, b))
                        .collect();
                    ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                    sel_blocks_per_kvh[kvh].fill(false);
                    for &(_, b) in ranked.iter().take(k_sel) {
                        sel_blocks_per_kvh[kvh][b] = true;
                    }
                }
            }

            let mut attn_out = vec![0.0f32; N_HEAD * HD];
            for head in 0..N_HEAD {
                let kvh = head / gqa_group;
                let q_h = &qs[pos][head * HD..(head + 1) * HD];
                let mut kept = Vec::new();
                let mut scores = Vec::new();
                for kp in 0..=pos {
                    if !sel_blocks_per_kvh[kvh][kp / IX_BLOCK_SIZE] {
                        continue;
                    }
                    let k_h = &ks[kp][kvh * HD..(kvh + 1) * HD];
                    let s = q_h.iter().zip(k_h).map(|(&a, &b)| a * b).sum::<f32>() * scale;
                    kept.push(kp);
                    scores.push(s);
                }
                let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_e = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                for (&kp, &w_p) in kept.iter().zip(&scores) {
                    let prob = w_p / sum_e;
                    let v_h = &vs[kp][kvh * HD..(kvh + 1) * HD];
                    for d in 0..HD {
                        attn_out[head * HD + d] += prob * v_h[d];
                    }
                }
            }

            let sa = linear(&attn_out, &wo, N_HEAD * HD, NE);
            let ffn_inp: Vec<f32> = hidden[pos].iter().zip(&sa).map(|(&a, &b)| a + b).collect();
            let fn_out = rms_norm(&ffn_inp, &ffn_norm);

            let ffn_out = if l < DENSE_LEAD {
                let wg = tensor(&format!("blk.{l}.ffn_gate.weight"));
                let wu = tensor(&format!("blk.{l}.ffn_up.weight"));
                let wd = tensor(&format!("blk.{l}.ffn_down.weight"));
                let g_v = linear(&fn_out, &wg, NE, NFF);
                let u_v = linear(&fn_out, &wu, NE, NFF);
                let act = swigluoai(&g_v, &u_v);
                linear(&act, &wd, NFF, NE)
            } else {
                let router = tensor(&format!("blk.{l}.ffn_gate_inp.weight"));
                let epb = tensor(&format!("blk.{l}.exp_probs_b.bias"));
                let gate_exps = tensor(&format!("blk.{l}.ffn_gate_exps.weight"));
                let up_exps = tensor(&format!("blk.{l}.ffn_up_exps.weight"));
                let down_exps = tensor(&format!("blk.{l}.ffn_down_exps.weight"));
                let wg_s = tensor(&format!("blk.{l}.ffn_gate_shexp.weight"));
                let wu_s = tensor(&format!("blk.{l}.ffn_up_shexp.weight"));
                let wd_s = tensor(&format!("blk.{l}.ffn_down_shexp.weight"));

                let logits = linear(&fn_out, &router, NE, N_EXPERT);
                let probs: Vec<f32> = logits.iter().map(|&x| sigmoid(x)).collect();
                let mut ranked: Vec<(f32, usize)> = probs
                    .iter()
                    .zip(&epb)
                    .enumerate()
                    .map(|(e, (&p, &b))| (p + b, e))
                    .collect();
                ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                let sel = &ranked[..N_USED];
                let wsum: f32 = sel
                    .iter()
                    .map(|&(_, e)| probs[e])
                    .sum::<f32>()
                    .max(6.103_515_6e-5);
                let mut moe_out = vec![0.0f32; NE];
                for &(_, e) in sel {
                    let w = (probs[e] / wsum) * EXPERT_WEIGHTS_SCALE;
                    let g_off = e * NFF_EXP * NE;
                    let d_off = e * NE * NFF_EXP;
                    let g_v = linear(
                        &fn_out,
                        &gate_exps[g_off..g_off + NFF_EXP * NE],
                        NE,
                        NFF_EXP,
                    );
                    let u_v = linear(&fn_out, &up_exps[g_off..g_off + NFF_EXP * NE], NE, NFF_EXP);
                    let act = swigluoai(&g_v, &u_v);
                    let d_v = linear(&act, &down_exps[d_off..d_off + NE * NFF_EXP], NFF_EXP, NE);
                    for (dst, &dv) in moe_out.iter_mut().zip(&d_v) {
                        *dst += w * dv;
                    }
                }

                let sg_v = linear(&fn_out, &wg_s, NE, NFF_SHEXP);
                let su_v = linear(&fn_out, &wu_s, NE, NFF_SHEXP);
                let s_act = swigluoai(&sg_v, &su_v);
                let shexp_out = linear(&s_act, &wd_s, NFF_SHEXP, NE);

                moe_out
                    .into_iter()
                    .zip(shexp_out)
                    .map(|(a, b)| a + b)
                    .collect()
            };

            next_hidden.push(
                ffn_inp
                    .into_iter()
                    .zip(ffn_out)
                    .map(|(a, b)| a + b)
                    .collect(),
            );
        }
        hidden = next_hidden;
    }

    let final_h = rms_norm(&hidden[n_tokens - 1], &out_norm);
    linear(&final_h, &out_w, NE, VOCAB)
}

#[test]
fn minimax_m3_parses_config() {
    let tmp = TempGguf::write("mm3-parse", &minimax_m3_model(&default_spec()));
    let model = load(&tmp, ORACLE_KV).expect("synthetic minimax-m3 load");
    let cfg = model.config();
    assert!(cfg.minimax_m3 && cfg.qk_norm && !cfg.full_proj_qk_norm && !cfg.permute_qk_neox);
    assert_eq!(cfg.ffn_act, Some(infr_core::graph::Activation::SwigluOai));
    assert!(
        !cfg.is_msa_layer(0) && cfg.is_msa_layer(1) && !cfg.is_msa_layer(2) && cfg.is_msa_layer(3)
    );
    assert!(!cfg.is_moe_layer(0) && (1..N_LAYER).all(|l| cfg.is_moe_layer(l)));
    assert!(cfg.can_truncate_to_depth());
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "needs a Vulkan GPU"]
fn minimax_m3_vulkan_matches_cpu() {
    let Some(_) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    for (label, with_bias) in [("plain", false), ("qkv-bias", true)] {
        let mut spec = default_spec();
        spec.with_qkv_bias = with_bias;
        let model = minimax_m3_model(&spec);
        let tmp = TempGguf::write(&format!("mm3-vk-{label}"), &model);
        let mut cfg = kv_config(ORACLE_KV);
        cfg.prof.ops = infr_testkit::env_config().prof.ops;
        let loaded = infr_llama::SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(cfg))
            .expect("synthetic minimax-m3 load");
        for prompt in PROMPTS {
            let want = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
            let got = loaded
                .prefill_logits_vulkan(prompt)
                .expect("vulkan prefill");
            let err = max_abs_diff(&want, &got);
            println!(
                "synthetic minimax-m3 ({label}) at {} tokens vulkan-vs-cpu max |logit diff| \
                 {err:e}",
                prompt.len()
            );
            assert!(
                err < VULKAN_MAX_ABS,
                "Vulkan misses CPU by {err} on {label} ({} tokens)",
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
            "minimax-m3 {label} Vulkan decode ids differ from CPU"
        );
    }
}

#[test]
fn minimax_m3_cpu_matches_llama_cpp() {
    let model = minimax_m3_model(&default_spec());
    for (prompt, fixture) in PROMPTS.into_iter().zip(FIXTURES) {
        let (tokens, want) = llama_fixture::read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "{fixture} is for another prompt");
        assert_eq!(want.len(), VOCAB, "{fixture} is for another vocabulary");
        let got = cpu_logits("mm3-oracle-cpu", &model, prompt);
        let err = max_abs_diff(&want, &got);
        println!(
            "synthetic minimax-m3 at {} tokens cpu-vs-llama.cpp max |logit diff| {err:e}",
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
fn minimax_m3_cpu_matches_analytical_forward() {
    for (label, with_bias) in [("plain", false), ("qkv-bias", true)] {
        let mut spec = default_spec();
        spec.with_qkv_bias = with_bias;
        let model = minimax_m3_model(&spec);
        let tmp = TempGguf::write(&format!("mm3-ref-{label}"), &model);
        let loaded = load(&tmp, "f32").expect("synthetic minimax-m3 load");
        for prompt in PROMPTS {
            let want = analytical_minimax_m3_forward(&tmp, prompt, &spec);
            let got = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
            let err = max_abs_diff(&want, &got);
            println!(
                "synthetic minimax-m3 ({label}) at {} tokens cpu-vs-analytical max |logit diff| {err:e}",
                prompt.len()
            );
            assert!(
                err < ORACLE_MAX_ABS,
                "infr's CPU misses analytical minimax-m3 ({label}) by {err}"
            );
        }
    }
}

#[test]
fn minimax_m3_planted_ablations_move_logits() {
    let base = cpu_logits(
        "mm3-abl-base",
        &minimax_m3_model(&default_spec()),
        LONG_PROMPT,
    );

    let mut dense_instead_of_msa = default_spec();
    dense_instead_of_msa.top_k = 64;
    let got_dense = cpu_logits(
        "mm3-abl-dense",
        &minimax_m3_model(&dense_instead_of_msa),
        LONG_PROMPT,
    );
    let moved_msa = max_abs_diff(&base, &got_dense);
    println!("synthetic minimax-m3 ablated MSA (dense fallback): max|Δ| {moved_msa:e}");
    assert!(
        moved_msa > 1e-2,
        "MSA sparsity barely moved logits ({moved_msa})"
    );

    let mut no_qk_norm = default_spec();
    no_qk_norm.uniform_qk_norm = true;
    let got_no_qkn = cpu_logits("mm3-abl-qkn", &minimax_m3_model(&no_qk_norm), LONG_PROMPT);
    let moved_qkn = max_abs_diff(&base, &got_no_qkn);
    println!("synthetic minimax-m3 ablated QK-norm: max|Δ| {moved_qkn:e}");
    assert!(
        moved_qkn > 1e-2,
        "QK-norm barely moved logits ({moved_qkn})"
    );

    let mut no_shexp = default_spec();
    no_shexp.zero_shexp = true;
    let got_no_sh = cpu_logits("mm3-abl-shexp", &minimax_m3_model(&no_shexp), LONG_PROMPT);
    let moved_sh = max_abs_diff(&base, &got_no_sh);
    println!("synthetic minimax-m3 ablated shared expert: max|Δ| {moved_sh:e}");
    assert!(
        moved_sh > 1e-2,
        "shared expert barely moved logits ({moved_sh})"
    );

    let mut no_routed = default_spec();
    no_routed.zero_routed = true;
    let got_no_routed = cpu_logits("mm3-abl-routed", &minimax_m3_model(&no_routed), LONG_PROMPT);
    let moved_routed = max_abs_diff(&base, &got_no_routed);
    println!("synthetic minimax-m3 ablated routed MoE: max|Δ| {moved_routed:e}");
    assert!(
        moved_routed > 1e-2,
        "routed MoE barely moved logits ({moved_routed})"
    );
}

#[test]
fn minimax_m3_cpu_rows_give_the_same_bits_in_any_chunks() {
    let mut spec = default_spec();
    spec.quantize_exps = true;
    let tmp = TempGguf::write("mm3-rows", &minimax_m3_model(&spec));
    let load = |cfg| {
        infr_llama::SeamModel::load_with(tmp.path(), None, cfg).expect("synthetic minimax-m3 load")
    };
    let prompt: Vec<u32> = (0..28).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
    row_identity::assert_row_count_identity(
        "synthetic minimax-m3",
        &load,
        &infr_llama::EngineConfig::default(),
        &prompt,
        4,
        &[8, 3, 1],
    );
}

#[test]
#[ignore = "recomputes the llama.cpp fixtures: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn minimax_m3_regenerate_llama_cpp_fixtures() {
    let Ok(exe) = std::env::var("INFR_LLAMA_DEBUG") else {
        infr_testkit::note_skip(&"INFR_LLAMA_DEBUG not set");
        return;
    };
    let version = llama_cpp_version(&exe);
    let str_args = [
        "--cache-type-k",
        ORACLE_KV,
        "--cache-type-v",
        ORACLE_KV,
        "--flash-attn",
        "on",
        "--device",
        "none",
    ];
    let args = str_args.map(std::ffi::OsStr::new);
    let model = minimax_m3_model(&default_spec());
    let tmp = TempGguf::write("mm3-oracle-regen", &model);
    for (prompt, fixture) in PROMPTS.into_iter().zip(FIXTURES) {
        let text: String = prompt.iter().map(|&id| token_text(id)).collect();
        let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &text, &args);
        assert_eq!(tokens, prompt, "llama.cpp tokenized the prompt differently");
        assert_eq!(logits.len(), VOCAB, "llama.cpp returned another vocabulary");
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "non-finite llama.cpp logits"
        );
        let ours = cpu_logits("mm3-regen-check", &model, prompt);
        let mut out = format!(
            "# llama.cpp logits for the synthetic minimax-m3 of synthetic_minimax_m3.rs\n\
             # at the last position of its prompt, one per vocabulary id.\n\
             # llama.cpp {version}, on the CPU (`--device none --flash-attn on`).\n\
             # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
             #   -p infr-llama --test synthetic_minimax_m3 -- --ignored \\\n\
             #   minimax_m3_regenerate_llama_cpp_fixtures\n\
             # which runs: llama-debug -m <synthetic gguf> -p <prompt as text> --save-logits \\\n\
             #   --logits-output-dir <dir> {}\n\
             # infr CPU at generation: max |logit diff| {:e}\n\
             # tokens: {}\n",
            str_args.join(" "),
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
