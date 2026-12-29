//! Synthetic-GGUF parity harness for `hunyuan-dense` and `hunyuan-moe`: GQA with full-head
//! NEOX RoPE, **post-RoPE** per-head Q/K RMSNorm (`attn_q_norm`, `attn_k_norm`), SwiGLU dense
//! FFN (`hunyuan-dense`), and softmax-gated MoE summed in parallel with an ungated shared SwiGLU
//! FFN (`hunyuan-moe`).
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_hunyuan
//! cargo test -p infr-llama --test synthetic_hunyuan -- --include-ignored   # + Vulkan
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_hunyuan -- --ignored \
//!     synthetic_hunyuan_regenerate_llama_cpp_fixtures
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
const NE: usize = 64;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const HD: usize = 16;
const ROPE_DIM: usize = 16;
const NFF_DENSE: usize = 48;
const NFF_EXP: usize = 32;
const NFF_SHEXP: usize = 48;
const N_EXPERT: usize = 8;
const N_USED: usize = 2;
const VOCAB: usize = 64;
const ROPE_THETA: f32 = 10_000.0;
const RMS_EPS: f32 = 1.0e-5;

const PROMPT_1: &[u32] = &[17];
const PROMPT_7: &[u32] = &[3, 11, 5, 40, 27, 8, 61];
const DENSE_LEN1_FIXTURE: &str = "tests/fixtures/synthetic_hunyuan_dense_len1_llama_cpp.txt";
const DENSE_LEN7_FIXTURE: &str = "tests/fixtures/synthetic_hunyuan_dense_len7_llama_cpp.txt";
const MOE_LEN1_FIXTURE: &str = "tests/fixtures/synthetic_hunyuan_moe_len1_llama_cpp.txt";
const MOE_LEN7_FIXTURE: &str = "tests/fixtures/synthetic_hunyuan_moe_len7_llama_cpp.txt";

const ORACLE_MAX_ABS: f32 = 1e-4;
const VULKAN_MAX_ABS: f32 = 2e-2;

fn varied_gain(n: usize, phase: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.55 + 0.2 * (((i * 7 + phase) % 11) as f32 - 5.0) / 5.0)
        .collect()
}

fn common_meta(arch: &str, ffn: usize, pre: &str) -> Vec<(String, Meta)> {
    let k = |key: &str| format!("{arch}.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    vec![
        ("general.architecture".to_string(), Meta::Str(arch.into())),
        u("block_count", N_LAYER),
        u("context_length", 128),
        u("embedding_length", NE),
        u("feed_forward_length", ffn),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", N_KV),
        u("attention.key_length", HD),
        u("attention.value_length", HD),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        u("rope.dimension_count", ROPE_DIM),
        (k("rope.freq_base"), Meta::F32(ROPE_THETA)),
        (
            "tokenizer.ggml.model".to_string(),
            Meta::Str("gpt2".to_string()),
        ),
        ("tokenizer.ggml.pre".to_string(), Meta::Str(pre.into())),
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
    ]
}

fn hunyuan_dense_model() -> SyntheticModel {
    let meta = common_meta("hunyuan-dense", NFF_DENSE, "hunyuan-dense");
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
        t("ffn_gate.weight", vec![NE, NFF_DENSE], Fill::Rand(0.35));
        t("ffn_up.weight", vec![NE, NFF_DENSE], Fill::Rand(0.35));
        t("ffn_down.weight", vec![NFF_DENSE, NE], Fill::Rand(0.15));
    }
    SyntheticModel { meta, tensors }
}

fn hunyuan_moe_model() -> SyntheticModel {
    let k = |key: &str| format!("hunyuan-moe.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = common_meta("hunyuan-moe", NFF_EXP, "hunyuan");
    meta.extend([
        u("expert_count", N_EXPERT),
        u("expert_used_count", N_USED),
        u("expert_feed_forward_length", NFF_EXP),
        u("expert_shared_feed_forward_length", NFF_SHEXP),
    ]);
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
        t("ffn_gate_inp.weight", vec![NE, N_EXPERT], Fill::Rand(0.6));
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
        t(
            "ffn_down_exps.weight",
            vec![NFF_EXP, NE, N_EXPERT],
            Fill::Rand(0.15),
        );
        t(
            "ffn_gate_shexp.weight",
            vec![NE, NFF_SHEXP],
            Fill::Rand(0.35),
        );
        t("ffn_up_shexp.weight", vec![NE, NFF_SHEXP], Fill::Rand(0.35));
        t(
            "ffn_down_shexp.weight",
            vec![NFF_SHEXP, NE],
            Fill::Rand(0.20),
        );
    }
    SyntheticModel { meta, tensors }
}

fn hunyuan_moe_q8_model() -> SyntheticModel {
    let mut model = hunyuan_moe_model();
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
    load(&tmp, "f32")
        .expect("synthetic model load")
        .prefill_logits_cpu(prompt)
        .expect("cpu prefill")
}

/// Independent analytical f32 reference implementing `hunyuan-vl.cpp` (for `hunyuan-dense`) and
/// `hunyuan-moe.cpp` directly on raw unpermuted GGUF tensors, with selectable `pre_rope_norm`
/// so the ablation test can verify post-RoPE vs pre-RoPE QK-norm order.
fn analytical_hunyuan_forward(
    tmp: &TempGguf,
    prompt: &[u32],
    rope_theta: f32,
    pre_rope_norm: bool,
) -> Vec<f32> {
    use infr_core::WeightSource;
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open gguf");
    let is_moe = g.metadata().str("general.architecture") == Some("hunyuan-moe");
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
        let half = ROPE_DIM / 2;
        for p in 0..half {
            let freq = rope_theta.powf(-2.0 * p as f32 / ROPE_DIM as f32);
            let angle = pos as f32 * freq;
            let (sin, cos) = angle.sin_cos();
            let a = x[p];
            let b = x[p + half];
            x[p] = a * cos - b * sin;
            x[p + half] = a * sin + b * cos;
        }
    };
    let silu = |x: f32| x / (1.0 + (-x).exp());
    let softmax = |v: &[f32]| -> Vec<f32> {
        let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = v.iter().map(|&x| (x - m).exp()).collect();
        let sum: f32 = exps.iter().sum();
        exps.into_iter().map(|e| e / sum).collect()
    };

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

    let with_qkv_bias = has("blk.0.attn_q.bias");
    let add_bias = |mut v: Vec<f32>, b: Option<&[f32]>| -> Vec<f32> {
        if let Some(b) = b {
            for (dst, &bi) in v.iter_mut().zip(b) {
                *dst += bi;
            }
        }
        v
    };

    for l in 0..N_LAYER {
        let attn_norm = tensor(&format!("blk.{l}.attn_norm.weight"));
        let wq = tensor(&format!("blk.{l}.attn_q.weight"));
        let wk = tensor(&format!("blk.{l}.attn_k.weight"));
        let wv = tensor(&format!("blk.{l}.attn_v.weight"));
        let qb = with_qkv_bias.then(|| tensor(&format!("blk.{l}.attn_q.bias")));
        let kb = with_qkv_bias.then(|| tensor(&format!("blk.{l}.attn_k.bias")));
        let vb = with_qkv_bias.then(|| tensor(&format!("blk.{l}.attn_v.bias")));
        let wo = tensor(&format!("blk.{l}.attn_output.weight"));
        let qn = tensor(&format!("blk.{l}.attn_q_norm.weight"));
        let kn = tensor(&format!("blk.{l}.attn_k_norm.weight"));
        let ffn_norm = tensor(&format!("blk.{l}.ffn_norm.weight"));

        let mut qs = Vec::with_capacity(prompt.len());
        let mut ks = Vec::with_capacity(prompt.len());
        let mut vs = Vec::with_capacity(prompt.len());
        for (pos, h) in hidden.iter().enumerate() {
            let xn = rms_norm(h, &attn_norm);
            let mut q = add_bias(linear(&xn, &wq, NE, N_HEAD * HD), qb.as_deref());
            let mut k = add_bias(linear(&xn, &wk, NE, N_KV * HD), kb.as_deref());
            let v = add_bias(linear(&xn, &wv, NE, N_KV * HD), vb.as_deref());
            if pre_rope_norm {
                for head in 0..N_HEAD {
                    let s = head * HD;
                    let normed = rms_norm(&q[s..s + HD], &qn);
                    q[s..s + HD].copy_from_slice(&normed);
                    rope_neox(&mut q[s..s + HD], pos);
                }
                for head in 0..N_KV {
                    let s = head * HD;
                    let normed = rms_norm(&k[s..s + HD], &kn);
                    k[s..s + HD].copy_from_slice(&normed);
                    rope_neox(&mut k[s..s + HD], pos);
                }
            } else {
                for head in 0..N_HEAD {
                    let s = head * HD;
                    rope_neox(&mut q[s..s + HD], pos);
                    let normed = rms_norm(&q[s..s + HD], &qn);
                    q[s..s + HD].copy_from_slice(&normed);
                }
                for head in 0..N_KV {
                    let s = head * HD;
                    rope_neox(&mut k[s..s + HD], pos);
                    let normed = rms_norm(&k[s..s + HD], &kn);
                    k[s..s + HD].copy_from_slice(&normed);
                }
            }
            qs.push(q);
            ks.push(k);
            vs.push(v);
        }

        let scale = 1.0 / (HD as f32).sqrt();
        let gqa_group = N_HEAD / N_KV;
        for pos in 0..prompt.len() {
            let mut attn_out = vec![0.0f32; N_HEAD * HD];
            for head in 0..N_HEAD {
                let kv_h = head / gqa_group;
                let q_h = &qs[pos][head * HD..(head + 1) * HD];
                let scores: Vec<f32> = (0..=pos)
                    .map(|kp| {
                        let k_h = &ks[kp][kv_h * HD..(kv_h + 1) * HD];
                        q_h.iter().zip(k_h).map(|(&a, &b)| a * b).sum::<f32>() * scale
                    })
                    .collect();
                let probs = softmax(&scores);
                for (kp, prob) in probs.into_iter().enumerate() {
                    let v_h = &vs[kp][kv_h * HD..(kv_h + 1) * HD];
                    for d in 0..HD {
                        attn_out[head * HD + d] += prob * v_h[d];
                    }
                }
            }
            let sa = linear(&attn_out, &wo, N_HEAD * HD, NE);
            let ffn_inp: Vec<f32> = hidden[pos].iter().zip(&sa).map(|(&a, &b)| a + b).collect();
            let fn_x = rms_norm(&ffn_inp, &ffn_norm);
            let ffn_out = if is_moe {
                let router = tensor(&format!("blk.{l}.ffn_gate_inp.weight"));
                let gate_exps = tensor(&format!("blk.{l}.ffn_gate_exps.weight"));
                let up_exps = tensor(&format!("blk.{l}.ffn_up_exps.weight"));
                let down_exps = tensor(&format!("blk.{l}.ffn_down_exps.weight"));
                let gate_sh = tensor(&format!("blk.{l}.ffn_gate_shexp.weight"));
                let up_sh = tensor(&format!("blk.{l}.ffn_up_shexp.weight"));
                let down_sh = tensor(&format!("blk.{l}.ffn_down_shexp.weight"));

                let probs = softmax(&linear(&fn_x, &router, NE, N_EXPERT));
                let mut scored: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
                scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                let topk = &scored[..N_USED];
                let wsum: f32 = topk
                    .iter()
                    .map(|&(_, w)| w)
                    .sum::<f32>()
                    .max(f32::exp2(-14.0));
                let mut moe_out = vec![0.0f32; NE];
                for &(e, w) in topk {
                    let rw = w / wsum;
                    let g_off = e * NFF_EXP * NE;
                    let d_off = e * NE * NFF_EXP;
                    let gp = linear(&fn_x, &gate_exps[g_off..g_off + NFF_EXP * NE], NE, NFF_EXP);
                    let up = linear(&fn_x, &up_exps[g_off..g_off + NFF_EXP * NE], NE, NFF_EXP);
                    let act: Vec<f32> = gp.iter().zip(&up).map(|(&a, &b)| silu(a) * b).collect();
                    let eo = linear(&act, &down_exps[d_off..d_off + NE * NFF_EXP], NFF_EXP, NE);
                    for d in 0..NE {
                        moe_out[d] += rw * eo[d];
                    }
                }
                let g_sh = linear(&fn_x, &gate_sh, NE, NFF_SHEXP);
                let u_sh = linear(&fn_x, &up_sh, NE, NFF_SHEXP);
                let act_sh: Vec<f32> = g_sh.iter().zip(&u_sh).map(|(&a, &b)| silu(a) * b).collect();
                let sh_out = linear(&act_sh, &down_sh, NFF_SHEXP, NE);
                moe_out
                    .into_iter()
                    .zip(sh_out)
                    .map(|(a, b)| a + b)
                    .collect()
            } else {
                let wgate = tensor(&format!("blk.{l}.ffn_gate.weight"));
                let wup = tensor(&format!("blk.{l}.ffn_up.weight"));
                let wdown = tensor(&format!("blk.{l}.ffn_down.weight"));
                let gp = linear(&fn_x, &wgate, NE, NFF_DENSE);
                let up = linear(&fn_x, &wup, NE, NFF_DENSE);
                let act: Vec<f32> = gp.iter().zip(&up).map(|(&a, &b)| silu(a) * b).collect();
                linear(&act, &wdown, NFF_DENSE, NE)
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
fn synthetic_hunyuan_dense_cpu_matches_llama_cpp_at_len_1_and_7() {
    let model = hunyuan_dense_model();
    for (label, prompt, fixture) in [
        ("len1", PROMPT_1, DENSE_LEN1_FIXTURE),
        ("len7", PROMPT_7, DENSE_LEN7_FIXTURE),
    ] {
        let (tokens, want) = llama_fixture::read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "{label}: fixture prompt mismatch");
        assert_eq!(want.len(), VOCAB, "{label}: fixture vocab mismatch");
        let got = cpu_logits(&format!("hy-dense-{label}"), &model, prompt);
        let err = max_abs_diff(&want, &got);
        println!("synthetic hunyuan-dense ({label}) cpu-vs-llama.cpp max |logit diff| {err:e}");
        assert!(
            err < ORACLE_MAX_ABS,
            "hunyuan-dense ({label}) CPU misses llama.cpp by {err}"
        );
    }
}

#[test]
fn synthetic_hunyuan_moe_cpu_matches_llama_cpp_at_len_1_and_7() {
    let model = hunyuan_moe_model();
    for (label, prompt, fixture) in [
        ("len1", PROMPT_1, MOE_LEN1_FIXTURE),
        ("len7", PROMPT_7, MOE_LEN7_FIXTURE),
    ] {
        let (tokens, want) = llama_fixture::read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "{label}: fixture prompt mismatch");
        assert_eq!(want.len(), VOCAB, "{label}: fixture vocab mismatch");
        let got = cpu_logits(&format!("hy-moe-{label}"), &model, prompt);
        let err = max_abs_diff(&want, &got);
        println!("synthetic hunyuan-moe ({label}) cpu-vs-llama.cpp max |logit diff| {err:e}");
        assert!(
            err < ORACLE_MAX_ABS,
            "hunyuan-moe ({label}) CPU misses llama.cpp by {err}"
        );
    }
}

#[test]
fn synthetic_hunyuan_dense_alpha_tied_head_and_qkv_biases_match_analytical_forward() {
    let mut model = hunyuan_dense_model();
    model.tensors.retain(|t| t.name != "output.weight");
    model.meta.push((
        "hunyuan-dense.rope.scaling.alpha".to_string(),
        Meta::F32(50.0),
    ));
    for l in 0..N_LAYER {
        model.tensors.push(TensorSpec::new(
            format!("blk.{l}.attn_q.bias"),
            vec![N_HEAD * HD],
            Fill::Rand(0.35),
        ));
        model.tensors.push(TensorSpec::new(
            format!("blk.{l}.attn_k.bias"),
            vec![N_KV * HD],
            Fill::Rand(0.35),
        ));
        model.tensors.push(TensorSpec::new(
            format!("blk.{l}.attn_v.bias"),
            vec![N_KV * HD],
            Fill::Rand(0.35),
        ));
    }
    let tmp = TempGguf::write("hy-dense-alpha-bias", &model);
    let loaded = load(&tmp, "f32").expect("hunyuan-dense alpha+bias loads");
    assert!(loaded.config().qkv_bias && loaded.config().post_rope_qk_norm);
    let want = analytical_hunyuan_forward(&tmp, PROMPT_7, loaded.config().rope_theta, false);
    let got = loaded.prefill_logits_cpu(PROMPT_7).expect("cpu prefill");
    let err = max_abs_diff(&want, &got);
    assert!(
        err < ORACLE_MAX_ABS,
        "hunyuan-dense alpha+tied+bias CPU misses analytical reference by {err}"
    );
}

#[test]
fn synthetic_hunyuan_moe_cpu_matches_analytical_forward() {
    let tmp = TempGguf::write("hy-moe-analytical", &hunyuan_moe_model());
    let loaded = load(&tmp, "f32").expect("hunyuan-moe loads");
    let want = analytical_hunyuan_forward(&tmp, PROMPT_7, ROPE_THETA, false);
    let got = loaded.prefill_logits_cpu(PROMPT_7).expect("cpu prefill");
    let err = max_abs_diff(&want, &got);
    assert!(
        err < ORACLE_MAX_ABS,
        "hunyuan-moe CPU misses analytical reference by {err}"
    );
}

#[test]
fn synthetic_hunyuan_post_rope_qk_norm_and_shared_expert_move_logits() {
    // 1) Ablating Q/K norm weights (to uniform 1.0) moves logits on both dense and MoE.
    let dense_base = hunyuan_dense_model();
    let dense_want = cpu_logits("hy-dense-base", &dense_base, PROMPT_7);
    for role in ["attn_q_norm.weight", "attn_k_norm.weight"] {
        let mut m = hunyuan_dense_model();
        for t in m.tensors.iter_mut().filter(|t| t.name.ends_with(role)) {
            t.fill = Fill::Exact(vec![1.0; t.numel()]);
        }
        let got = cpu_logits("hy-dense-ablated", &m, PROMPT_7);
        let moved = max_abs_diff(&dense_want, &got);
        println!("synthetic hunyuan-dense ablated {role}: max|Δ| {moved:e}");
        assert!(
            moved > 10.0 * VULKAN_MAX_ABS,
            "hunyuan-dense {role} moves logits by only {moved}"
        );
    }

    // 2) Pre-RoPE Q/K norm differs cleanly from post-RoPE Q/K norm on the exact same weights.
    let dense_tmp = TempGguf::write("hy-dense-order", &dense_base);
    let pre_rope_logits = analytical_hunyuan_forward(&dense_tmp, PROMPT_7, ROPE_THETA, true);
    let order_diff = max_abs_diff(&dense_want, &pre_rope_logits);
    println!("synthetic hunyuan-dense post-RoPE vs pre-RoPE QK-norm max|Δ| {order_diff:e}");
    assert!(
        order_diff > 100.0 * ORACLE_MAX_ABS,
        "post-RoPE vs pre-RoPE QK-norm differs by only {order_diff}"
    );

    // 3) Hunyuan-MoE: ablating Q/K norm weights AND zeroing the ungated shared expert both move logits.
    let moe_base = hunyuan_moe_model();
    let moe_want = cpu_logits("hy-moe-base", &moe_base, PROMPT_7);
    for role in [
        "attn_q_norm.weight",
        "attn_k_norm.weight",
        "ffn_down_shexp.weight",
    ] {
        let mut m = hunyuan_moe_model();
        let val = if role == "ffn_down_shexp.weight" {
            0.0
        } else {
            1.0
        };
        for t in m.tensors.iter_mut().filter(|t| t.name.ends_with(role)) {
            t.fill = Fill::Exact(vec![val; t.numel()]);
        }
        let got = cpu_logits("hy-moe-ablated", &m, PROMPT_7);
        let moved = max_abs_diff(&moe_want, &got);
        println!("synthetic hunyuan-moe ablated {role}: max|Δ| {moved:e}");
        assert!(
            moved > 10.0 * VULKAN_MAX_ABS,
            "hunyuan-moe {role} moves logits by only {moved}"
        );
    }

    let moe_tmp = TempGguf::write("hy-moe-order", &moe_base);
    let moe_pre_rope = analytical_hunyuan_forward(&moe_tmp, PROMPT_7, ROPE_THETA, true);
    let moe_order_diff = max_abs_diff(&moe_want, &moe_pre_rope);
    println!("synthetic hunyuan-moe post-RoPE vs pre-RoPE QK-norm max|Δ| {moe_order_diff:e}");
    assert!(
        moe_order_diff > 100.0 * ORACLE_MAX_ABS,
        "hunyuan-moe post-RoPE vs pre-RoPE QK-norm differs by only {moe_order_diff}"
    );
}

#[test]
fn synthetic_hunyuan_dense_cpu_rows_give_the_same_bits_in_any_chunks() {
    let tmp = TempGguf::write("hy-dense-rows", &hunyuan_dense_model());
    let load = |cfg| {
        infr_llama::SeamModel::load_with(tmp.path(), None, cfg).expect("synthetic model load")
    };
    let prompt: Vec<u32> = (0..32).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
    row_identity::assert_row_count_identity(
        "synthetic hunyuan-dense",
        &load,
        &infr_llama::EngineConfig::default(),
        &prompt,
        4,
        &[16, 7, 3, 1],
    );
}

#[test]
fn synthetic_hunyuan_moe_cpu_rows_give_the_same_bits_in_any_chunks() {
    let tmp = TempGguf::write("hy-moe-rows", &hunyuan_moe_q8_model());
    let load = |cfg| {
        infr_llama::SeamModel::load_with(tmp.path(), None, cfg).expect("synthetic model load")
    };
    let prompt: Vec<u32> = (0..32).map(|i| (i * 13 + 3) % VOCAB as u32).collect();
    row_identity::assert_row_count_identity(
        "synthetic hunyuan-moe",
        &load,
        &infr_llama::EngineConfig::default(),
        &prompt,
        4,
        &[16, 7, 3, 1],
    );
}

#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn synthetic_hunyuan_dense_vulkan_matches_cpu() {
    let Some(_) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let prof_ops =
        infr_testkit::switch("INFR_PROF_OPS", std::env::var_os("INFR_PROF_OPS")) == Some(true);
    if prof_ops {
        infr_prof_rt::arm_device_report();
    }
    let tmp = TempGguf::write("hy-dense-vk", &hunyuan_dense_model());
    let loaded = load(&tmp, "f16").expect("synthetic model load");
    for prompt in [PROMPT_1, PROMPT_7] {
        let want = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
        let got = loaded
            .prefill_logits_vulkan(prompt)
            .expect("vulkan prefill");
        let err = max_abs_diff(&want, &got);
        println!(
            "synthetic hunyuan-dense ({} tok) vulkan-vs-cpu max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(err < 2.0e-3, "Vulkan misses CPU by {err}");
    }
    let decode_tokens: [u32; 4] = [9, 17, 25, 33];
    let cpu_f = loaded
        .forced_logits(
            infr_llama::seam::ForcedOn::Cpu,
            |_| {},
            PROMPT_7,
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
            PROMPT_7,
            decode_tokens.len(),
            infr_llama::seam::PrefillHead::All,
            None,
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
        "synthetic hunyuan-dense prefill+{}-decode: max |logit diff| {err:e} (max |logit| {mag:e}, rel {rel:e})",
        decode_tokens.len()
    );
    assert!(
        err < 2.0e-3,
        "hunyuan-dense prefill+{}-decode diverges on Vulkan: {err:e}",
        decode_tokens.len()
    );
}

#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn synthetic_hunyuan_moe_vulkan_matches_cpu() {
    let Some(_) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let prof_ops =
        infr_testkit::switch("INFR_PROF_OPS", std::env::var_os("INFR_PROF_OPS")) == Some(true);
    if prof_ops {
        infr_prof_rt::arm_device_report();
    }
    let decode_tokens: [u32; 4] = [9, 17, 25, 33];
    for (experts, model, is_quant, bound) in [
        ("f32", hunyuan_moe_model(), false, 2.0e-3f32),
        ("Q8_0", hunyuan_moe_q8_model(), true, 5.0e-3f32),
    ] {
        let tmp = TempGguf::write(&format!("hy-moe-vk-{experts}"), &model);
        let loaded = load(&tmp, "f16").expect("synthetic model load");
        if !is_quant {
            for prompt in [PROMPT_1, PROMPT_7] {
                let want = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
                let got = loaded
                    .prefill_logits_vulkan(prompt)
                    .expect("vulkan prefill");
                let err = max_abs_diff(&want, &got);
                println!(
                    "synthetic hunyuan-moe ({experts}, {} tok) prefill vulkan-vs-cpu max |logit diff| {err:e}",
                    prompt.len()
                );
                assert!(
                    err < bound,
                    "Vulkan misses CPU by {err} with {experts} experts"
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
                PROMPT_7,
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
                PROMPT_7,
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
            "synthetic hunyuan-moe ({experts}) prefill+{}-decode: max |logit diff| {err:e} (max |logit| {mag:e}, rel {rel:e})",
            decode_tokens.len()
        );
        if is_quant {
            assert!(
                rel < bound,
                "hunyuan-moe ({experts}) prefill+{}-decode rel diff on Vulkan: {rel:e} (bound {bound:e})",
                decode_tokens.len()
            );
        } else {
            assert!(
                err < bound,
                "hunyuan-moe ({experts}) prefill+{}-decode diverges on Vulkan: {err:e} (bound {bound:e})",
                decode_tokens.len()
            );
        }
    }
}

#[test]
#[ignore = "recomputes the llama.cpp fixtures: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn synthetic_hunyuan_regenerate_llama_cpp_fixtures() {
    let Ok(exe) = std::env::var("INFR_LLAMA_DEBUG") else {
        infr_testkit::note_skip(&"INFR_LLAMA_DEBUG not set");
        return;
    };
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
    let cases = [
        (
            "hunyuan-dense",
            hunyuan_dense_model(),
            PROMPT_1,
            DENSE_LEN1_FIXTURE,
        ),
        (
            "hunyuan-dense",
            hunyuan_dense_model(),
            PROMPT_7,
            DENSE_LEN7_FIXTURE,
        ),
        (
            "hunyuan-moe",
            hunyuan_moe_model(),
            PROMPT_1,
            MOE_LEN1_FIXTURE,
        ),
        (
            "hunyuan-moe",
            hunyuan_moe_model(),
            PROMPT_7,
            MOE_LEN7_FIXTURE,
        ),
    ];
    for (arch, model, prompt_ids, fixture) in cases {
        let tmp = TempGguf::write(&format!("hy-oracle-{arch}-{}", prompt_ids.len()), &model);
        let prompt: String = prompt_ids.iter().map(|&id| token_text(id)).collect();
        let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &prompt, &args);
        assert_eq!(
            tokens, prompt_ids,
            "{arch}: llama.cpp tokenized differently"
        );
        assert_eq!(logits.len(), VOCAB, "{arch}: llama.cpp vocab size mismatch");
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "{arch}: non-finite llama.cpp logits"
        );
        let ids: Vec<String> = tokens.iter().map(u32::to_string).collect();
        let mut text = format!(
            "# llama.cpp logits for the synthetic {arch} of synthetic_hunyuan.rs at the last\n\
             # position of a {}-token prompt, one per vocabulary id.\n\
             # llama.cpp {version}\n\
             # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \
             -p infr-llama --test synthetic_hunyuan -- --ignored \
             synthetic_hunyuan_regenerate_llama_cpp_fixtures\n\
             # which runs: llama-debug -m <synthetic gguf> -p <prompt as text> --save-logits \
             --logits-output-dir <dir> {}\n\
             # tokens: {}\n",
            prompt_ids.len(),
            str_args.join(" "),
            ids.join(" ")
        );
        for v in &logits {
            let _ = writeln!(text, "{v}");
        }
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(fixture);
        if let Some(written) = write_or_compare_fixture(&path, &text) {
            println!("wrote {}", written.display());
        }
    }
    println!("{version}");
}
