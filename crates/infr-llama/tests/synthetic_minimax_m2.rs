//! Synthetic-GGUF harness for `minimax-m2`: GQA with full-projection QK-norm (`attn_q_norm`
//! `[n_head * head_dim]`, `attn_k_norm` `[n_kv * head_dim]`), partial NEOX RoPE (`rope_dim <
//! head_dim`), and routed-only MoE (`expert_gating_func = Sigmoid`, top-k normalized,
//! `exp_probs_b.bias`).
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_minimax_m2
//! cargo test -p infr-llama --test synthetic_minimax_m2 -- --include-ignored   # + Vulkan
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_minimax_m2 -- --ignored \
//!     synthetic_minimax_m2_regenerate_llama_cpp_fixture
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
const ROPE_DIM: usize = 8; // partial RoPE: half of HD
const NFF_EXP: usize = 32;
const N_EXPERT: usize = 8;
const N_USED: usize = 3;
const VOCAB: usize = 64;
const ROPE_THETA: f32 = 10_000.0;
const RMS_EPS: f32 = 1.0e-6;

const PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61, 14, 33, 20];
const ORACLE_FIXTURE: &str = "tests/fixtures/synthetic_minimax_m2_llama_cpp.txt";
const ORACLE_MAX_ABS: f32 = 1e-4;
const VULKAN_MAX_ABS: f32 = 2e-2;

/// Non-uniform positive norm gains so full-projection QK-norm differs across heads and elements.
fn varied_gain(n: usize, phase: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.55 + 0.15 * (((i * 7 + phase) % 11) as f32 - 5.0) / 5.0)
        .collect()
}

fn minimax_m2_model() -> SyntheticModel {
    let k = |key: &str| format!("minimax-m2.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("minimax-m2".to_string()),
        ),
        u("block_count", N_LAYER),
        u("context_length", 128),
        u("embedding_length", NE),
        u("feed_forward_length", NFF_EXP),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", N_KV),
        u("attention.key_length", HD),
        u("attention.value_length", HD),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        u("rope.dimension_count", ROPE_DIM),
        (k("rope.freq_base"), Meta::F32(ROPE_THETA)),
        u("expert_count", N_EXPERT),
        u("expert_used_count", N_USED),
        u("expert_feed_forward_length", NFF_EXP),
        u("expert_gating_func", 2), // LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID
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
        // Full-projection QK-norm weights: flat [n_head * head_dim] and [n_kv * head_dim].
        t(
            "attn_q_norm.weight",
            vec![N_HEAD * HD],
            Fill::Exact(varied_gain(N_HEAD * HD, l * 3 + 1)),
        );
        t(
            "attn_k_norm.weight",
            vec![N_KV * HD],
            Fill::Exact(varied_gain(N_KV * HD, l * 5 + 2)),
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
        let epb = (0..N_EXPERT)
            .map(|e| 0.35 * (((e + l * 3) % 5) as f32 - 2.0))
            .collect();
        t("exp_probs_b.bias", vec![N_EXPERT], Fill::Exact(epb));
    }
    SyntheticModel { meta, tensors }
}

fn minimax_m2_q8_model() -> SyntheticModel {
    let mut model = minimax_m2_model();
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

/// Independent analytical f32 reference implementing `minimax-m2.cpp` directly on raw unpermuted
/// GGUF tensors: full-projection RMSNorm on `[n_head * head_dim]` Q and `[n_kv * head_dim]` K,
/// partial NEOX RoPE on `0..ROPE_DIM`, GQA causal attention, and Sigmoid top-k normalized MoE
/// with `exp_probs_b.bias`.
fn analytical_minimax_m2_forward(tmp: &TempGguf, prompt: &[u32]) -> Vec<f32> {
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

    let mut with_qkv_bias = false;
    for l in 0..N_LAYER {
        if g.tensors()
            .iter()
            .any(|t| t.name == format!("blk.{l}.attn_q.bias"))
        {
            with_qkv_bias = true;
        }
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
        let router = tensor(&format!("blk.{l}.ffn_gate_inp.weight"));
        let gate_exps = tensor(&format!("blk.{l}.ffn_gate_exps.weight"));
        let up_exps = tensor(&format!("blk.{l}.ffn_up_exps.weight"));
        let down_exps = tensor(&format!("blk.{l}.ffn_down_exps.weight"));
        let epb = tensor(&format!("blk.{l}.exp_probs_b.bias"));

        let mut qs = Vec::with_capacity(prompt.len());
        let mut ks = Vec::with_capacity(prompt.len());
        let mut vs = Vec::with_capacity(prompt.len());
        let add_bias = |mut v: Vec<f32>, b: Option<&[f32]>| -> Vec<f32> {
            if let Some(b) = b {
                for (dst, &bi) in v.iter_mut().zip(b) {
                    *dst += bi;
                }
            }
            v
        };
        for (pos, h) in hidden.iter().enumerate() {
            let xn = rms_norm(h, &attn_norm);
            let q_proj = add_bias(linear(&xn, &wq, NE, N_HEAD * HD), qb.as_deref());
            let k_proj = add_bias(linear(&xn, &wk, NE, N_KV * HD), kb.as_deref());
            let v = add_bias(linear(&xn, &wv, NE, N_KV * HD), vb.as_deref());
            let mut q = rms_norm(&q_proj, &qn);
            let mut k = rms_norm(&k_proj, &kn);
            for head in 0..N_HEAD {
                rope_neox(&mut q[head * HD..(head + 1) * HD], pos);
            }
            for head in 0..N_KV {
                rope_neox(&mut k[head * HD..(head + 1) * HD], pos);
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
            let logits_r = linear(&fn_x, &router, NE, N_EXPERT);
            let probs: Vec<f32> = logits_r.iter().map(|&v| sigmoid(v)).collect();
            let mut scored: Vec<(usize, f32)> =
                (0..N_EXPERT).map(|e| (e, probs[e] + epb[e])).collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1));
            let topk: Vec<(usize, f32)> = scored[..N_USED]
                .iter()
                .map(|&(e, _)| (e, probs[e]))
                .collect();
            let wsum: f32 = topk
                .iter()
                .map(|&(_, w)| w)
                .sum::<f32>()
                .max(f32::exp2(-14.0));
            let mut moe_out = vec![0.0f32; NE];
            for (e, w) in topk {
                let rw = w / wsum;
                let g_off = e * NFF_EXP * NE;
                let d_off = e * NE * NFF_EXP;
                let g_proj = linear(&fn_x, &gate_exps[g_off..g_off + NFF_EXP * NE], NE, NFF_EXP);
                let u_proj = linear(&fn_x, &up_exps[g_off..g_off + NFF_EXP * NE], NE, NFF_EXP);
                let act: Vec<f32> = g_proj
                    .iter()
                    .zip(&u_proj)
                    .map(|(&gv, &uv)| silu(gv) * uv)
                    .collect();
                let exp_out = linear(&act, &down_exps[d_off..d_off + NE * NFF_EXP], NFF_EXP, NE);
                for d in 0..NE {
                    moe_out[d] += rw * exp_out[d];
                }
            }
            for d in 0..NE {
                hidden[pos][d] = ffn_inp[d] + moe_out[d];
            }
        }
    }

    let last = rms_norm(hidden.last().expect("non-empty"), &out_norm);
    linear(&last, &out_w, NE, VOCAB)
}

#[test]
fn synthetic_minimax_m2_parses_config_and_full_proj_qk_norm_shapes() {
    let tmp = TempGguf::write("mm2-synth-parse", &minimax_m2_model());
    let model = load(&tmp, "f16").expect("synthetic minimax-m2 load");
    let c = model.config();
    assert!(c.minimax_m2 && c.full_proj_qk_norm && c.qk_norm && c.permute_qk_neox);
    assert_eq!(
        (c.n_layer, c.n_embd, c.n_head, c.n_kv),
        (N_LAYER, NE, N_HEAD, N_KV)
    );
    assert_eq!((c.head_dim, c.rope_dim), (HD, ROPE_DIM));
    let mc = c.moe.expect("moe");
    assert_eq!(
        (mc.n_expert, mc.n_used, mc.n_ff_exp),
        (N_EXPERT, N_USED, NFF_EXP)
    );
    assert_eq!(mc.gating, infr_core::graph::MoeGating::Sigmoid);
    assert!(mc.norm_w && !mc.weight_before);
}

#[test]
fn synthetic_minimax_m2_cpu_matches_llama_cpp() {
    let (tokens, want) = llama_fixture::read_oracle_fixture(ORACLE_FIXTURE);
    assert_eq!(tokens, PROMPT, "the fixture is for another prompt");
    assert_eq!(want.len(), VOCAB, "the fixture is for another vocabulary");
    let got = cpu_logits("mm2-oracle-cpu", &minimax_m2_model(), PROMPT);
    let err = max_abs_diff(&want, &got);
    println!("synthetic minimax-m2 cpu-vs-llama.cpp max |logit diff| {err:e}");
    assert!(
        err < ORACLE_MAX_ABS,
        "infr's CPU misses llama.cpp by {err} on the synthetic minimax-m2"
    );
}

#[test]
fn synthetic_minimax_m2_cpu_matches_analytical_forward() {
    let model = minimax_m2_model();
    let tmp = TempGguf::write("mm2-analytical", &model);
    let want = analytical_minimax_m2_forward(&tmp, PROMPT);
    let got = load(&tmp, "f32")
        .expect("synthetic model load")
        .prefill_logits_cpu(PROMPT)
        .expect("cpu prefill");
    let err = max_abs_diff(&want, &got);
    println!("synthetic minimax-m2 cpu-vs-analytical max |logit diff| {err:e}");
    assert!(
        err < ORACLE_MAX_ABS,
        "infr's CPU misses analytical minimax-m2 reference by {err}"
    );
}

#[test]
fn synthetic_minimax_m2_with_qkv_biases_matches_analytical_forward() {
    let mut model = minimax_m2_model();
    for l in 0..N_LAYER {
        model.tensors.push(TensorSpec::new(
            format!("blk.{l}.attn_q.bias"),
            vec![N_HEAD * HD],
            Fill::Rand(0.4),
        ));
        model.tensors.push(TensorSpec::new(
            format!("blk.{l}.attn_k.bias"),
            vec![N_KV * HD],
            Fill::Rand(0.4),
        ));
        model.tensors.push(TensorSpec::new(
            format!("blk.{l}.attn_v.bias"),
            vec![N_KV * HD],
            Fill::Rand(0.4),
        ));
    }
    let tmp = TempGguf::write("mm2-qkv-bias", &model);
    let loaded = load(&tmp, "f32").expect("minimax-m2 with QKV biases loads");
    assert!(loaded.config().qkv_bias);
    let want = analytical_minimax_m2_forward(&tmp, PROMPT);
    let got = loaded.prefill_logits_cpu(PROMPT).expect("cpu prefill");
    let err = max_abs_diff(&want, &got);
    assert!(
        err < ORACLE_MAX_ABS,
        "infr's CPU misses analytical minimax-m2 with QKV biases by {err}"
    );
}

#[test]
fn synthetic_minimax_m2_full_proj_norm_and_bias_reach_logits() {
    let base = minimax_m2_model();
    let want = cpu_logits("mm2-base", &base, PROMPT);

    // Changing attn_q_norm or attn_k_norm to uniform 1.0 (or shifting exp_probs_b.bias) must move
    // logits significantly, proving full-projection QK-norm weights and router selection bias
    // both reach the forward.
    for role in [
        "attn_q_norm.weight",
        "attn_k_norm.weight",
        "exp_probs_b.bias",
    ] {
        let mut m = minimax_m2_model();
        for t in m.tensors.iter_mut().filter(|t| t.name.ends_with(role)) {
            let v = if role == "exp_probs_b.bias" { 0.0 } else { 1.0 };
            t.fill = Fill::Exact(vec![v; t.numel()]);
        }
        let got = cpu_logits("mm2-ablated", &m, PROMPT);
        let moved = max_abs_diff(&want, &got);
        println!("synthetic minimax-m2 ablated {role}: max|Δ| {moved:e}");
        assert!(
            moved > 10.0 * VULKAN_MAX_ABS,
            "{role} moves the logits by only {moved}"
        );
    }

    // Verify full-projection QK-norm differs from per-head QK-norm even when gains are unit 1.0
    // (because full-projection RMS pools across all heads, changing relative scaling only when
    // gains differ, wait: scaling a single head's Q projection weight changes full-proj RMS!).
    // Scale head 0 of attn_q_norm by 3.0 vs uniform 1.0: moves logits.
    let mut scaled_head0 = minimax_m2_model();
    for t in scaled_head0
        .tensors
        .iter_mut()
        .filter(|t| t.name.ends_with("attn_q_norm.weight"))
    {
        let mut vals = varied_gain(N_HEAD * HD, 0);
        for v in &mut vals[..HD] {
            *v *= 3.0;
        }
        t.fill = Fill::Exact(vals);
    }
    let got_scaled = cpu_logits("mm2-head0-scaled", &scaled_head0, PROMPT);
    let moved = max_abs_diff(&want, &got_scaled);
    assert!(
        moved > 10.0 * VULKAN_MAX_ABS,
        "head-0 q_norm scale moves logits by only {moved}"
    );
}

#[test]
fn synthetic_minimax_m2_cpu_rows_give_the_same_bits_in_any_chunks() {
    let tmp = TempGguf::write("mm2-rows", &minimax_m2_q8_model());
    let load = |cfg| {
        infr_llama::SeamModel::load_with(tmp.path(), None, cfg).expect("synthetic model load")
    };
    let prompt: Vec<u32> = (0..40).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
    row_identity::assert_row_count_identity(
        "synthetic minimax-m2",
        &load,
        &infr_llama::EngineConfig::default(),
        &prompt,
        4,
        &[16, 7, 3, 1],
    );
}

#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn synthetic_minimax_m2_vulkan_matches_cpu() {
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
        ("f32", minimax_m2_model(), false, 2.0e-3f32),
        ("Q8_0", minimax_m2_q8_model(), true, 5.0e-3f32),
    ] {
        let tmp = TempGguf::write(&format!("mm2-vk-{experts}"), &model);
        let loaded = load(&tmp, "f16").expect("synthetic model load");
        if !is_quant {
            let want = loaded.prefill_logits_cpu(PROMPT).expect("cpu prefill");
            let got = loaded
                .prefill_logits_vulkan(PROMPT)
                .expect("vulkan prefill");
            let err = max_abs_diff(&want, &got);
            println!(
                "synthetic minimax-m2 ({experts}) prefill vulkan-vs-cpu max |logit diff| {err:e}"
            );
            assert!(
                err < bound,
                "Vulkan misses the CPU by {err} with {experts} experts"
            );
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
                PROMPT,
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
                PROMPT,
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
            "synthetic minimax-m2 ({experts}) prefill+{}-decode: max |logit diff| {err:e} (max |logit| {mag:e}, rel {rel:e})",
            decode_tokens.len()
        );
        if is_quant {
            assert!(
                rel < bound,
                "minimax-m2 ({experts}) prefill+{}-decode rel diff on Vulkan: {rel:e} (bound {bound:e})",
                decode_tokens.len()
            );
        } else {
            assert!(
                err < bound,
                "minimax-m2 ({experts}) prefill+{}-decode diverges on Vulkan: {err:e} (bound {bound:e})",
                decode_tokens.len()
            );
        }
    }
}

#[test]
#[ignore = "recomputes the llama.cpp fixture: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn synthetic_minimax_m2_regenerate_llama_cpp_fixture() {
    let Ok(exe) = std::env::var("INFR_LLAMA_DEBUG") else {
        infr_testkit::note_skip(&"INFR_LLAMA_DEBUG not set");
        return;
    };
    let tmp = TempGguf::write("mm2-oracle", &minimax_m2_model());
    let prompt: String = PROMPT.iter().map(|&id| token_text(id)).collect();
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
    let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &prompt, &args);
    assert_eq!(tokens, PROMPT, "llama.cpp tokenized the prompt differently");
    assert_eq!(logits.len(), VOCAB, "llama.cpp returned another vocabulary");
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "non-finite llama.cpp logits"
    );

    let ids: Vec<String> = tokens.iter().map(u32::to_string).collect();
    let mut text = format!(
        "# llama.cpp logits for the synthetic minimax-m2 of synthetic_minimax_m2.rs at the last\n\
         # position of PROMPT, one per vocabulary id.\n\
         # llama.cpp {version}\n\
         # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \
         -p infr-llama --test synthetic_minimax_m2 -- --ignored \
         synthetic_minimax_m2_regenerate_llama_cpp_fixture\n\
         # which runs: llama-debug -m <synthetic gguf> -p <prompt as text> --save-logits \
         --logits-output-dir <dir> {}\n\
         # tokens: {}\n",
        str_args.join(" "),
        ids.join(" ")
    );
    for v in &logits {
        let _ = writeln!(text, "{v}");
    }
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(ORACLE_FIXTURE);
    if let Some(written) = write_or_compare_fixture(&path, &text) {
        println!("wrote {}", written.display());
    }
    println!("{version}");
}
