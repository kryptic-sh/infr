//! Synthetic-GGUF harness for `seed_oss`: dense GQA (`n_head * head_dim != n_embd`), NEOX RoPE
//! via load-time Q/K permutation, `attn_norm` pre-norm, residual, `post_attention_norm` RMSNorm
//! before a SiLU SwiGLU FFN, optional `output.weight` fallback to `token_embd.weight`, and
//! optional Q/K/V projection biases.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_seed_oss
//! cargo test -p infr-llama --test synthetic_seed_oss -- --include-ignored   # + Vulkan
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_seed_oss -- --ignored \
//!     synthetic_seed_oss_regenerate_llama_cpp_fixtures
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
const NE: usize = 32;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const HD: usize = 16; // N_HEAD * HD = 64 != NE, matching Seed-OSS-36B's wide Q/O projections
const NFF: usize = 64;
const VOCAB: usize = 64;
const ROPE_THETA: f32 = 1.0e6;
const RMS_EPS: f32 = 1.0e-6;

const SHORT_PROMPT: &[u32] = &[3];
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61];
const PROMPTS: [&[u32]; 2] = [SHORT_PROMPT, LONG_PROMPT];
const ORACLE_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_seed_oss_short_llama_cpp.txt",
    "tests/fixtures/synthetic_seed_oss_llama_cpp.txt",
];
const ORACLE_MAX_ABS: f32 = 1e-4;
const VULKAN_MAX_ABS: f32 = 2e-2;
const ORACLE_KV: &str = "f32";

/// Non-uniform positive norm gains so `post_attention_norm` weights materially shape logits.
fn varied_gain(n: usize, phase: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.6 + 0.25 * (((i * 7 + phase) % 11) as f32 - 5.0) / 5.0)
        .collect()
}

fn seed_oss_model() -> SyntheticModel {
    let k = |key: &str| format!("seed_oss.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("seed_oss".to_string()),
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
            "post_attention_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 3 + 1)),
        );
        t("ffn_gate.weight", vec![NE, NFF], Fill::Rand(0.3));
        t("ffn_up.weight", vec![NE, NFF], Fill::Rand(0.3));
        t("ffn_down.weight", vec![NFF, NE], Fill::Rand(0.2));
    }
    SyntheticModel { meta, tensors }
}

fn seed_oss_q8_model() -> SyntheticModel {
    let mut model = seed_oss_model();
    for t in &mut model.tensors {
        if t.name.starts_with("blk.")
            && (t.name.contains("attn_") || t.name.contains("ffn_"))
            && t.name.ends_with(".weight")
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

/// Independent analytical f32 reference implementing `seed-oss.cpp` directly on raw unpermuted
/// GGUF tensors: `attn_norm`, GQA with NEOX RoPE, residual add, `post_attention_norm` RMSNorm,
/// SiLU SwiGLU FFN, residual add, final `output_norm`, and `output.weight` (or `token_embd.weight`
/// when `output.weight` is absent).
fn analytical_seed_oss_forward(tmp: &TempGguf, prompt: &[u32]) -> Vec<f32> {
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
    let add_bias = |mut v: Vec<f32>, b: Option<&[f32]>| -> Vec<f32> {
        if let Some(b) = b {
            for (dst, &bi) in v.iter_mut().zip(b) {
                *dst += bi;
            }
        }
        v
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

    for l in 0..N_LAYER {
        let attn_norm = tensor(&format!("blk.{l}.attn_norm.weight"));
        let wq = tensor(&format!("blk.{l}.attn_q.weight"));
        let wk = tensor(&format!("blk.{l}.attn_k.weight"));
        let wv = tensor(&format!("blk.{l}.attn_v.weight"));
        let has_bias = has(&format!("blk.{l}.attn_q.bias"));
        let qb = has_bias.then(|| tensor(&format!("blk.{l}.attn_q.bias")));
        let kb = has_bias.then(|| tensor(&format!("blk.{l}.attn_k.bias")));
        let vb = has_bias.then(|| tensor(&format!("blk.{l}.attn_v.bias")));
        let wo = tensor(&format!("blk.{l}.attn_output.weight"));
        let post_attn_norm = tensor(&format!("blk.{l}.post_attention_norm.weight"));
        let wgate = tensor(&format!("blk.{l}.ffn_gate.weight"));
        let wup = tensor(&format!("blk.{l}.ffn_up.weight"));
        let wdown = tensor(&format!("blk.{l}.ffn_down.weight"));

        let mut qs = Vec::with_capacity(prompt.len());
        let mut ks = Vec::with_capacity(prompt.len());
        let mut vs = Vec::with_capacity(prompt.len());
        for (pos, h) in hidden.iter().enumerate() {
            let xn = rms_norm(h, &attn_norm);
            let mut q = add_bias(linear(&xn, &wq, NE, N_HEAD * HD), qb.as_deref());
            let mut k = add_bias(linear(&xn, &wk, NE, N_KV * HD), kb.as_deref());
            let v = add_bias(linear(&xn, &wv, NE, N_KV * HD), vb.as_deref());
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
            let fn_x = rms_norm(&ffn_inp, &post_attn_norm);
            let g_proj = linear(&fn_x, &wgate, NE, NFF);
            let u_proj = linear(&fn_x, &wup, NE, NFF);
            let act: Vec<f32> = g_proj
                .iter()
                .zip(&u_proj)
                .map(|(&gv, &uv)| silu(gv) * uv)
                .collect();
            let ffn_out = linear(&act, &wdown, NFF, NE);
            for d in 0..NE {
                hidden[pos][d] = ffn_inp[d] + ffn_out[d];
            }
        }
    }

    let last = rms_norm(hidden.last().expect("non-empty"), &out_norm);
    linear(&last, &out_w, NE, VOCAB)
}

#[test]
fn synthetic_seed_oss_parses_config_and_flags() {
    let tmp = TempGguf::write("seedoss-parse", &seed_oss_model());
    let model = load(&tmp, "f16").expect("synthetic seed_oss load");
    let c = model.config();
    assert!(c.seed_oss && c.permute_qk_neox && !c.qk_norm && !c.sandwich_norm);
    assert_eq!((c.n_layer, c.n_embd, c.n_ff), (N_LAYER, NE, NFF));
    assert_eq!((c.n_head, c.n_kv, c.head_dim, c.rope_dim), (4, 2, HD, HD));
    assert!(c.moe.is_none());
}

#[test]
fn synthetic_seed_oss_cpu_matches_llama_cpp() {
    let model = seed_oss_model();
    for (prompt, fixture) in PROMPTS.into_iter().zip(ORACLE_FIXTURES) {
        let (tokens, want) = llama_fixture::read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "{fixture} is for another prompt");
        assert_eq!(want.len(), VOCAB, "{fixture} is for another vocabulary");
        let got = cpu_logits("seedoss-oracle-cpu", &model, prompt);
        let err = max_abs_diff(&want, &got);
        println!(
            "synthetic seed_oss at {} tokens, cpu-vs-llama.cpp max |logit diff| {err:e}",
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
fn synthetic_seed_oss_tied_and_untied_output_weights_match_analytical_forward() {
    let untied = seed_oss_model();
    let untied_tmp = TempGguf::write("seedoss-untied", &untied);
    let untied_want = analytical_seed_oss_forward(&untied_tmp, LONG_PROMPT);
    let untied_got = load(&untied_tmp, ORACLE_KV)
        .expect("untied seed_oss load")
        .prefill_logits_cpu(LONG_PROMPT)
        .expect("untied cpu prefill");
    let untied_err = max_abs_diff(&untied_want, &untied_got);
    assert!(
        untied_err < ORACLE_MAX_ABS,
        "untied seed_oss CPU misses analytical reference by {untied_err}"
    );

    let mut tied = seed_oss_model();
    tied.tensors.retain(|t| t.name != "output.weight");
    let tied_tmp = TempGguf::write("seedoss-tied", &tied);
    let tied_want = analytical_seed_oss_forward(&tied_tmp, LONG_PROMPT);
    let tied_got = load(&tied_tmp, ORACLE_KV)
        .expect("tied seed_oss load")
        .prefill_logits_cpu(LONG_PROMPT)
        .expect("tied cpu prefill");
    let tied_err = max_abs_diff(&tied_want, &tied_got);
    assert!(
        tied_err < ORACLE_MAX_ABS,
        "tied seed_oss CPU misses analytical reference by {tied_err}"
    );
    assert!(
        max_abs_diff(&untied_got, &tied_got) > 0.5,
        "dropping output.weight did not switch to token_embd.weight"
    );

    // Optional Q/K/V biases are also loaded and added when present on every layer.
    let mut biased = seed_oss_model();
    for l in 0..N_LAYER {
        biased.tensors.push(TensorSpec::new(
            format!("blk.{l}.attn_q.bias"),
            vec![N_HEAD * HD],
            Fill::Rand(0.35),
        ));
        biased.tensors.push(TensorSpec::new(
            format!("blk.{l}.attn_k.bias"),
            vec![N_KV * HD],
            Fill::Rand(0.35),
        ));
        biased.tensors.push(TensorSpec::new(
            format!("blk.{l}.attn_v.bias"),
            vec![N_KV * HD],
            Fill::Rand(0.35),
        ));
    }
    let biased_tmp = TempGguf::write("seedoss-qkv-bias", &biased);
    let biased_loaded = load(&biased_tmp, ORACLE_KV).expect("biased seed_oss load");
    assert!(biased_loaded.config().qkv_bias);
    let biased_want = analytical_seed_oss_forward(&biased_tmp, LONG_PROMPT);
    let biased_got = biased_loaded
        .prefill_logits_cpu(LONG_PROMPT)
        .expect("biased cpu prefill");
    let biased_err = max_abs_diff(&biased_want, &biased_got);
    assert!(
        biased_err < ORACLE_MAX_ABS,
        "biased seed_oss CPU misses analytical reference by {biased_err}"
    );
}

#[test]
fn synthetic_seed_oss_post_attention_norm_change_moves_logits() {
    let base = seed_oss_model();
    let want = cpu_logits("seedoss-base", &base, LONG_PROMPT);

    let mut planted = seed_oss_model();
    for t in planted
        .tensors
        .iter_mut()
        .filter(|t| t.name.ends_with("post_attention_norm.weight"))
    {
        t.fill = Fill::Exact(vec![1.0; t.numel()]);
    }
    let got = cpu_logits("seedoss-planted-post-attn-norm", &planted, LONG_PROMPT);
    let moved = max_abs_diff(&want, &got);
    println!("synthetic seed_oss planted post_attention_norm: max|Δ| {moved:e}");
    assert!(
        moved > 10.0 * VULKAN_MAX_ABS,
        "post_attention_norm.weight moves the logits by only {moved}"
    );
}

#[test]
fn synthetic_seed_oss_cpu_rows_give_the_same_bits_in_any_chunks() {
    let tmp = TempGguf::write("seedoss-rows", &seed_oss_q8_model());
    let load = |cfg| {
        infr_llama::SeamModel::load_with(tmp.path(), None, cfg).expect("synthetic model load")
    };
    let prompt: Vec<u32> = (0..16).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
    row_identity::assert_row_count_identity(
        "synthetic seed_oss",
        &load,
        &infr_llama::EngineConfig::default(),
        &prompt,
        4,
        &[5, 3, 2, 1],
    );
}

#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn synthetic_seed_oss_vulkan_matches_cpu() {
    let Some(_) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let prof_ops =
        infr_testkit::switch("INFR_PROF_OPS", std::env::var_os("INFR_PROF_OPS")) == Some(true);
    if prof_ops {
        infr_prof_rt::arm_device_report();
    }
    let decode_tokens: [u32; 4] = [9, 17, 25, 33];
    for (label, model, is_quant, bound) in [
        ("f32", seed_oss_model(), false, 2.0e-3f32),
        ("Q8_0", seed_oss_q8_model(), true, 5.0e-3f32),
    ] {
        let tmp = TempGguf::write(&format!("seedoss-vk-{label}"), &model);
        let loaded = load(&tmp, "f16").expect("synthetic model load");
        if !is_quant {
            for prompt in PROMPTS {
                let want = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
                let got = loaded
                    .prefill_logits_vulkan(prompt)
                    .expect("vulkan prefill");
                let err = max_abs_diff(&want, &got);
                println!(
                    "synthetic seed_oss ({label}, {} tok) prefill vulkan-vs-cpu max |logit diff| {err:e}",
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
            "synthetic seed_oss ({label}) prefill+{}-decode: max |logit diff| {err:e} (max |logit| {mag:e}, rel {rel:e})",
            decode_tokens.len()
        );
        if is_quant {
            // Production CPU and Vulkan both quantize activations to int8 (`Q8_1`) on Q8_0 weights,
            // which amplifies 32-wide synthetic block rounding; check Vulkan with int8 activations
            // disabled against CpuReference within `bound`.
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
                    },
                    LONG_PROMPT,
                    decode_tokens.len(),
                    infr_llama::seam::PrefillHead::All,
                    None,
                    |step, _| decode_tokens[step],
                )
                .expect("vulkan f32-act forced_logits");
            let f32_err = max_abs_diff(&cpu_ref.logits, &vk_f32_act.logits);
            let f32_rel = f32_err / mag;
            println!(
                "synthetic seed_oss ({label}, f32-act) prefill+{}-decode: max |logit diff| {f32_err:e} (rel {f32_rel:e}, cpu-vs-ref {cpu_vs_ref:e})",
                decode_tokens.len()
            );
            assert!(
                f32_rel < bound,
                "seed_oss ({label}, f32-act) rel diff on Vulkan: {f32_rel:e} (bound {bound:e})"
            );
        } else {
            assert!(
                err < bound,
                "seed_oss ({label}) prefill+{}-decode diverges on Vulkan: {err:e} (bound {bound:e})",
                decode_tokens.len()
            );
        }
    }
}

#[test]
#[ignore = "recomputes the llama.cpp fixtures: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn synthetic_seed_oss_regenerate_llama_cpp_fixtures() {
    let Ok(exe) = std::env::var("INFR_LLAMA_DEBUG") else {
        infr_testkit::note_skip(&"INFR_LLAMA_DEBUG not set");
        return;
    };
    let model = seed_oss_model();
    let tmp = TempGguf::write("seedoss-oracle-regen", &model);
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
        let ours = cpu_logits("seedoss-regen-cpu", &model, prompt);
        let mut out = format!(
            "# llama.cpp logits for the synthetic seed_oss of synthetic_seed_oss.rs at the last\n\
             # position of its prompt, one per vocabulary id.\n\
             # llama.cpp {version}, on the CPU (`--device none`).\n\
             # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
             #   -p infr-llama --test synthetic_seed_oss -- --ignored \\\n\
             #   synthetic_seed_oss_regenerate_llama_cpp_fixtures\n\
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
