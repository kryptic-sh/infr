//! Synthetic-GGUF parity and feature-ablation harness for `kimi-linear` (`Kimi-Linear-48B-A3B`):
//! Kimi Delta Attention (KDA) recurrent layers with per-key-dim decay (`ssm_f_a`/`ssm_f_b`,
//! `ssm_a`, `ssm_dt.bias`), mixing `ssm_beta`, sigmoid-gated output (`ssm_g_a`/`ssm_g_b` +
//! `ssm_norm`), and separate Q/K/V causal conv1d interleaved with unroped absorbed MLA attention
//! layers, leading dense SiLU FFN, and routed MoE + ungated shared expert (`ffn_*_shexp`).
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_kimi_linear --locked
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_kimi_linear -- --ignored \
//!     synthetic_kimi_linear_regenerate_llama_cpp_fixtures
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

const ARCH: &str = "kimi-linear";
const N_LAYER: usize = 4;
const N_DENSE_LEAD: usize = 1;
const NE: usize = 64;
const VOCAB: usize = 64;
const N_HEAD: usize = 4;
const N_FF: usize = 96;

// Layer layout: 0 = KDA + dense, 1 = KDA + MoE, 2 = MLA + MoE, 3 = KDA + MoE.
const KDA_LAYERS: [bool; N_LAYER] = [true, true, false, true];
const KDA_HEAD_DIM: usize = 16;
const D_INNER: usize = N_HEAD * KDA_HEAD_DIM;
const D_CONV: usize = 4;

const KV_LORA_RANK: usize = 16;
const QK_NOPE_DIM: usize = 12;
const QK_ROPE_DIM: usize = 8;
const KEY_LENGTH_MLA: usize = QK_NOPE_DIM + QK_ROPE_DIM;
const VALUE_LENGTH_MLA: usize = 14;

const N_EXPERT: usize = 6;
const N_USED: usize = 2;
const N_FF_EXP: usize = 32;
const N_SHARED: usize = 1;
const EXPERT_WEIGHTS_SCALE: f32 = 1.5;
const RMS_EPS: f32 = 1.0e-6;

const SHORT_PROMPT: &[u32] = &[3];
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61];
const PROMPTS: [&[u32]; 2] = [SHORT_PROMPT, LONG_PROMPT];
const ORACLE_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_kimi_linear_short_llama_cpp.txt",
    "tests/fixtures/synthetic_kimi_linear_llama_cpp.txt",
];
const ORACLE_MAX_ABS: f32 = 1.0e-4;
const ORACLE_KV: &str = "f32";

fn mk(k: &str) -> String {
    format!("{ARCH}.{k}")
}

fn varied_gain(n: usize, phase: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.65 + 0.25 * (((i * 7 + phase) % 11) as f32 - 5.0) / 5.0)
        .collect()
}

fn kimi_linear_model(fused_qkv: bool, expert_dtype: DType) -> SyntheticModel {
    kimi_linear_model_with_kda(KDA_HEAD_DIM, fused_qkv, expert_dtype)
}

fn kimi_linear_model_with_kda(
    kda_head_dim: usize,
    fused_qkv: bool,
    expert_dtype: DType,
) -> SyntheticModel {
    let d_inner = N_HEAD * kda_head_dim;
    let fill_exps = || {
        if expert_dtype == DType::F32 {
            Fill::Rand(0.25)
        } else {
            Fill::Quant(expert_dtype)
        }
    };
    let head_count_kv: Vec<u32> = KDA_LAYERS
        .iter()
        .map(|&is_kda| if is_kda { 0 } else { 1 })
        .collect();

    let meta = vec![
        ("general.architecture".into(), Meta::Str(ARCH.into())),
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
        (mk("kda.head_dim"), Meta::U32(kda_head_dim as u32)),
        (mk("expert_count"), Meta::U32(N_EXPERT as u32)),
        (mk("expert_used_count"), Meta::U32(N_USED as u32)),
        (
            mk("expert_feed_forward_length"),
            Meta::U32Arr(vec![N_FF_EXP as u32; N_LAYER]),
        ),
        (mk("expert_shared_count"), Meta::U32(N_SHARED as u32)),
        (mk("expert_weights_scale"), Meta::F32(EXPERT_WEIGHTS_SCALE)),
        (mk("expert_gating_func"), Meta::U32(2)),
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

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.45)),
        TensorSpec::new(
            "output_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, 17)),
        ),
        TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.35)),
    ];

    for (l, &is_kda) in KDA_LAYERS.iter().enumerate() {
        let p = |n: &str| format!("blk.{l}.{n}");
        tensors.push(TensorSpec::new(
            p("attn_norm.weight"),
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 3 + 1)),
        ));

        if is_kda {
            if fused_qkv {
                tensors.push(TensorSpec::new(
                    p("attn_qkv.weight"),
                    vec![NE, 3 * d_inner],
                    Fill::Rand(0.25),
                ));
            } else {
                for name in ["attn_q.weight", "attn_k.weight", "attn_v.weight"] {
                    tensors.push(TensorSpec::new(
                        p(name),
                        vec![NE, d_inner],
                        Fill::Rand(0.25),
                    ));
                }
            }
            let decays: Vec<f32> = (0..N_HEAD).map(|h| -0.5 - 0.15 * (h as f32)).collect();
            for (name, shape, fill) in [
                (
                    "ssm_conv1d_q.weight",
                    vec![D_CONV, 1, d_inner, 1],
                    Fill::Rand(0.2),
                ),
                (
                    "ssm_conv1d_k.weight",
                    vec![D_CONV, 1, d_inner, 1],
                    Fill::Rand(0.2),
                ),
                (
                    "ssm_conv1d_v.weight",
                    vec![D_CONV, 1, d_inner, 1],
                    Fill::Rand(0.2),
                ),
                ("ssm_f_a.weight", vec![NE, kda_head_dim], Fill::Rand(0.25)),
                (
                    "ssm_f_b.weight",
                    vec![kda_head_dim, d_inner],
                    Fill::Rand(0.25),
                ),
                ("ssm_beta.weight", vec![NE, N_HEAD], Fill::Rand(0.25)),
                ("ssm_a", vec![1, N_HEAD, 1, 1], Fill::Exact(decays)),
                ("ssm_dt.bias", vec![d_inner], Fill::Rand(0.2)),
                ("ssm_g_a.weight", vec![NE, kda_head_dim], Fill::Rand(0.3)),
                (
                    "ssm_g_b.weight",
                    vec![kda_head_dim, d_inner],
                    Fill::Rand(0.3),
                ),
                (
                    "ssm_norm.weight",
                    vec![kda_head_dim],
                    Fill::Exact(varied_gain(kda_head_dim, l * 3 + 2)),
                ),
                ("attn_output.weight", vec![d_inner, NE], Fill::Rand(0.25)),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, fill));
            }
        } else {
            for (name, shape, fill) in [
                (
                    "attn_q.weight",
                    vec![NE, N_HEAD * KEY_LENGTH_MLA],
                    Fill::Rand(0.3),
                ),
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
                    "ffn_gate_exps.weight",
                    vec![NE, N_FF_EXP, N_EXPERT],
                    fill_exps(),
                ),
                (
                    "ffn_up_exps.weight",
                    vec![NE, N_FF_EXP, N_EXPERT],
                    fill_exps(),
                ),
                (
                    "ffn_down_exps.weight",
                    vec![N_FF_EXP, NE, N_EXPERT],
                    fill_exps(),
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
                (
                    "exp_probs_b.bias",
                    vec![N_EXPERT],
                    Fill::Exact((0..N_EXPERT).map(|i| ((i as f32) - 2.5) * 0.08).collect()),
                ),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, fill));
            }
        }
    }

    SyntheticModel { meta, tensors }
}

fn fuse_kda_qkv(src: &SyntheticModel) -> SyntheticModel {
    let tmp = TempGguf::write("kimi-split-src", src);
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open split kimi-linear gguf");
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
        .expect("synthetic kimi-linear load")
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
fn synthetic_kimi_linear_cpu_matches_llama_cpp_across_prompt_lengths() {
    let model = kimi_linear_model(false, DType::F32);
    let tmp = TempGguf::write("kimi-oracle", &model);
    let loaded = load(&tmp, ORACLE_KV).expect("synthetic kimi-linear load");
    for (prompt, fixture) in PROMPTS.into_iter().zip(ORACLE_FIXTURES) {
        let (tokens, want) = llama_fixture::read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "fixture prompt mismatch for {fixture}");
        assert_eq!(want.len(), VOCAB, "fixture vocab mismatch for {fixture}");
        let got = loaded.prefill_logits_cpu(&tokens).expect("cpu prefill");
        let err = max_abs_diff(&want, &got);
        println!(
            "synthetic kimi-linear len={} cpu-vs-llama.cpp max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "infr CPU misses llama.cpp by {err} at len={}",
            prompt.len()
        );
    }
}

#[test]
fn synthetic_kimi_linear_fused_attn_qkv_matches_split_projections() {
    let split = kimi_linear_model(false, DType::F32);
    let fused = fuse_kda_qkv(&split);
    let want = cpu_logits("kimi-split", &split, LONG_PROMPT);
    let got = cpu_logits("kimi-fused", &fused, LONG_PROMPT);
    let err = max_abs_diff(&want, &got);
    println!("synthetic kimi-linear fused attn_qkv vs split max |diff| {err:e}");
    assert!(
        err < 1.0e-5,
        "fused attn_qkv diverges from split attn_q/k/v by {err}"
    );
}

#[test]
fn synthetic_kimi_linear_planted_ablations_move_logits() {
    let base_model = kimi_linear_model(false, DType::F32);
    let base = cpu_logits("kimi-planted-base", &base_model, LONG_PROMPT);

    for (label, name) in [
        ("kda_decay_f_a", "blk.0.ssm_f_a.weight"),
        ("kda_decay_ssm_a", "blk.0.ssm_a"),
        ("kda_gate_g_a", "blk.0.ssm_g_a.weight"),
        ("kda_out", "blk.0.attn_output.weight"),
        ("mla_k_b", "blk.2.attn_k_b.weight"),
        ("mla_v_b", "blk.2.attn_v_b.weight"),
        ("shexp_down", "blk.1.ffn_down_shexp.weight"),
        ("moe_bias", "blk.1.exp_probs_b.bias"),
    ] {
        let mut altered = kimi_linear_model(false, DType::F32);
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
        let got = cpu_logits("kimi-planted", &altered, LONG_PROMPT);
        let moved = max_abs_diff(&base, &got);
        println!("synthetic kimi-linear planted {label}: max |Δ| {moved:e}");
        assert!(
            moved > 1.0e-2,
            "planted change to {label} moved logits by only {moved}"
        );
    }
}

#[test]
fn synthetic_kimi_linear_cpu_rows_give_the_same_bits_in_any_chunks() {
    let model = kimi_linear_model(false, DType::Q8_0);
    let tmp = TempGguf::write("kimi-rows", &model);
    let load_fn = |cfg| {
        infr_llama::SeamModel::load_with(tmp.path(), None, cfg).expect("synthetic kimi-linear load")
    };
    let prompt: Vec<u32> = (0..16).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
    row_identity::assert_row_count_identity(
        "synthetic kimi-linear",
        &load_fn,
        &kv_config(ORACLE_KV),
        &prompt,
        4,
        &[7, 3, 2, 1],
    );
}

#[test]
fn synthetic_kimi_linear_refuses_metal_and_ep_backends() {
    let model = kimi_linear_model(false, DType::F32);
    let tmp = TempGguf::write("kimi-refusals", &model);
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
        .expect_err("Metal must refuse kimi-linear")
        .to_string();
    assert!(
        metal_err.contains("not yet implemented")
            || metal_err.contains("the Metal backend is not available in this build"),
        "{metal_err}"
    );
    #[cfg(vulkan_backend)]
    {
        let ep_err = seam
            .generate_ep_ids(&[0], SHORT_PROMPT, 1, |_| {})
            .expect_err("EP must refuse kimi-linear")
            .to_string();
        assert!(
            ep_err.contains("kimi-linear") && ep_err.contains("not yet implemented"),
            "{ep_err}"
        );
    }
}

#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn synthetic_kimi_linear_vulkan_matches_cpu() {
    let Some(_) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let prof_ops = infr_testkit::env_config().prof.ops;
    if prof_ops {
        infr_prof_rt::arm_device_report();
    }
    let decode_tokens: [u32; 4] = [9, 17, 25, 33];
    // Exercise both kd=128 (kda_seq + kda_decode fast tiers) and oracle kd=16 (kda_chunked + kda).
    for (tag, model, bound, is_quant) in [
        (
            "kimi-kd128-f32-vk",
            kimi_linear_model_with_kda(128, false, DType::F32),
            2.0e-3f32,
            false,
        ),
        (
            "kimi-kd128-fused-q8-vk",
            kimi_linear_model_with_kda(128, true, DType::Q8_0),
            5.0e-3f32,
            true,
        ),
        (
            "kimi-kd16-f32-vk",
            kimi_linear_model(false, DType::F32),
            2.0e-3f32,
            false,
        ),
    ] {
        let tmp = TempGguf::write(tag, &model);
        let loaded = load(&tmp, "f16").expect("kimi-linear Vulkan load");
        if !is_quant {
            for prompt in PROMPTS {
                let want = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
                let got = loaded
                    .prefill_logits_vulkan(prompt)
                    .expect("vulkan prefill");
                let err = max_abs_diff(&want, &got);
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
fn synthetic_kimi_linear_regenerate_llama_cpp_fixtures() {
    let Ok(exe) = std::env::var("INFR_LLAMA_DEBUG") else {
        infr_testkit::note_skip(&"INFR_LLAMA_DEBUG not set");
        return;
    };
    let model = kimi_linear_model(false, DType::F32);
    let tmp = TempGguf::write("kimi-oracle-regen", &model);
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
        let ours = cpu_logits("kimi-regen-cpu", &model, prompt);
        let mut out = format!(
            "# llama.cpp logits for the synthetic kimi-linear of synthetic_kimi_linear.rs at the\n\
             # last position of its prompt, one per vocabulary id.\n\
             # llama.cpp {version}, on the CPU (`--device none`).\n\
             # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
             #   -p infr-llama --test synthetic_kimi_linear -- --ignored \\\n\
             #   synthetic_kimi_linear_regenerate_llama_cpp_fixtures\n\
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
