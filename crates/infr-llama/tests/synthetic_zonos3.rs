//! Synthetic-GGUF CPU/Vulkan parity, tensor-shape validation, and Metal/EP refusal tests for
//! `zonos3`: hybrid gated-DeltaNet + NORM-RoPE GQA attention (`attn_q_norm`, `attn_gate`),
//! cross-layer residual attention (`attn_res_*`), leading dense SiLU blocks + LatentMoE with
//! `SoftmaxWeight` gating, and weight-tied `token_embd.weight` output head.

#[path = "support/llama_fixture.rs"]
mod llama_fixture;
#[path = "support/row_identity.rs"]
mod row_identity;

use infr_core::WeightSource;
use infr_core::tensor::DType;
use infr_llama::seam::refuse_unimplemented_arch_on;
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
use infr_testkit::llama_cpp::llama_debug_logits;
use llama_fixture::{max_abs_diff, token_text};
use std::ffi::OsStr;
use std::path::PathBuf;
use std::sync::Arc;

const N_LAYER: usize = 4;
const N_DENSE_LEAD: usize = 1;
const NE: usize = 64;
const VOCAB: usize = 64;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const HD: usize = 16;
const N_FF: usize = 96;

const D_CONV: usize = 4;
const SSM_D_STATE: usize = 16;
const SSM_DT_RANK: usize = 4;
const SSM_N_GROUP: usize = 4;
const SSM_D_INNER: usize = SSM_DT_RANK * SSM_D_STATE;

const N_EXPERT: usize = 6;
const N_USED: usize = 2;
const N_FF_EXP: usize = 32;
const MOE_LATENT_SIZE: usize = 32;

const RMS_EPS: f32 = 1.0e-6;
const ROPE_DIM: usize = HD;

const SHORT_PROMPT: &[u32] = &[3];
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61];
const ORACLE_MAX_ABS: f32 = 2.0e-4;

fn find_llama_debug() -> Option<PathBuf> {
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let p = dir.join("llama-debug");
            if p.is_file() {
                return Some(p);
            }
        }
    }
    for candidate in ["/usr/sbin/llama-debug", "/usr/bin/llama-debug"] {
        let p = PathBuf::from(candidate);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn varied_gain(n: usize, phase: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.65 + 0.25 * (((i * 7 + phase) % 11) as f32 - 5.0) / 5.0)
        .collect()
}

fn zonos3_model(
    is_recr: &[bool],
    explicit_recr: bool,
    fused_attn_qkv: bool,
    expert_dtype: DType,
) -> SyntheticModel {
    assert_eq!(is_recr.len(), N_LAYER);
    let mk = |k: &str| format!("zonos3.{k}");
    let fill_exps = || {
        if expert_dtype == DType::F32 {
            Fill::Rand(0.25)
        } else {
            Fill::Quant(expert_dtype)
        }
    };

    let mut meta = vec![
        ("general.architecture".into(), Meta::Str("zonos3".into())),
        (mk("block_count"), Meta::U32(N_LAYER as u32)),
        (mk("context_length"), Meta::U32(256)),
        (mk("embedding_length"), Meta::U32(NE as u32)),
        (mk("feed_forward_length"), Meta::U32(N_FF as u32)),
        (
            mk("leading_dense_block_count"),
            Meta::U32(N_DENSE_LEAD as u32),
        ),
        (mk("attention.head_count"), Meta::U32(N_HEAD as u32)),
        (mk("attention.head_count_kv"), Meta::U32(N_KV as u32)),
        (mk("attention.key_length"), Meta::U32(HD as u32)),
        (mk("attention.value_length"), Meta::U32(HD as u32)),
        (mk("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        (mk("rope.dimension_count"), Meta::U32(ROPE_DIM as u32)),
        (mk("rope.freq_base"), Meta::F32(10_000.0)),
        (mk("ssm.conv_kernel"), Meta::U32(D_CONV as u32)),
        (mk("ssm.state_size"), Meta::U32(SSM_D_STATE as u32)),
        (mk("ssm.group_count"), Meta::U32(SSM_N_GROUP as u32)),
        (mk("ssm.time_step_rank"), Meta::U32(SSM_DT_RANK as u32)),
        (mk("ssm.inner_size"), Meta::U32(SSM_D_INNER as u32)),
        (mk("expert_count"), Meta::U32(N_EXPERT as u32)),
        (mk("expert_used_count"), Meta::U32(N_USED as u32)),
        (mk("expert_feed_forward_length"), Meta::U32(N_FF_EXP as u32)),
        (mk("moe_latent_size"), Meta::U32(MOE_LATENT_SIZE as u32)),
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
        (
            "tokenizer.ggml.eos_token_id".into(),
            Meta::U32(VOCAB as u32),
        ),
        ("tokenizer.ggml.add_bos_token".into(), Meta::Bool(false)),
    ];
    if explicit_recr {
        meta.push((
            mk("attention.recurrent_layers"),
            Meta::U32Arr(is_recr.iter().map(|&b| u32::from(b)).collect()),
        ));
    } else {
        meta.push((mk("full_attention_interval"), Meta::U32(2)));
    }

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.45)),
        TensorSpec::new(
            "output_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, 17)),
        ),
        TensorSpec::new(
            "output_res_score.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, 29)),
        ),
    ];

    for (l, &recr) in is_recr.iter().enumerate() {
        let p = |n: &str| format!("blk.{l}.{n}");
        tensors.push(TensorSpec::new(
            p("attn_norm.weight"),
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 3 + 1)),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_norm.weight"),
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 5 + 2)),
        ));
        tensors.push(TensorSpec::new(
            p("attn_res_score.weight"),
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 7 + 2)),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_res_score.weight"),
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 7 + 5)),
        ));

        if recr {
            let qk_dim = SSM_N_GROUP * SSM_D_STATE;
            let qkv_dim = 2 * qk_dim + SSM_D_INNER;
            let decays: Vec<f32> = (0..SSM_DT_RANK).map(|h| -0.5 - 0.15 * (h as f32)).collect();
            for (name, shape, fill) in [
                ("attn_qkv.weight", vec![NE, qkv_dim], Fill::Rand(0.25)),
                ("attn_gate.weight", vec![NE, SSM_D_INNER], Fill::Rand(0.25)),
                ("ssm_conv1d.weight", vec![D_CONV, qkv_dim], Fill::Rand(0.2)),
                ("ssm_dt.bias", vec![SSM_DT_RANK], Fill::Rand(0.2)),
                ("ssm_a", vec![SSM_DT_RANK], Fill::Exact(decays)),
                ("ssm_alpha.weight", vec![NE, SSM_DT_RANK], Fill::Rand(0.25)),
                ("ssm_beta.weight", vec![NE, SSM_DT_RANK], Fill::Rand(0.25)),
                (
                    "ssm_norm.weight",
                    vec![SSM_D_STATE],
                    Fill::Exact(varied_gain(SSM_D_STATE, l * 3 + 2)),
                ),
                ("ssm_out.weight", vec![SSM_D_INNER, NE], Fill::Rand(0.25)),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, fill));
            }
        } else {
            let q_dim = N_HEAD * HD;
            let kv_dim = N_KV * HD;
            if fused_attn_qkv {
                tensors.push(TensorSpec::new(
                    p("attn_qkv.weight"),
                    vec![NE, q_dim + 2 * kv_dim],
                    Fill::Rand(0.28),
                ));
            } else {
                tensors.push(TensorSpec::new(
                    p("attn_q.weight"),
                    vec![NE, q_dim],
                    Fill::Rand(0.28),
                ));
                tensors.push(TensorSpec::new(
                    p("attn_k.weight"),
                    vec![NE, kv_dim],
                    Fill::Rand(0.28),
                ));
                tensors.push(TensorSpec::new(
                    p("attn_v.weight"),
                    vec![NE, kv_dim],
                    Fill::Rand(0.28),
                ));
            }
            tensors.push(TensorSpec::new(
                p("attn_output.weight"),
                vec![q_dim, NE],
                Fill::Rand(0.25),
            ));
            tensors.push(TensorSpec::new(
                p("attn_q_norm.weight"),
                vec![HD, N_HEAD],
                Fill::Exact(varied_gain(HD * N_HEAD, l * 5 + 3)),
            ));
            tensors.push(TensorSpec::new(
                p("attn_gate.weight"),
                vec![NE, N_HEAD],
                Fill::Rand(0.3),
            ));
        }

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
                    "exp_probs_b.bias",
                    vec![N_EXPERT],
                    Fill::Exact((0..N_EXPERT).map(|i| ((i as f32) - 2.5) * 0.08).collect()),
                ),
                (
                    "ffn_latent_down.weight",
                    vec![NE, MOE_LATENT_SIZE],
                    Fill::Rand(0.25),
                ),
                (
                    "ffn_latent_up.weight",
                    vec![MOE_LATENT_SIZE, NE],
                    Fill::Rand(0.25),
                ),
                (
                    "ffn_gate_exps.weight",
                    vec![MOE_LATENT_SIZE, N_FF_EXP, N_EXPERT],
                    fill_exps(),
                ),
                (
                    "ffn_up_exps.weight",
                    vec![MOE_LATENT_SIZE, N_FF_EXP, N_EXPERT],
                    fill_exps(),
                ),
                (
                    "ffn_down_exps.weight",
                    vec![N_FF_EXP, MOE_LATENT_SIZE, N_EXPERT],
                    fill_exps(),
                ),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, fill));
            }
        }
    }

    SyntheticModel { meta, tensors }
}

fn kv_config_with(dt: DType) -> infr_llama::EngineConfig {
    let mut cfg = infr_testkit::env_device_config();
    cfg.kv.type_k = Some(dt);
    cfg.kv.type_k_specified = true;
    cfg.kv.type_v = Some(dt);
    cfg.kv.type_v_specified = true;
    cfg
}

fn kv_config() -> infr_llama::EngineConfig {
    kv_config_with(DType::F32)
}

fn load_with_kv(tmp: &TempGguf, dt: DType) -> anyhow::Result<infr_llama::SeamModel> {
    infr_llama::SeamModel::load_with(tmp.path(), None, Arc::new(kv_config_with(dt)))
}

fn load_cpu(tmp: &TempGguf) -> anyhow::Result<infr_llama::SeamModel> {
    load_with_kv(tmp, DType::F32)
}

fn cpu_logits(tag: &str, model: &SyntheticModel, prompt: &[u32]) -> Vec<f32> {
    let tmp = TempGguf::write(tag, model);
    load_cpu(&tmp)
        .expect("synthetic zonos3 load")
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
fn synthetic_zonos3_cpu_logits_match_llama_debug() {
    let Some(exe) = find_llama_debug() else {
        infr_testkit::note_skip(&"zonos3: llama-debug binary not found");
        return;
    };
    let interval_model = zonos3_model(&[true, false, true, false], false, false, DType::F32);
    let custom_recr_model = zonos3_model(&[false, true, true, false], true, true, DType::F32);
    let extra: [&OsStr; 8] = [
        "--cache-type-k".as_ref(),
        "f32".as_ref(),
        "--cache-type-v".as_ref(),
        "f32".as_ref(),
        "--flash-attn".as_ref(),
        "off".as_ref(),
        "--device".as_ref(),
        "none".as_ref(),
    ];

    for (tag, model, prompt) in [
        ("zonos3-interval-short", &interval_model, SHORT_PROMPT),
        ("zonos3-interval-long", &interval_model, LONG_PROMPT),
        (
            "zonos3-explicit-fused-long",
            &custom_recr_model,
            LONG_PROMPT,
        ),
    ] {
        let tmp = TempGguf::write(tag, model);
        let loaded = load_cpu(&tmp).expect("synthetic zonos3 load");
        let p_str: String = prompt.iter().map(|&id| token_text(id)).collect();
        let (ref_tokens, want) = llama_debug_logits(
            exe.to_str().expect("UTF-8 path"),
            tmp.path(),
            &p_str,
            &extra,
        );
        assert_eq!(ref_tokens, prompt, "{tag}: llama.cpp tokenized differently");
        assert_eq!(want.len(), VOCAB, "{tag}: llama.cpp vocab size");
        let got = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
        let err = max_abs_diff(&want, &got);
        println!("{tag} cpu-vs-llama-debug max |logit diff| {err:e}");
        assert!(
            err < ORACLE_MAX_ABS,
            "{tag}: CPU diverges from llama-debug by {err} (bound {ORACLE_MAX_ABS:e})"
        );
    }
}

fn fuse_attn_qkv(src: &SyntheticModel) -> SyntheticModel {
    let tmp = TempGguf::write("zonos3-split-src", src);
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open split zonos3 gguf");
    let f32_vec = |name: &str| -> Vec<f32> {
        let info = g
            .tensors()
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("missing {name}"));
        let bytes = g.tensor_bytes_arc(name).expect("read bytes");
        infr_gguf::dequant::dequant_block(info.dtype, &bytes).expect("dequant")
    };
    let q_dim = N_HEAD * HD;
    let kv_dim = N_KV * HD;
    let mut tensors = Vec::new();
    for t in &src.tensors {
        if let Some(prefix) = t.name.strip_suffix("attn_q.weight") {
            let mut qkv = f32_vec(&t.name);
            qkv.extend(f32_vec(&format!("{prefix}attn_k.weight")));
            qkv.extend(f32_vec(&format!("{prefix}attn_v.weight")));
            tensors.push(TensorSpec::new(
                format!("{prefix}attn_qkv.weight"),
                vec![NE, q_dim + 2 * kv_dim],
                Fill::Exact(qkv),
            ));
        } else if t.name.ends_with("attn_k.weight") || t.name.ends_with("attn_v.weight") {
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

#[test]
fn synthetic_zonos3_fused_attn_qkv_and_explicit_layout_match_split_interval() {
    let split = zonos3_model(&[true, false, true, false], false, false, DType::F32);
    let fused = fuse_attn_qkv(&split);
    let explicit = zonos3_model(&[true, false, true, false], true, false, DType::F32);
    let want = cpu_logits("zonos3-split", &split, LONG_PROMPT);
    let got_fused = cpu_logits("zonos3-fused", &fused, LONG_PROMPT);
    let err = max_abs_diff(&want, &got_fused);
    println!("synthetic zonos3 fused attn_qkv vs split max |diff| {err:e}");
    assert!(
        err < 1.0e-5,
        "fused attn_qkv diverges from split attn_q/k/v by {err}"
    );
    let got_explicit = cpu_logits("zonos3-explicit", &explicit, LONG_PROMPT);
    assert_eq!(
        want, got_explicit,
        "explicit recurrent_layers must match full_attention_interval"
    );
}

#[test]
fn synthetic_zonos3_planted_ablations_move_logits() {
    let base_model = zonos3_model(&[true, false, true, false], false, false, DType::F32);
    let base = cpu_logits("zonos3-planted-base", &base_model, LONG_PROMPT);

    for (label, name) in [
        ("ssm_a", "blk.0.ssm_a"),
        ("attn_q_norm", "blk.1.attn_q_norm.weight"),
        ("attn_gate", "blk.1.attn_gate.weight"),
        ("attn_res_score", "blk.1.attn_res_score.weight"),
        ("ffn_res_score", "blk.1.ffn_res_score.weight"),
        ("output_res_score", "output_res_score.weight"),
        ("ffn_latent_down", "blk.1.ffn_latent_down.weight"),
        ("exp_probs_b", "blk.1.exp_probs_b.bias"),
    ] {
        let mut altered = zonos3_model(&[true, false, true, false], false, false, DType::F32);
        let t = altered
            .tensors
            .iter_mut()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("missing {name}"));
        let flipped: Vec<f32> = if name.ends_with("ssm_a") {
            f32_values(t).into_iter().map(|v| v * 3.0).collect()
        } else if name.ends_with("exp_probs_b.bias") {
            f32_values(t)
                .into_iter()
                .enumerate()
                .map(|(i, v)| if i >= 2 { v + 5.0 } else { v - 5.0 })
                .collect()
        } else {
            f32_values(t).into_iter().map(|v| -v).collect()
        };
        t.fill = Fill::Exact(flipped);
        let got = cpu_logits("zonos3-planted", &altered, LONG_PROMPT);
        let moved = max_abs_diff(&base, &got);
        println!("synthetic zonos3 planted {label}: max |Δ| {moved:e}");
        assert!(
            moved > 1.0e-3,
            "planted change to {label} moved logits by only {moved}"
        );
    }
}

#[test]
fn synthetic_zonos3_cpu_rows_give_the_same_bits_in_any_chunks() {
    let model = zonos3_model(&[true, false, true, false], false, false, DType::Q8_0);
    let tmp = TempGguf::write("zonos3-rows", &model);
    let load_fn = |cfg| {
        infr_llama::SeamModel::load_with(tmp.path(), None, cfg)
            .unwrap_or_else(|e| panic!("synthetic zonos3 load: {e}"))
    };
    let prompt: Vec<u32> = (0..12).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
    row_identity::assert_row_count_identity(
        "synthetic zonos3",
        &load_fn,
        &kv_config(),
        &prompt,
        4,
        &[7, 3, 2, 1],
    );
}

#[test]
fn synthetic_zonos3_bad_tensor_shapes_and_metal_ep_backends_are_refused() {
    let mut bad = zonos3_model(&[true, false, true, false], false, false, DType::F32);
    let target = "blk.1.attn_q_norm.weight";
    let t = bad
        .tensors
        .iter_mut()
        .find(|t| t.name == target)
        .expect("attn_q_norm.weight");
    t.shape = vec![4, 4];
    t.fill = Fill::Rand(0.1);
    let tmp_bad = TempGguf::write("zonos3-bad-shape", &bad);
    let Err(err) = load_cpu(&tmp_bad).and_then(|m| m.prefill_logits_cpu(SHORT_PROMPT)) else {
        panic!("zonos3: bad tensor shape must fail");
    };
    assert!(err.to_string().contains(target), "{err}");

    let good = zonos3_model(&[true, false, true, false], false, false, DType::F32);
    let tmp_good = TempGguf::write("zonos3-refusal", &good);
    let g = infr_gguf::Gguf::open(tmp_good.path()).expect("open gguf");
    let cfg = infr_llama::Config::from_gguf(&g).expect("parse config");
    assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok());
    assert!(refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok());
    for be in ["metal", "expert_parallel"] {
        let err = refuse_unimplemented_arch_on(&cfg, be)
            .expect_err("Metal/EP backend must refuse")
            .to_string();
        assert!(err.contains("zonos3") && err.contains(be), "{be}: {err}");
    }

    let seam = load_cpu(&tmp_good).expect("load zonos3");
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
        .expect_err("Metal must refuse zonos3")
        .to_string();
    assert!(
        metal_err.contains("not yet implemented") || metal_err.contains("macOS only"),
        "zonos3 metal: {metal_err}"
    );
    let ep_err = seam
        .generate_ep_ids(&[0, 1], SHORT_PROMPT, 1, |_| {})
        .expect_err("expert_parallel must refuse zonos3")
        .to_string();
    assert!(
        ep_err.contains("zonos3") && ep_err.contains("not yet implemented"),
        "zonos3 ep: {ep_err}"
    );
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn synthetic_zonos3_vulkan_matches_cpu() {
    let Some(_vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let prof_ops = infr_testkit::env_config().prof.ops;
    if prof_ops {
        infr_prof_rt::arm_device_report();
    }
    let decode_tokens: [u32; 4] = [14, 29, 7, 52];

    for (tag, is_recr, explicit_recr, fused_qkv, expert_dtype, bound, is_quant) in [
        (
            "zonos3-interval-f32",
            [true, false, true, false],
            false,
            false,
            DType::F32,
            1.5e-2f32,
            false,
        ),
        (
            "zonos3-explicit-fused-f32",
            [false, true, true, false],
            true,
            true,
            DType::F32,
            1.5e-2f32,
            false,
        ),
        (
            "zonos3-interval-q8",
            [true, false, true, false],
            false,
            false,
            DType::Q8_0,
            3.0e-2f32,
            true,
        ),
    ] {
        let model = zonos3_model(&is_recr, explicit_recr, fused_qkv, expert_dtype);
        let tmp = TempGguf::write(tag, &model);
        let loaded = load_with_kv(&tmp, DType::F16).expect("zonos3 model loads");
        if !is_quant {
            for prompt in [SHORT_PROMPT, LONG_PROMPT] {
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
