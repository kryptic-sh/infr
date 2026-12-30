//! Synthetic-GGUF CPU & Vulkan parity, tensor-shape validation, and backend refusal tests for
//! VLM / OCR text decoder backbones: `qwen2vl`, `paddleocr`, and `deepseek2-ocr`.

#[path = "support/llama_fixture.rs"]
mod llama_fixture;

use infr_core::tensor::DType;
use infr_llama::seam::refuse_unimplemented_arch_on;
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
use infr_testkit::llama_cpp::llama_debug_logits;
use llama_fixture::{max_abs_diff, token_text};
use std::ffi::OsStr;
use std::path::PathBuf;
use std::sync::Arc;

const VOCAB: usize = 64;
const NE: usize = 32;
const PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61];
const ORACLE_MAX_ABS: f32 = 2e-4;

fn tokenizer_meta(pre: &str) -> Vec<(String, Meta)> {
    vec![
        (
            "tokenizer.ggml.model".to_string(),
            Meta::Str("gpt2".to_string()),
        ),
        ("tokenizer.ggml.pre".to_string(), Meta::Str(pre.to_string())),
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

fn load_with_kv(tmp: &TempGguf, dt: DType) -> anyhow::Result<infr_llama::SeamModel> {
    let mut cfg = infr_testkit::env_device_config();
    cfg.kv.type_k = Some(dt);
    cfg.kv.type_k_specified = true;
    cfg.kv.type_v = Some(dt);
    cfg.kv.type_v_specified = true;
    infr_llama::SeamModel::load_with(tmp.path(), None, Arc::new(cfg))
}

fn load_cpu(tmp: &TempGguf) -> anyhow::Result<infr_llama::SeamModel> {
    load_with_kv(tmp, DType::F32)
}

fn qwen2vl_model(qkv_bias: bool, tied: bool) -> SyntheticModel {
    let n_layer = 2usize;
    let n_head = 4usize;
    let n_kv = 2usize;
    let hd = 8usize;
    let nff = 48usize;
    let k = |key: &str| format!("qwen2vl.{key}");
    let mut meta = vec![
        ("general.architecture".into(), Meta::Str("qwen2vl".into())),
        (k("block_count"), Meta::U32(n_layer as u32)),
        (k("context_length"), Meta::U32(128)),
        (k("embedding_length"), Meta::U32(NE as u32)),
        (k("feed_forward_length"), Meta::U32(nff as u32)),
        (k("attention.head_count"), Meta::U32(n_head as u32)),
        (k("attention.head_count_kv"), Meta::U32(n_kv as u32)),
        (k("attention.key_length"), Meta::U32(hd as u32)),
        (k("attention.value_length"), Meta::U32(hd as u32)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1e-6)),
        (k("rope.dimension_count"), Meta::U32(hd as u32)),
        (k("rope.freq_base"), Meta::F32(10_000.0)),
        (k("rope.dimension_sections"), Meta::U32Arr(vec![2, 1, 1, 0])),
    ];
    meta.extend(tokenizer_meta("qwen2"));

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
    ];
    if !tied {
        tensors.push(TensorSpec::new(
            "output.weight",
            vec![NE, VOCAB],
            Fill::Rand(0.3),
        ));
    }
    for l in 0..n_layer {
        let mut t = |name: &str, shape: Vec<usize>, fill: Fill| {
            tensors.push(TensorSpec::new(format!("blk.{l}.{name}"), shape, fill));
        };
        t("attn_norm.weight", vec![NE], Fill::Gain);
        t("attn_q.weight", vec![NE, n_head * hd], Fill::Rand(0.35));
        t("attn_k.weight", vec![NE, n_kv * hd], Fill::Rand(0.35));
        t("attn_v.weight", vec![NE, n_kv * hd], Fill::Rand(0.35));
        if qkv_bias {
            t("attn_q.bias", vec![n_head * hd], Fill::Rand(0.15));
            t("attn_k.bias", vec![n_kv * hd], Fill::Rand(0.15));
            t("attn_v.bias", vec![n_kv * hd], Fill::Rand(0.15));
        }
        t(
            "attn_output.weight",
            vec![n_head * hd, NE],
            Fill::Rand(0.25),
        );
        t("ffn_norm.weight", vec![NE], Fill::Gain);
        t("ffn_gate.weight", vec![NE, nff], Fill::Rand(0.35));
        t("ffn_up.weight", vec![NE, nff], Fill::Rand(0.35));
        t("ffn_down.weight", vec![nff, NE], Fill::Rand(0.15));
    }
    SyntheticModel { meta, tensors }
}

fn paddleocr_model(out_bias: bool, qkv_bias: bool) -> SyntheticModel {
    let n_layer = 2usize;
    let n_head = 4usize;
    let n_kv = 2usize;
    let hd = 16usize; // 4 * 16 = 64 != NE (32), matching ERNIE/PaddleOCR-style override
    let nff = 48usize;
    let k = |key: &str| format!("paddleocr.{key}");
    let mut meta = vec![
        ("general.architecture".into(), Meta::Str("paddleocr".into())),
        (k("block_count"), Meta::U32(n_layer as u32)),
        (k("context_length"), Meta::U32(128)),
        (k("embedding_length"), Meta::U32(NE as u32)),
        (k("feed_forward_length"), Meta::U32(nff as u32)),
        (k("attention.head_count"), Meta::U32(n_head as u32)),
        (k("attention.head_count_kv"), Meta::U32(n_kv as u32)),
        (k("attention.key_length"), Meta::U32(hd as u32)),
        (k("attention.value_length"), Meta::U32(hd as u32)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1e-6)),
        (k("rope.dimension_count"), Meta::U32(hd as u32)),
        (k("rope.freq_base"), Meta::F32(10_000.0)),
        (k("rope.dimension_sections"), Meta::U32Arr(vec![2, 3, 3, 0])),
    ];
    meta.extend(tokenizer_meta("qwen2"));

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
        TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.3)),
    ];
    for l in 0..n_layer {
        let mut t = |name: &str, shape: Vec<usize>, fill: Fill| {
            tensors.push(TensorSpec::new(format!("blk.{l}.{name}"), shape, fill));
        };
        t("attn_norm.weight", vec![NE], Fill::Gain);
        t("attn_q.weight", vec![NE, n_head * hd], Fill::Rand(0.35));
        t("attn_k.weight", vec![NE, n_kv * hd], Fill::Rand(0.35));
        t("attn_v.weight", vec![NE, n_kv * hd], Fill::Rand(0.35));
        if qkv_bias {
            t("attn_q.bias", vec![n_head * hd], Fill::Rand(0.15));
            t("attn_k.bias", vec![n_kv * hd], Fill::Rand(0.15));
            t("attn_v.bias", vec![n_kv * hd], Fill::Rand(0.15));
        }
        t(
            "attn_output.weight",
            vec![n_head * hd, NE],
            Fill::Rand(0.25),
        );
        if out_bias {
            t("attn_output.bias", vec![NE], Fill::Rand(0.10));
        }
        t("ffn_norm.weight", vec![NE], Fill::Gain);
        t("ffn_gate.weight", vec![NE, nff], Fill::Rand(0.35));
        t("ffn_up.weight", vec![NE, nff], Fill::Rand(0.35));
        t("ffn_down.weight", vec![nff, NE], Fill::Rand(0.15));
    }
    SyntheticModel { meta, tensors }
}

fn deepseek2_ocr_model(fused_exps: bool, with_epb: bool) -> SyntheticModel {
    let n_layer = 3usize;
    let n_dense_lead = 1usize;
    let n_head = 4usize;
    let hd = NE / n_head;
    let nff = 48usize;
    let n_expert = 4usize;
    let n_used = 2usize;
    let nff_exp = 32usize;
    let n_shared = 2usize;
    let shexp_ff = nff_exp * n_shared;
    let k = |key: &str| format!("deepseek2-ocr.{key}");
    let mut meta = vec![
        (
            "general.architecture".into(),
            Meta::Str("deepseek2-ocr".into()),
        ),
        (k("block_count"), Meta::U32(n_layer as u32)),
        (k("context_length"), Meta::U32(128)),
        (k("embedding_length"), Meta::U32(NE as u32)),
        (k("feed_forward_length"), Meta::U32(nff as u32)),
        (k("attention.head_count"), Meta::U32(n_head as u32)),
        (k("attention.head_count_kv"), Meta::U32(n_head as u32)),
        (k("attention.key_length"), Meta::U32(hd as u32)),
        (k("attention.value_length"), Meta::U32(hd as u32)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1e-6)),
        (k("rope.dimension_count"), Meta::U32(hd as u32)),
        (k("rope.freq_base"), Meta::F32(10_000.0)),
        (
            k("leading_dense_block_count"),
            Meta::U32(n_dense_lead as u32),
        ),
        (k("expert_count"), Meta::U32(n_expert as u32)),
        (k("expert_used_count"), Meta::U32(n_used as u32)),
        (k("expert_feed_forward_length"), Meta::U32(nff_exp as u32)),
        (k("expert_shared_count"), Meta::U32(n_shared as u32)),
        (k("expert_weights_scale"), Meta::F32(1.25)),
        (k("expert_weights_norm"), Meta::Bool(true)),
    ];
    meta.extend(tokenizer_meta("deepseek-v3"));

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
        TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.3)),
    ];
    for l in 0..n_layer {
        let mut t = |name: &str, shape: Vec<usize>, fill: Fill| {
            tensors.push(TensorSpec::new(format!("blk.{l}.{name}"), shape, fill));
        };
        t("attn_norm.weight", vec![NE], Fill::Gain);
        t("attn_q.weight", vec![NE, NE], Fill::Rand(0.35));
        t("attn_k.weight", vec![NE, NE], Fill::Rand(0.35));
        t("attn_v.weight", vec![NE, NE], Fill::Rand(0.35));
        t("attn_output.weight", vec![NE, NE], Fill::Rand(0.25));
        t("ffn_norm.weight", vec![NE], Fill::Gain);
        if l < n_dense_lead {
            t("ffn_gate.weight", vec![NE, nff], Fill::Rand(0.35));
            t("ffn_up.weight", vec![NE, nff], Fill::Rand(0.35));
            t("ffn_down.weight", vec![nff, NE], Fill::Rand(0.15));
        } else {
            t("ffn_gate_inp.weight", vec![NE, n_expert], Fill::Rand(0.6));
            if with_epb {
                t("exp_probs_b.bias", vec![n_expert], Fill::Rand(0.05));
            }
            if fused_exps {
                t(
                    "ffn_gate_up_exps.weight",
                    vec![NE, 2 * nff_exp, n_expert],
                    Fill::Rand(0.35),
                );
            } else {
                t(
                    "ffn_gate_exps.weight",
                    vec![NE, nff_exp, n_expert],
                    Fill::Rand(0.35),
                );
                t(
                    "ffn_up_exps.weight",
                    vec![NE, nff_exp, n_expert],
                    Fill::Rand(0.35),
                );
            }
            t(
                "ffn_down_exps.weight",
                vec![nff_exp, NE, n_expert],
                Fill::Rand(0.15),
            );
            t(
                "ffn_gate_shexp.weight",
                vec![NE, shexp_ff],
                Fill::Rand(0.35),
            );
            t("ffn_up_shexp.weight", vec![NE, shexp_ff], Fill::Rand(0.35));
            t("ffn_down_shexp.weight", vec![shexp_ff, NE], Fill::Rand(0.2));
        }
    }
    SyntheticModel { meta, tensors }
}

fn check_llama_debug_parity(tag: &str, model: &SyntheticModel, prompt: &[u32]) {
    let Some(exe) = find_llama_debug() else {
        infr_testkit::note_skip(&format!("{tag}: llama-debug binary not found"));
        return;
    };
    let tmp = TempGguf::write(tag, model);
    let loaded = load_cpu(&tmp).expect("synthetic model load");
    let p_str: String = prompt.iter().map(|&id| token_text(id)).collect();
    let extra: [&OsStr; 8] = [
        "-ngl".as_ref(),
        "0".as_ref(),
        "-fa".as_ref(),
        "off".as_ref(),
        "-ctk".as_ref(),
        "f32".as_ref(),
        "-ctv".as_ref(),
        "f32".as_ref(),
    ];
    let (ref_tokens, want) = llama_debug_logits(
        exe.to_str().expect("UTF-8 path"),
        tmp.path(),
        &p_str,
        &extra,
    );
    assert_eq!(
        ref_tokens, prompt,
        "{tag}: llama-debug tokenization mismatch"
    );
    assert_eq!(want.len(), VOCAB, "{tag}: llama-debug logit count");

    let got = loaded
        .prefill_logits_cpu(prompt)
        .expect("cpu prefill logits");
    let err = max_abs_diff(&want, &got);
    println!("{tag}: cpu-vs-llama-debug max |logit diff| = {err:e}");
    assert!(
        err < ORACLE_MAX_ABS,
        "{tag}: max_abs_diff {err:e} exceeds tolerance {ORACLE_MAX_ABS:e}"
    );
}

#[test]
fn qwen2vl_cpu_logits_match_llama_debug_and_qwen2() {
    let model = qwen2vl_model(true, false);
    check_llama_debug_parity("qwen2vl-bias-untied", &model, PROMPT);
    check_llama_debug_parity("qwen2vl-bias-tied", &qwen2vl_model(true, true), PROMPT);

    // Changing only general.architecture to "qwen2" (and dropping rope.dimension_sections) must
    // yield bit-identical text-only CPU logits.
    let mut qwen2_equiv = qwen2vl_model(true, false);
    qwen2_equiv
        .meta
        .retain(|(k, _)| k != "qwen2vl.rope.dimension_sections");
    for (k, v) in &mut qwen2_equiv.meta {
        if k == "general.architecture" {
            *v = Meta::Str("qwen2".into());
        } else if let Some(rest) = k.strip_prefix("qwen2vl.") {
            *k = format!("qwen2.{rest}");
        }
    }
    let a = load_cpu(&TempGguf::write("qwen2vl-text", &model))
        .unwrap()
        .prefill_logits_cpu(PROMPT)
        .unwrap();
    let b = load_cpu(&TempGguf::write("qwen2-text", &qwen2_equiv))
        .unwrap()
        .prefill_logits_cpu(PROMPT)
        .unwrap();
    assert_eq!(a, b, "qwen2vl text-only logits must match qwen2 verbatim");
}

#[test]
fn paddleocr_cpu_logits_match_llama_debug() {
    check_llama_debug_parity("paddleocr-out-bias", &paddleocr_model(true, false), PROMPT);
    check_llama_debug_parity("paddleocr-qkv-bias", &paddleocr_model(false, true), PROMPT);
}

#[test]
fn deepseek2_ocr_cpu_logits_match_llama_debug() {
    check_llama_debug_parity(
        "deepseek2-ocr-split-epb",
        &deepseek2_ocr_model(false, true),
        PROMPT,
    );
    check_llama_debug_parity(
        "deepseek2-ocr-fused-no-epb",
        &deepseek2_ocr_model(true, false),
        PROMPT,
    );
}

#[test]
fn vlm_ocr_bad_tensor_shapes_and_metal_ep_backends_are_refused() {
    for (tag, mut model, bad_name) in [
        (
            "qwen2vl-bad-shape",
            qwen2vl_model(true, false),
            "blk.0.attn_q.weight",
        ),
        (
            "paddleocr-bad-shape",
            paddleocr_model(true, false),
            "blk.0.attn_output.bias",
        ),
        (
            "ds2ocr-bad-shape",
            deepseek2_ocr_model(false, true),
            "blk.1.ffn_gate_shexp.weight",
        ),
    ] {
        let t = model
            .tensors
            .iter_mut()
            .find(|t| t.name == bad_name)
            .expect("target tensor");
        t.shape = vec![4, 4];
        t.fill = Fill::Rand(0.1);
        let tmp = TempGguf::write(tag, &model);
        let Err(err) = load_cpu(&tmp).and_then(|m| m.prefill_logits_cpu(PROMPT)) else {
            panic!("{tag}: bad tensor shape must fail");
        };
        let msg = err.to_string();
        assert!(msg.contains(bad_name), "{tag}: {msg}");
    }

    for (tag, model, expected_arch) in [
        ("qwen2vl-refuse", qwen2vl_model(true, false), "qwen2vl"),
        (
            "paddleocr-refuse",
            paddleocr_model(true, false),
            "paddleocr",
        ),
        (
            "ds2ocr-refuse",
            deepseek2_ocr_model(false, true),
            "deepseek2-ocr",
        ),
    ] {
        let tmp = TempGguf::write(tag, &model);
        let loaded = load_cpu(&tmp).expect("load synthetic model");
        let cfg = loaded.config();
        for be in ["cpu", "vulkan", "metal"] {
            assert!(
                refuse_unimplemented_arch_on(cfg, be).is_ok(),
                "{tag} on {be}"
            );
        }
        let err = refuse_unimplemented_arch_on(cfg, "expert_parallel")
            .expect_err("EP backend must refuse")
            .to_string();
        assert!(
            err.contains(expected_arch)
                && err.contains("not yet implemented")
                && err.contains("expert_parallel"),
            "{tag} on expert_parallel: {err}"
        );
        #[cfg(not(target_os = "macos"))]
        {
            let ep_err = loaded
                .generate_ep_ids(&[0], PROMPT, 1, |_| {})
                .expect_err("EP must refuse")
                .to_string();
            assert!(
                ep_err.contains(expected_arch) && ep_err.contains("not yet implemented"),
                "{tag} EP refusal: {ep_err}"
            );
        }
    }
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn vlm_ocr_vulkan_matches_cpu() {
    let Some(_) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let decode_tokens: [u32; 4] = [9, 17, 25, 33];
    let bound = 2.0e-3f32;
    for (tag, model) in [
        ("qwen2vl-bias-untied-vk", qwen2vl_model(true, false)),
        ("qwen2vl-bias-tied-vk", qwen2vl_model(true, true)),
        ("paddleocr-out-bias-vk", paddleocr_model(true, false)),
        ("paddleocr-qkv-bias-vk", paddleocr_model(false, true)),
        (
            "deepseek2-ocr-split-epb-vk",
            deepseek2_ocr_model(false, true),
        ),
        (
            "deepseek2-ocr-fused-no-epb-vk",
            deepseek2_ocr_model(true, false),
        ),
    ] {
        let tmp = TempGguf::write(tag, &model);
        let loaded = load_with_kv(&tmp, DType::F16).expect("synthetic Vulkan load");

        let want_pf = loaded.prefill_logits_cpu(PROMPT).expect("cpu prefill");
        let got_pf = loaded
            .prefill_logits_vulkan(PROMPT)
            .expect("vulkan prefill");
        let pf_err = max_abs_diff(&want_pf, &got_pf);
        println!(
            "{tag} prefill ({} tok): max |logit diff| = {pf_err:e}",
            PROMPT.len()
        );
        assert!(
            pf_err < bound,
            "{tag} prefill diverges on Vulkan: {pf_err:e} (bound {bound:e})"
        );

        let cpu_f = loaded
            .forced_logits(
                infr_llama::seam::ForcedOn::Cpu,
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
                |_| {},
                PROMPT,
                decode_tokens.len(),
                infr_llama::seam::PrefillHead::All,
                cpu_f.routing.as_ref(),
                |step, _| decode_tokens[step],
            )
            .expect("vulkan forced_logits");
        let err = max_abs_diff(&cpu_f.logits, &vk_f.logits);
        println!(
            "{tag} prefill+{}-decode: max |logit diff| = {err:e}",
            decode_tokens.len()
        );
        assert!(
            err < bound,
            "{tag} prefill+{}-decode diverges on Vulkan: {err:e} (bound {bound:e})",
            decode_tokens.len()
        );
    }
}

#[cfg(target_os = "macos")]
#[test]
fn vlm_ocr_metal_matches_cpu() {
    if infr_metal::MetalBackend::new().is_err() {
        infr_testkit::note_skip(&"no Metal GPU available");
        return;
    }
    let decode_tokens: [u32; 4] = [9, 17, 25, 33];
    let bound = 2.0e-3f32;
    for (tag, model) in [
        ("qwen2vl-bias-untied-mtl", qwen2vl_model(true, false)),
        ("qwen2vl-bias-tied-mtl", qwen2vl_model(true, true)),
        ("paddleocr-out-bias-mtl", paddleocr_model(true, false)),
        ("paddleocr-qkv-bias-mtl", paddleocr_model(false, true)),
    ] {
        let tmp = TempGguf::write(tag, &model);
        let loaded = load_with_kv(&tmp, DType::F16).expect("synthetic Metal load");

        let cpu_f = loaded
            .forced_logits(
                infr_llama::seam::ForcedOn::Cpu,
                |_| {},
                PROMPT,
                decode_tokens.len(),
                infr_llama::seam::PrefillHead::All,
                None,
                |step, _| decode_tokens[step],
            )
            .expect("cpu forced_logits");
        let mtl_f = loaded
            .forced_logits(
                infr_llama::seam::ForcedOn::Metal,
                |_| {},
                PROMPT,
                decode_tokens.len(),
                infr_llama::seam::PrefillHead::All,
                cpu_f.routing.as_ref(),
                |step, _| decode_tokens[step],
            )
            .expect("metal forced_logits");
        assert!(
            mtl_f.kernels.iter().any(|k| k.starts_with("linear")),
            "{tag}: expected Metal linear kernel, got {:?}",
            mtl_f.kernels
        );
        assert!(
            mtl_f
                .kernels
                .iter()
                .any(|k| k.starts_with("attn") || k.starts_with("attention_")),
            "{tag}: expected Metal attention kernel, got {:?}",
            mtl_f.kernels
        );
        assert!(
            mtl_f.kernels.iter().any(|k| k.starts_with("rope_")),
            "{tag}: expected Metal RoPE kernel, got {:?}",
            mtl_f.kernels
        );
        let err = max_abs_diff(&cpu_f.logits, &mtl_f.logits);
        println!(
            "{tag} prefill+{}-decode: max |logit diff| = {err:e}",
            decode_tokens.len()
        );
        assert!(
            err < bound,
            "{tag} prefill+{}-decode diverges on Metal: {err:e} (bound {bound:e})",
            decode_tokens.len()
        );
    }
}
