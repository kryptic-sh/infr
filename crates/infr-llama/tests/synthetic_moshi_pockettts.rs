//! Synthetic-GGUF CPU and Vulkan parity, tensor-shape validation, and Metal/EP refusal tests for
//! modern speech / TTS transformer backbones: `moshi` and `pockettts`.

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
const PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61, 14, 22, 7];
const MOSHI_ORACLE_MAX_ABS: f32 = 1e-4;
// llama.cpp's ggml-cpu evaluates `ggml_gelu` via an f16 lookup table (`ggml_table_gelu_f16`),
// whereas infr computes f32 tanh-GELU directly (`Op::Gelu`), so 2 GELU layers + LayerNorm
// accumulate ~1e-3 logit delta while keeping cosine > 0.99999.
const POCKETTTS_ORACLE_MAX_ABS: f32 = 2e-3;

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

fn load_with_kv(tmp: &TempGguf, kv_dt: DType) -> anyhow::Result<infr_llama::SeamModel> {
    let mut cfg = infr_testkit::env_device_config();
    cfg.kv.type_k = Some(kv_dt);
    cfg.kv.type_k_specified = true;
    cfg.kv.type_v = Some(kv_dt);
    cfg.kv.type_v_specified = true;
    infr_llama::SeamModel::load_with(tmp.path(), None, Arc::new(cfg))
}

fn load_cpu(tmp: &TempGguf) -> anyhow::Result<infr_llama::SeamModel> {
    load_with_kv(tmp, DType::F32)
}

fn moshi_model(n_vocab_out: usize, fused_qkv: bool, qkv_bias: bool) -> SyntheticModel {
    let n_layer = 2usize;
    let n_head = 4usize;
    let n_kv = 2usize;
    let hd = NE / n_head;
    let nff = 48usize;
    let swa = 4usize;
    let k = |key: &str| format!("moshi.{key}");
    let mut meta = vec![
        ("general.architecture".into(), Meta::Str("moshi".into())),
        (k("block_count"), Meta::U32(n_layer as u32)),
        (k("context_length"), Meta::U32(128)),
        (k("embedding_length"), Meta::U32(NE as u32)),
        (k("feed_forward_length"), Meta::U32(nff as u32)),
        (k("attention.head_count"), Meta::U32(n_head as u32)),
        (k("attention.head_count_kv"), Meta::U32(n_kv as u32)),
        (k("attention.key_length"), Meta::U32(hd as u32)),
        (k("attention.value_length"), Meta::U32(hd as u32)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1e-6)),
        (k("attention.sliding_window"), Meta::U32(swa as u32)),
        (k("rope.dimension_count"), Meta::U32(hd as u32)),
        (k("rope.freq_base"), Meta::F32(50_000.0)),
    ];
    meta.extend(tokenizer_meta("default"));

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
        TensorSpec::new("output.weight", vec![NE, n_vocab_out], Fill::Rand(0.3)),
    ];
    for l in 0..n_layer {
        let mut t = |name: &str, shape: Vec<usize>, fill: Fill| {
            tensors.push(TensorSpec::new(format!("blk.{l}.{name}"), shape, fill));
        };
        t("attn_norm.weight", vec![NE], Fill::Gain);
        if fused_qkv {
            t(
                "attn_qkv.weight",
                vec![NE, (n_head + 2 * n_kv) * hd],
                Fill::Rand(0.35),
            );
        } else {
            t("attn_q.weight", vec![NE, n_head * hd], Fill::Rand(0.35));
            t("attn_k.weight", vec![NE, n_kv * hd], Fill::Rand(0.35));
            t("attn_v.weight", vec![NE, n_kv * hd], Fill::Rand(0.35));
        }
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

fn pockettts_model(fused_qkv: bool, qkv_bias: bool) -> SyntheticModel {
    let n_layer = 2usize;
    let n_head = 4usize;
    let n_kv = 2usize;
    let hd = NE / n_head;
    let nff = 48usize;
    let k = |key: &str| format!("pockettts.{key}");
    let mut meta = vec![
        ("general.architecture".into(), Meta::Str("pockettts".into())),
        (k("block_count"), Meta::U32(n_layer as u32)),
        (k("context_length"), Meta::U32(128)),
        (k("embedding_length"), Meta::U32(NE as u32)),
        (k("feed_forward_length"), Meta::U32(nff as u32)),
        (k("attention.head_count"), Meta::U32(n_head as u32)),
        (k("attention.head_count_kv"), Meta::U32(n_kv as u32)),
        (k("attention.key_length"), Meta::U32(hd as u32)),
        (k("attention.value_length"), Meta::U32(hd as u32)),
        (k("attention.layer_norm_epsilon"), Meta::F32(1e-5)),
        (k("rope.dimension_count"), Meta::U32(hd as u32)),
        (k("rope.freq_base"), Meta::F32(10_000.0)),
    ];
    meta.extend(tokenizer_meta("default"));

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
        TensorSpec::new("output_norm.bias", vec![NE], Fill::Rand(0.12)),
    ];
    for l in 0..n_layer {
        let mut t = |name: &str, shape: Vec<usize>, fill: Fill| {
            tensors.push(TensorSpec::new(format!("blk.{l}.{name}"), shape, fill));
        };
        t("attn_norm.weight", vec![NE], Fill::Gain);
        t("attn_norm.bias", vec![NE], Fill::Rand(0.12));
        if fused_qkv {
            t(
                "attn_qkv.weight",
                vec![NE, (n_head + 2 * n_kv) * hd],
                Fill::Rand(0.35),
            );
            if qkv_bias {
                t(
                    "attn_qkv.bias",
                    vec![(n_head + 2 * n_kv) * hd],
                    Fill::Rand(0.15),
                );
            }
        } else {
            t("attn_q.weight", vec![NE, n_head * hd], Fill::Rand(0.35));
            t("attn_k.weight", vec![NE, n_kv * hd], Fill::Rand(0.35));
            t("attn_v.weight", vec![NE, n_kv * hd], Fill::Rand(0.35));
            if qkv_bias {
                t("attn_q.bias", vec![n_head * hd], Fill::Rand(0.15));
                t("attn_k.bias", vec![n_kv * hd], Fill::Rand(0.15));
                t("attn_v.bias", vec![n_kv * hd], Fill::Rand(0.15));
            }
        }
        t(
            "attn_output.weight",
            vec![n_head * hd, NE],
            Fill::Rand(0.25),
        );
        t("ffn_norm.weight", vec![NE], Fill::Gain);
        t("ffn_norm.bias", vec![NE], Fill::Rand(0.12));
        t("ffn_up.weight", vec![NE, nff], Fill::Rand(0.35));
        t("ffn_down.weight", vec![nff, NE], Fill::Rand(0.15));
    }
    SyntheticModel { meta, tensors }
}

fn check_llama_debug_parity(
    tag: &str,
    model: &SyntheticModel,
    prompt: &[u32],
    neg_inf_from: Option<usize>,
    tol: f32,
) {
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
    assert_eq!(got.len(), VOCAB, "{tag}: infr logit count");

    let finite_end = neg_inf_from.unwrap_or(VOCAB);
    let err = max_abs_diff(&want[..finite_end], &got[..finite_end]);
    let (dot_num, norm_w, norm_g) = want[..finite_end].iter().zip(&got[..finite_end]).fold(
        (0.0f64, 0.0f64, 0.0f64),
        |(d, nw, ng), (&w, &g)| {
            let (wf, gf) = (f64::from(w), f64::from(g));
            (d + wf * gf, nw + wf * wf, ng + gf * gf)
        },
    );
    let cosine = dot_num / (norm_w.sqrt() * norm_g.sqrt());
    println!("{tag}: cpu-vs-llama-debug max |logit diff| = {err:e}, cosine = {cosine:.9}");
    assert!(
        err < tol && cosine > 0.999_99,
        "{tag}: max_abs_diff {err:e} (tol {tol:e}) / cosine {cosine}"
    );
    if let Some(start) = neg_inf_from {
        for i in start..VOCAB {
            assert_eq!(
                got[i],
                f32::NEG_INFINITY,
                "{tag}: infr trailing vocab logit[{i}] must be -inf"
            );
            assert_eq!(
                want[i],
                f32::NEG_INFINITY,
                "{tag}: llama-debug trailing vocab logit[{i}] must be -inf"
            );
        }
    }
}

#[test]
fn moshi_cpu_logits_match_llama_debug() {
    check_llama_debug_parity(
        "moshi-full-vocab",
        &moshi_model(VOCAB, false, false),
        PROMPT,
        None,
        MOSHI_ORACLE_MAX_ABS,
    );
    check_llama_debug_parity(
        "moshi-truncated-vocab-qkv-bias",
        &moshi_model(48, true, true),
        PROMPT,
        Some(48),
        MOSHI_ORACLE_MAX_ABS,
    );

    // Also exercise multi-row verify logits expansion when output.weight is truncated.
    let tmp = TempGguf::write("moshi-verify-rows", &moshi_model(48, false, false));
    let loaded = load_cpu(&tmp).expect("load moshi");
    let (logits, _) = loaded
        .verify_logits_and_h_cpu(PROMPT)
        .expect("verify rows logits");
    assert_eq!(logits.len(), PROMPT.len() * VOCAB);
    for r in 0..PROMPT.len() {
        let row = &logits[r * VOCAB..(r + 1) * VOCAB];
        assert!(row[..48].iter().all(|v| v.is_finite()));
        assert!(row[48..].iter().all(|&v| v == f32::NEG_INFINITY));
    }
}

#[test]
fn pockettts_cpu_logits_match_llama_debug() {
    check_llama_debug_parity(
        "pockettts-split",
        &pockettts_model(false, false),
        PROMPT,
        None,
        POCKETTTS_ORACLE_MAX_ABS,
    );
    check_llama_debug_parity(
        "pockettts-fused-qkv-bias",
        &pockettts_model(true, true),
        PROMPT,
        None,
        POCKETTTS_ORACLE_MAX_ABS,
    );
}

#[test]
fn moshi_and_pockettts_bad_tensor_shapes_and_metal_ep_backends_are_refused() {
    for (tag, mut model, bad_name) in [
        (
            "moshi-bad-output",
            moshi_model(48, false, false),
            "output.weight",
        ),
        (
            "moshi-bad-q",
            moshi_model(VOCAB, false, false),
            "blk.0.attn_q.weight",
        ),
        (
            "pockettts-bad-norm-b",
            pockettts_model(false, false),
            "blk.0.attn_norm.bias",
        ),
        (
            "pockettts-bad-out-norm-b",
            pockettts_model(false, false),
            "output_norm.bias",
        ),
        (
            "pockettts-bad-ffn-up",
            pockettts_model(false, false),
            "blk.0.ffn_up.weight",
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
        assert!(
            msg.contains(bad_name) || msg.contains("invalid head size"),
            "{tag}: {msg}"
        );
    }

    for (tag, model, expected_arch) in [
        ("moshi-refuse", moshi_model(48, false, false), "moshi"),
        (
            "pockettts-refuse",
            pockettts_model(false, false),
            "pockettts",
        ),
    ] {
        let tmp = TempGguf::write(tag, &model);
        let g = infr_gguf::Gguf::open(tmp.path()).expect("open gguf");
        let cfg = infr_llama::Config::from_gguf(&g).expect("parse config");
        for be in ["cpu", "vulkan", "metal"] {
            assert!(
                refuse_unimplemented_arch_on(&cfg, be).is_ok(),
                "{tag} on {be}"
            );
        }
        let _loaded = load_cpu(&tmp).expect("load model for backend refusal");
        let err = refuse_unimplemented_arch_on(&cfg, "expert_parallel")
            .expect_err("EP backend must refuse")
            .to_string();
        assert!(
            err.contains(expected_arch) && err.contains("expert_parallel"),
            "{tag} on expert_parallel: {err}"
        );
        #[cfg(not(target_os = "macos"))]
        {
            let ep_err = _loaded
                .generate_ep_ids(&[0], &PROMPT[..4], 1, |_| {})
                .expect_err("live EP must refuse")
                .to_string();
            assert!(
                ep_err.contains(expected_arch) && ep_err.contains("not yet implemented"),
                "{tag}: unexpected EP refusal: {ep_err}"
            );
        }
    }
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn moshi_and_pockettts_vulkan_matches_cpu() {
    let Some(_) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let decode_tokens: [u32; 4] = [9, 17, 25, 33];
    let bound = 2.0e-3f32;

    for (tag, model, neg_inf_from) in [
        (
            "moshi-full-vocab-vk",
            moshi_model(VOCAB, false, false),
            None,
        ),
        (
            "moshi-truncated-vocab-qkv-bias-vk",
            moshi_model(48, true, true),
            Some(48),
        ),
        ("pockettts-split-vk", pockettts_model(false, false), None),
        (
            "pockettts-fused-qkv-bias-vk",
            pockettts_model(true, true),
            None,
        ),
    ] {
        let tmp = TempGguf::write(tag, &model);
        let loaded = load_with_kv(&tmp, DType::F16).expect("vulkan load");

        let want = loaded.prefill_logits_cpu(PROMPT).expect("cpu prefill");
        let got = loaded
            .prefill_logits_vulkan(PROMPT)
            .expect("vulkan prefill");
        assert_eq!(want.len(), VOCAB, "{tag} prefill cpu len");
        assert_eq!(got.len(), VOCAB, "{tag} prefill vk len");
        let finite_end = neg_inf_from.unwrap_or(VOCAB);
        let prefill_err = max_abs_diff(&want[..finite_end], &got[..finite_end]);
        println!(
            "{tag} prefill ({} tok): max |logit diff| {prefill_err:e}",
            PROMPT.len()
        );
        assert!(
            prefill_err < bound,
            "{tag} prefill diverges on Vulkan: {prefill_err:e} (bound {bound:e})"
        );
        if let Some(start) = neg_inf_from {
            for i in start..VOCAB {
                assert_eq!(
                    want[i],
                    f32::NEG_INFINITY,
                    "{tag} prefill cpu trailing logit[{i}] must be -inf"
                );
                assert_eq!(
                    got[i],
                    f32::NEG_INFINITY,
                    "{tag} prefill vk trailing logit[{i}] must be -inf"
                );
            }
        }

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
                None,
                |step, _| decode_tokens[step],
            )
            .expect("vulkan forced_logits");
        assert_eq!(cpu_f.logits.len(), vk_f.logits.len());
        assert_eq!(cpu_f.logits.len() % VOCAB, 0);
        let rows = cpu_f.logits.len() / VOCAB;
        let mut max_err = 0.0f32;
        for r in 0..rows {
            let cpu_row = &cpu_f.logits[r * VOCAB..(r + 1) * VOCAB];
            let vk_row = &vk_f.logits[r * VOCAB..(r + 1) * VOCAB];
            let row_err = max_abs_diff(&cpu_row[..finite_end], &vk_row[..finite_end]);
            max_err = max_err.max(row_err);
            if let Some(start) = neg_inf_from {
                for i in start..VOCAB {
                    assert_eq!(
                        cpu_row[i],
                        f32::NEG_INFINITY,
                        "{tag} row {r} cpu trailing logit[{i}] must be -inf"
                    );
                    assert_eq!(
                        vk_row[i],
                        f32::NEG_INFINITY,
                        "{tag} row {r} vk trailing logit[{i}] must be -inf"
                    );
                }
            }
        }
        println!(
            "{tag} prefill+{}-decode ({rows} rows): max |logit diff| {max_err:e}",
            decode_tokens.len()
        );
        assert!(
            max_err < bound,
            "{tag} prefill+{}-decode diverges on Vulkan: {max_err:e} (bound {bound:e})",
            decode_tokens.len()
        );
    }
}

#[cfg(target_os = "macos")]
#[test]
fn moshi_metal_matches_cpu() {
    if infr_metal::MetalBackend::new().is_err() {
        infr_testkit::note_skip(&"no Metal GPU available");
        return;
    }
    let decode_tokens: [u32; 4] = [9, 17, 25, 33];
    let bound = 2.0e-3f32;

    for (tag, model, neg_inf_from) in [
        (
            "moshi-full-vocab-mtl",
            moshi_model(VOCAB, false, false),
            None,
        ),
        (
            "moshi-truncated-vocab-qkv-bias-mtl",
            moshi_model(48, true, true),
            Some(48),
        ),
    ] {
        let tmp = TempGguf::write(tag, &model);
        let loaded = load_with_kv(&tmp, DType::F16).expect("metal load");
        let finite_end = neg_inf_from.unwrap_or(VOCAB);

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
                None,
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
        assert_eq!(cpu_f.logits.len(), mtl_f.logits.len());
        assert_eq!(cpu_f.logits.len() % VOCAB, 0);
        let rows = cpu_f.logits.len() / VOCAB;
        let mut max_err = 0.0f32;
        for r in 0..rows {
            let cpu_row = &cpu_f.logits[r * VOCAB..(r + 1) * VOCAB];
            let mtl_row = &mtl_f.logits[r * VOCAB..(r + 1) * VOCAB];
            let row_err = max_abs_diff(&cpu_row[..finite_end], &mtl_row[..finite_end]);
            max_err = max_err.max(row_err);
            if let Some(start) = neg_inf_from {
                for i in start..VOCAB {
                    assert_eq!(
                        cpu_row[i],
                        f32::NEG_INFINITY,
                        "{tag} row {r} cpu trailing logit[{i}] must be -inf"
                    );
                    assert_eq!(
                        mtl_row[i],
                        f32::NEG_INFINITY,
                        "{tag} row {r} mtl trailing logit[{i}] must be -inf"
                    );
                }
            }
        }
        println!(
            "{tag} prefill+{}-decode ({rows} rows): max |logit diff| {max_err:e}",
            decode_tokens.len()
        );
        assert!(
            max_err < bound,
            "{tag} prefill+{}-decode diverges on Metal: {max_err:e} (bound {bound:e})",
            decode_tokens.len()
        );
    }
}
