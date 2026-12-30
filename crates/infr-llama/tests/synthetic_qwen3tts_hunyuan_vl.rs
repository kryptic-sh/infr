//! Synthetic-GGUF parity & backend-refusal suite for `qwen3tts` and `hunyuan_vl` CPU and Vulkan
//! execution:
//! - verifies `qwen3tts` matches `qwen3` on full/tied heads, pads smaller codec `output.weight`
//!   heads with leading `-inf` matching `qwen3vl.cpp`, and matches live `llama-debug`;
//! - verifies `hunyuan_vl` matches `hunyuan-dense` across NEOX, M-RoPE `rope.dimension_sections`,
//!   `rope.scaling.alpha`, tied `output.weight`, QKV biases, and fused `attn_qkv.weight`, and
//!   matches live `llama-debug`;
//! - verifies config, tensor-shape, and EP backend refusals (while CPU, Vulkan, and Metal are
//!   allowed);
//! - verifies multi-step prefill + decode CPU row-count identity across ubatch heights and
//!   Vulkan-vs-CPU parity (F16 KV cache).

#[path = "support/llama_fixture.rs"]
mod llama_fixture;
#[path = "support/row_identity.rs"]
mod row_identity;

use infr_llama::SeamModel;
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
use infr_testkit::llama_cpp::llama_debug_logits;
use llama_fixture::{max_abs_diff, token_text};
use std::path::PathBuf;
use std::sync::Arc;

const N_LAYER: usize = 3;
const NE: usize = 64;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const HD: usize = 16;
const N_FF: usize = 48;
const VOCAB: usize = 64;
const TIED_TTS_VOCAB: usize = 3072;
const ROPE_THETA: f32 = 10_000.0;
const RMS_EPS: f32 = 1.0e-5;
const IMROPE_SECTIONS: [u32; 4] = [3, 3, 2, 0];
const MROPE_SECTIONS: [u32; 4] = [2, 2, 4, 0];

const SHORT_PROMPT: &[u32] = &[17];
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61, 14, 33, 20, 47];

fn vocab_tokens(vocab: usize) -> Vec<String> {
    (0..vocab)
        .map(|i| {
            if i < 94 {
                token_text(i as u32).to_string()
            } else {
                format!("<tok_{i}>")
            }
        })
        .collect()
}

fn varied_gain(n: usize, phase: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.55 + 0.2 * (((i * 7 + phase) % 11) as f32 - 5.0) / 5.0)
        .collect()
}

fn base_meta(arch: &str, vocab: usize, pre: Option<&str>) -> Vec<(String, Meta)> {
    let k = |key: &str| format!("{arch}.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = vec![
        ("general.architecture".to_string(), Meta::Str(arch.into())),
        u("block_count", N_LAYER),
        u("context_length", 128),
        u("embedding_length", NE),
        u("feed_forward_length", N_FF),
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
            Meta::StrArr(vocab_tokens(vocab)),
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
    if let Some(p) = pre {
        meta.push(("tokenizer.ggml.pre".to_string(), Meta::Str(p.into())));
    }
    meta
}

fn build_qwen3_family_model(
    arch: &str,
    vocab: usize,
    output_vocab: Option<usize>,
    deepstack_layers: Option<u32>,
    fused_qkv: bool,
) -> SyntheticModel {
    let k = |key: &str| format!("{arch}.{key}");
    let mut meta = base_meta(arch, vocab, None);
    if arch == "qwen3tts" || arch == "qwen3vl" {
        meta.push((
            k("rope.dimension_sections"),
            Meta::U32Arr(IMROPE_SECTIONS.to_vec()),
        ));
        if let Some(ds) = deepstack_layers {
            meta.push((k("n_deepstack_layers"), Meta::U32(ds)));
        }
    }

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, vocab], Fill::Rand(0.5)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
    ];
    if let Some(ov) = output_vocab {
        tensors.push(TensorSpec::new(
            "output.weight",
            vec![NE, ov],
            Fill::Rand(0.3),
        ));
    }

    for l in 0..N_LAYER {
        let mut t = |name: &str, shape: Vec<usize>, fill: Fill| {
            tensors.push(TensorSpec::new(format!("blk.{l}.{name}"), shape, fill));
        };
        t("attn_norm.weight", vec![NE], Fill::Gain);
        if fused_qkv {
            t(
                "attn_qkv.weight",
                vec![NE, (N_HEAD + 2 * N_KV) * HD],
                Fill::Rand(0.35),
            );
        } else {
            t("attn_q.weight", vec![NE, N_HEAD * HD], Fill::Rand(0.35));
            t("attn_k.weight", vec![NE, N_KV * HD], Fill::Rand(0.35));
            t("attn_v.weight", vec![NE, N_KV * HD], Fill::Rand(0.35));
        }
        t(
            "attn_output.weight",
            vec![N_HEAD * HD, NE],
            Fill::Rand(0.25),
        );
        t("attn_q_norm.weight", vec![HD], Fill::Gain);
        t("attn_k_norm.weight", vec![HD], Fill::Gain);
        t("ffn_norm.weight", vec![NE], Fill::Gain);
        t("ffn_gate.weight", vec![NE, N_FF], Fill::Rand(0.3));
        t("ffn_up.weight", vec![NE, N_FF], Fill::Rand(0.3));
        t("ffn_down.weight", vec![N_FF, NE], Fill::Rand(0.2));
    }

    SyntheticModel { meta, tensors }
}

fn build_hunyuan_family_model(
    arch: &str,
    with_output: bool,
    sections: Option<[u32; 4]>,
    alpha: Option<f32>,
    fused_qkv: bool,
    qkv_bias: bool,
) -> SyntheticModel {
    let k = |key: &str| format!("{arch}.{key}");
    let mut meta = base_meta(arch, VOCAB, Some("hunyuan-dense"));
    if let Some(secs) = sections {
        meta.push((k("rope.dimension_sections"), Meta::U32Arr(secs.to_vec())));
    }
    if let Some(a) = alpha {
        meta.push((k("rope.scaling.alpha"), Meta::F32(a)));
    }

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
    ];
    if with_output {
        tensors.push(TensorSpec::new(
            "output.weight",
            vec![NE, VOCAB],
            Fill::Rand(0.3),
        ));
    }

    for l in 0..N_LAYER {
        let mut t = |name: &str, shape: Vec<usize>, fill: Fill| {
            tensors.push(TensorSpec::new(format!("blk.{l}.{name}"), shape, fill));
        };
        t("attn_norm.weight", vec![NE], Fill::Gain);
        if fused_qkv {
            t(
                "attn_qkv.weight",
                vec![NE, (N_HEAD + 2 * N_KV) * HD],
                Fill::Rand(0.35),
            );
        } else {
            t("attn_q.weight", vec![NE, N_HEAD * HD], Fill::Rand(0.35));
            t("attn_k.weight", vec![NE, N_KV * HD], Fill::Rand(0.35));
            t("attn_v.weight", vec![NE, N_KV * HD], Fill::Rand(0.35));
        }
        if qkv_bias {
            t("attn_q.bias", vec![N_HEAD * HD], Fill::Rand(0.2));
            t("attn_k.bias", vec![N_KV * HD], Fill::Rand(0.2));
            t("attn_v.bias", vec![N_KV * HD], Fill::Rand(0.2));
        }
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
        t("ffn_gate.weight", vec![NE, N_FF], Fill::Rand(0.3));
        t("ffn_up.weight", vec![NE, N_FF], Fill::Rand(0.3));
        t("ffn_down.weight", vec![N_FF, NE], Fill::Rand(0.2));
    }

    SyntheticModel { meta, tensors }
}

fn kv_config(kv_dtype: &str) -> infr_llama::EngineConfig {
    let mut cfg = infr_testkit::env_device_config();
    let dt = infr_core::budget::parse_kv_dtype(kv_dtype).expect("valid kv dtype");
    cfg.kv.type_k = Some(dt);
    cfg.kv.type_k_specified = true;
    cfg.kv.type_v = Some(dt);
    cfg.kv.type_v_specified = true;
    cfg
}

fn load_with_kv(tmp: &TempGguf, kv_dtype: &str) -> anyhow::Result<SeamModel> {
    SeamModel::load_with(tmp.path(), None, Arc::new(kv_config(kv_dtype)))
}

fn load_cpu(tmp: &TempGguf) -> anyhow::Result<SeamModel> {
    load_with_kv(tmp, "f32")
}

fn cpu_logits(tag: &str, model: &SyntheticModel, prompt: &[u32]) -> Vec<f32> {
    let tmp = TempGguf::write(tag, model);
    load_cpu(&tmp)
        .expect("load synthetic cpu model")
        .prefill_logits_cpu(prompt)
        .expect("cpu prefill logits")
}

fn find_llama_debug() -> Option<PathBuf> {
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join("llama-debug");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    for fixed in ["/usr/bin/llama-debug", "/usr/sbin/llama-debug"] {
        let candidate = PathBuf::from(fixed);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn assert_padded_logits_match(want: &[f32], got: &[f32], pad: usize, bound: f32, label: &str) {
    assert_eq!(want.len(), got.len(), "{label}: length mismatch");
    for (i, (&w, &g)) in want[..pad].iter().zip(&got[..pad]).enumerate() {
        assert!(
            w == f32::NEG_INFINITY && g == f32::NEG_INFINITY,
            "{label}: expected -inf at padded index {i}, got want={w} got={g}"
        );
    }
    assert!(
        got[pad..].iter().all(|x| x.is_finite()),
        "{label}: non-finite active head logit on got"
    );
    let err = max_abs_diff(&want[pad..], &got[pad..]);
    println!(
        "{label} max |logit diff| on active head [{}..{}]: {err:e}",
        pad,
        want.len()
    );
    assert!(err < bound, "{label} diverges by {err:e} (bound {bound:e})");
}

#[test]
fn qwen3tts_text_logits_match_qwen3_and_smaller_output_head_pads_neg_inf() {
    for prompt in [SHORT_PROMPT, LONG_PROMPT] {
        let tts = build_qwen3_family_model("qwen3tts", VOCAB, Some(VOCAB), Some(2), false);
        let q3 = build_qwen3_family_model("qwen3", VOCAB, Some(VOCAB), None, false);
        let got_tts = cpu_logits(&format!("q3tts-full-{}", prompt.len()), &tts, prompt);
        let got_q3 = cpu_logits(&format!("q3-full-{}", prompt.len()), &q3, prompt);
        assert_eq!(max_abs_diff(&got_tts, &got_q3), 0.0);

        // Tied fallback (`output.weight` absent, `vocab == 3072`).
        let tts_tied = build_qwen3_family_model("qwen3tts", TIED_TTS_VOCAB, None, Some(1), false);
        let q3_tied = build_qwen3_family_model("qwen3", TIED_TTS_VOCAB, None, None, false);
        let got_tts_tied = cpu_logits(&format!("q3tts-tied-{}", prompt.len()), &tts_tied, prompt);
        let got_q3_tied = cpu_logits(&format!("q3-tied-{}", prompt.len()), &q3_tied, prompt);
        assert_eq!(max_abs_diff(&got_tts_tied, &got_q3_tied), 0.0);
    }

    // Smaller codec `output.weight` (`[NE, 32]`, `vocab = 64`): leading 32 logits are `-inf` and
    // trailing 32 logits match `output.weight` directly.
    let small_out = 32usize;
    let pad = VOCAB - small_out;
    let tts_small = build_qwen3_family_model("qwen3tts", VOCAB, Some(small_out), None, false);
    let got_small = cpu_logits("q3tts-small-out", &tts_small, LONG_PROMPT);
    assert_eq!(got_small.len(), VOCAB);
    assert!(got_small[..pad].iter().all(|&x| x == f32::NEG_INFINITY));
    assert!(got_small[pad..].iter().all(|x| x.is_finite()));

    // Leading `-inf` means argmax picks only from `[pad..VOCAB)`.
    let tmp = TempGguf::write("q3tts-small-gen", &tts_small);
    let ids = load_cpu(&tmp)
        .expect("load small-head qwen3tts")
        .generate_cpu_ids(LONG_PROMPT, 4, |_| {})
        .expect("generate small-head qwen3tts");
    assert_eq!(ids.len(), 4);
    assert!(
        ids.iter()
            .all(|&id| (id as usize) >= pad && (id as usize) < VOCAB),
        "generated id outside active output head: {ids:?}"
    );
}

#[test]
fn hunyuan_vl_logits_match_hunyuan_dense_across_mrope_alpha_tied_and_qkv_variants() {
    for prompt in [SHORT_PROMPT, LONG_PROMPT] {
        let base = build_hunyuan_family_model("hunyuan-dense", true, None, None, false, false);
        let vl_neox = build_hunyuan_family_model("hunyuan_vl", true, None, None, false, false);
        let vl_mrope = build_hunyuan_family_model(
            "hunyuan_vl",
            true,
            Some(MROPE_SECTIONS),
            None,
            false,
            false,
        );
        let got_base = cpu_logits(&format!("hy-dense-{}", prompt.len()), &base, prompt);
        let got_neox = cpu_logits(&format!("hy-vl-neox-{}", prompt.len()), &vl_neox, prompt);
        let got_mrope = cpu_logits(&format!("hy-vl-mrope-{}", prompt.len()), &vl_mrope, prompt);
        assert_eq!(max_abs_diff(&got_base, &got_neox), 0.0);
        assert_eq!(max_abs_diff(&got_base, &got_mrope), 0.0);
    }

    // Alpha scaling + tied output + QKV biases + M-RoPE sections match `hunyuan-dense` with
    // identical alpha, tied output, and QKV biases.
    let dense_alpha =
        build_hunyuan_family_model("hunyuan-dense", false, None, Some(50.0), false, true);
    let vl_alpha = build_hunyuan_family_model(
        "hunyuan_vl",
        false,
        Some(MROPE_SECTIONS),
        Some(50.0),
        false,
        true,
    );
    let got_dense = cpu_logits("hy-dense-alpha", &dense_alpha, LONG_PROMPT);
    let got_vl = cpu_logits("hy-vl-alpha", &vl_alpha, LONG_PROMPT);
    assert_eq!(max_abs_diff(&got_dense, &got_vl), 0.0);
}

#[test]
fn qwen3tts_and_hunyuan_vl_allow_cpu_vulkan_metal_and_refuse_ep_and_invalid_models() {
    let tts = build_qwen3_family_model("qwen3tts", VOCAB, Some(32), Some(2), false);
    let hyvl = build_hunyuan_family_model(
        "hunyuan_vl",
        true,
        Some(MROPE_SECTIONS),
        Some(50.0),
        false,
        false,
    );
    for (arch, model, mut bad) in [
        (
            "qwen3tts",
            tts,
            build_qwen3_family_model("qwen3tts", VOCAB, Some(32), Some(2), false),
        ),
        (
            "hunyuan_vl",
            hyvl,
            build_hunyuan_family_model(
                "hunyuan_vl",
                true,
                Some(MROPE_SECTIONS),
                Some(50.0),
                false,
                false,
            ),
        ),
    ] {
        let tmp = TempGguf::write(&format!("{arch}-be-refuse"), &model);
        let seam = load_cpu(&tmp).expect("cpu load");
        for be in ["cpu", "vulkan", "metal"] {
            assert!(
                infr_llama::seam::refuse_unimplemented_arch_on(seam.config(), be).is_ok(),
                "{arch} on {be}"
            );
        }
        let err = infr_llama::seam::refuse_unimplemented_arch_on(seam.config(), "expert_parallel")
            .expect_err("EP backend must refuse")
            .to_string();
        assert!(
            err.contains(arch)
                && err.contains("CPU, Vulkan, and Metal only")
                && err.contains("expert_parallel"),
            "{arch} on expert_parallel: {err}"
        );
        #[cfg(not(target_os = "macos"))]
        {
            let ep_err = seam
                .generate_ep_ids(&[0], SHORT_PROMPT, 1, |_| {})
                .expect_err("EP must refuse")
                .to_string();
            assert!(
                ep_err.contains(arch) && ep_err.contains("not yet implemented"),
                "{arch} EP refusal: {ep_err}"
            );
        }

        // Bad tensor shape refused.
        for t in &mut bad.tensors {
            if t.name == "blk.0.ffn_gate.weight" {
                t.shape = vec![NE, 1];
                t.fill = Fill::Exact(vec![0.0; NE]);
            }
        }
        let bad_tmp = TempGguf::write(&format!("{arch}-badshape"), &bad);
        let err = load_cpu(&bad_tmp)
            .and_then(|s| s.prefill_logits_cpu(SHORT_PROMPT))
            .expect_err("bad tensor shape must fail")
            .to_string();
        assert!(err.contains("blk.0.ffn_gate.weight"), "{err}");
    }

    // `qwen3tts` tied fallback requires vocab >= 3072.
    let small_tied = build_qwen3_family_model("qwen3tts", VOCAB, None, None, false);
    let small_tied_tmp = TempGguf::write("q3tts-small-tied-refuse", &small_tied);
    let err = load_cpu(&small_tied_tmp)
        .err()
        .expect("qwen3tts without output.weight and vocab < 3072 must fail")
        .to_string();
    assert!(err.contains("3072"), "{err}");

    // `hunyuan_vl` M-RoPE assigning pairs to the 4th stream is refused on text.
    let bad_mrope =
        build_hunyuan_family_model("hunyuan_vl", true, Some([2, 2, 2, 2]), None, false, false);
    let bad_mrope_tmp = TempGguf::write("hy-vl-4th-stream", &bad_mrope);
    let err = load_cpu(&bad_mrope_tmp)
        .err()
        .expect("4th-stream M-RoPE must fail")
        .to_string();
    assert!(err.contains("fourth M-RoPE stream"), "{err}");
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn qwen3tts_and_hunyuan_vl_vulkan_matches_cpu() {
    let Some(_) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let decode_tokens: [u32; 4] = [9, 17, 25, 33];
    let bound = 2.0e-3f32;
    let cases = [
        (
            "qwen3tts-full",
            build_qwen3_family_model("qwen3tts", VOCAB, Some(VOCAB), Some(2), false),
            0usize,
        ),
        (
            "qwen3tts-codec-32",
            build_qwen3_family_model("qwen3tts", VOCAB, Some(32), Some(2), false),
            VOCAB - 32,
        ),
        (
            "hunyuan_vl-neox",
            build_hunyuan_family_model("hunyuan_vl", true, None, None, false, false),
            0usize,
        ),
        (
            "hunyuan_vl-mrope-alpha-tied-fused",
            build_hunyuan_family_model(
                "hunyuan_vl",
                false,
                Some(MROPE_SECTIONS),
                Some(50.0),
                true,
                false,
            ),
            0usize,
        ),
    ];

    for (tag, model, pad) in cases {
        let tmp = TempGguf::write(&format!("{tag}-vk"), &model);
        let loaded = load_with_kv(&tmp, "f16").expect("synthetic Vulkan load");

        let want_pf = loaded.prefill_logits_cpu(LONG_PROMPT).expect("cpu prefill");
        let got_pf = loaded
            .prefill_logits_vulkan(LONG_PROMPT)
            .expect("vulkan prefill");
        if pad > 0 {
            assert_padded_logits_match(&want_pf, &got_pf, pad, bound, &format!("{tag} prefill"));
        } else {
            let pf_err = max_abs_diff(&want_pf, &got_pf);
            println!(
                "{tag} prefill ({} tok): max |logit diff| = {pf_err:e}",
                LONG_PROMPT.len()
            );
            assert!(
                pf_err < bound,
                "{tag} prefill diverges on Vulkan: {pf_err:e} (bound {bound:e})"
            );
        }

        let cpu_f = loaded
            .forced_logits(
                infr_llama::seam::ForcedOn::Cpu,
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
                |_| {},
                LONG_PROMPT,
                decode_tokens.len(),
                infr_llama::seam::PrefillHead::All,
                cpu_f.routing.as_ref(),
                |step, _| decode_tokens[step],
            )
            .expect("vulkan forced_logits");
        assert_eq!(cpu_f.logits.len(), vk_f.logits.len(), "{tag}: forced len");
        if pad > 0 {
            let n_rows = cpu_f.logits.len() / VOCAB;
            assert_eq!(n_rows * VOCAB, cpu_f.logits.len());
            let mut max_err = 0.0f32;
            for r in 0..n_rows {
                let w_row = &cpu_f.logits[r * VOCAB..(r + 1) * VOCAB];
                let g_row = &vk_f.logits[r * VOCAB..(r + 1) * VOCAB];
                for (i, (&w, &g)) in w_row[..pad].iter().zip(&g_row[..pad]).enumerate() {
                    assert!(
                        w == f32::NEG_INFINITY && g == f32::NEG_INFINITY,
                        "{tag} row {r}: expected -inf at padded index {i}, got want={w} got={g}"
                    );
                }
                assert!(
                    g_row[pad..].iter().all(|x| x.is_finite()),
                    "{tag} row {r}: non-finite active head logit on Vulkan"
                );
                max_err = max_err.max(max_abs_diff(&w_row[pad..], &g_row[pad..]));
            }
            println!(
                "{tag} prefill+{}-decode: max |logit diff| on active head [{}..{}] = {max_err:e}",
                decode_tokens.len(),
                pad,
                VOCAB
            );
            assert!(
                max_err < bound,
                "{tag} prefill+{}-decode diverges on Vulkan: {max_err:e} (bound {bound:e})",
                decode_tokens.len()
            );
        } else {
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
}

#[cfg(target_os = "macos")]
#[test]
fn qwen3tts_and_hunyuan_vl_metal_matches_cpu() {
    if infr_metal::MetalBackend::new().is_err() {
        infr_testkit::note_skip(&"no Metal GPU available");
        return;
    }
    let decode_tokens: [u32; 4] = [9, 17, 25, 33];
    let bound = 2.0e-3f32;
    let cases = [
        (
            "qwen3tts-full-mtl",
            build_qwen3_family_model("qwen3tts", VOCAB, Some(VOCAB), Some(2), false),
            0usize,
            false,
        ),
        (
            "qwen3tts-codec-32-mtl",
            build_qwen3_family_model("qwen3tts", VOCAB, Some(32), Some(2), false),
            VOCAB - 32,
            false,
        ),
        (
            "hunyuan_vl-neox-mtl",
            build_hunyuan_family_model("hunyuan_vl", true, None, None, false, false),
            0usize,
            true,
        ),
        (
            "hunyuan_vl-mrope-alpha-tied-fused-mtl",
            build_hunyuan_family_model(
                "hunyuan_vl",
                false,
                Some(MROPE_SECTIONS),
                Some(50.0),
                true,
                false,
            ),
            0usize,
            true,
        ),
    ];

    for (tag, model, pad, is_hy_vl) in cases {
        let tmp = TempGguf::write(tag, &model);
        let loaded = load_with_kv(&tmp, "f16").expect("synthetic Metal load");

        let cpu_f = loaded
            .forced_logits(
                infr_llama::seam::ForcedOn::Cpu,
                |_| {},
                LONG_PROMPT,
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
                LONG_PROMPT,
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
        if is_hy_vl {
            assert!(
                mtl_f.kernels.contains(&"qknorm_f32"),
                "{tag}: expected Metal post-rope QkNorm kernel, got {:?}",
                mtl_f.kernels
            );
        } else {
            assert!(
                mtl_f.kernels.iter().any(|k| k.starts_with("qknormrope")),
                "{tag}: expected Metal QkNormRope kernel, got {:?}",
                mtl_f.kernels
            );
        }
        assert_eq!(cpu_f.logits.len(), mtl_f.logits.len(), "{tag}: forced len");
        if pad > 0 {
            let n_rows = cpu_f.logits.len() / VOCAB;
            assert_eq!(n_rows * VOCAB, cpu_f.logits.len());
            let mut max_err = 0.0f32;
            for r in 0..n_rows {
                let w_row = &cpu_f.logits[r * VOCAB..(r + 1) * VOCAB];
                let g_row = &mtl_f.logits[r * VOCAB..(r + 1) * VOCAB];
                for (i, (&w, &g)) in w_row[..pad].iter().zip(&g_row[..pad]).enumerate() {
                    assert!(
                        w == f32::NEG_INFINITY && g == f32::NEG_INFINITY,
                        "{tag} row {r}: expected -inf at padded index {i}, got want={w} got={g}"
                    );
                }
                assert!(
                    g_row[pad..].iter().all(|x| x.is_finite()),
                    "{tag} row {r}: non-finite active head logit on Metal"
                );
                max_err = max_err.max(max_abs_diff(&w_row[pad..], &g_row[pad..]));
            }
            println!(
                "{tag} prefill+{}-decode: max |logit diff| on active head [{}..{}] = {max_err:e}",
                decode_tokens.len(),
                pad,
                VOCAB
            );
            assert!(
                max_err < bound,
                "{tag} prefill+{}-decode diverges on Metal: {max_err:e} (bound {bound:e})",
                decode_tokens.len()
            );
        } else {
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
}

#[test]
fn qwen3tts_and_hunyuan_vl_cpu_logits_match_live_llama_debug() {
    let Some(exe) = find_llama_debug() else {
        infr_testkit::note_skip(&"llama-debug not found on PATH, /usr/bin, or /usr/sbin");
        return;
    };
    let exe_str = exe.to_str().expect("utf-8 llama-debug path");
    let args: [&std::ffi::OsStr; 8] = [
        "--cache-type-k".as_ref(),
        "f32".as_ref(),
        "--cache-type-v".as_ref(),
        "f32".as_ref(),
        "--flash-attn".as_ref(),
        "off".as_ref(),
        "--device".as_ref(),
        "none".as_ref(),
    ];
    let prompt_text: String = LONG_PROMPT.iter().map(|&id| token_text(id)).collect();

    // 1. qwen3tts: full head, smaller codec head (32 of 64), and tied >= 3072 vocab.
    for (tag, model, pad) in [
        (
            "qwen3tts-full",
            build_qwen3_family_model("qwen3tts", VOCAB, Some(VOCAB), Some(2), false),
            0usize,
        ),
        (
            "qwen3tts-codec-32",
            build_qwen3_family_model("qwen3tts", VOCAB, Some(32), Some(2), false),
            VOCAB - 32,
        ),
        (
            "qwen3tts-tied-3072",
            build_qwen3_family_model("qwen3tts", TIED_TTS_VOCAB, None, Some(1), false),
            0usize,
        ),
    ] {
        let tmp = TempGguf::write(tag, &model);
        let got = load_cpu(&tmp)
            .expect("load synthetic qwen3tts")
            .prefill_logits_cpu(LONG_PROMPT)
            .expect("cpu prefill");
        let (tokens, want) = llama_debug_logits(exe_str, tmp.path(), &prompt_text, &args);
        assert_eq!(tokens, LONG_PROMPT, "{tag}: tokenization mismatch");
        if pad > 0 {
            assert_padded_logits_match(&want, &got, pad, 1e-4, tag);
        } else {
            let err = max_abs_diff(&want, &got);
            println!("{tag} max |logit diff| vs llama-debug: {err:e}");
            assert!(err < 1e-4, "{tag} diverges from llama-debug by {err:e}");
        }
    }

    // 2. hunyuan_vl: plain NEOX, M-RoPE + alpha + tied + biases, and fused attn_qkv.
    for (tag, model) in [
        (
            "hunyuan_vl-neox",
            build_hunyuan_family_model("hunyuan_vl", true, None, None, false, false),
        ),
        (
            "hunyuan_vl-mrope-alpha-tied-bias",
            build_hunyuan_family_model(
                "hunyuan_vl",
                false,
                Some(MROPE_SECTIONS),
                Some(50.0),
                false,
                true,
            ),
        ),
        (
            "hunyuan_vl-fused-qkv",
            build_hunyuan_family_model(
                "hunyuan_vl",
                true,
                Some(MROPE_SECTIONS),
                Some(20.0),
                true,
                false,
            ),
        ),
    ] {
        let tmp = TempGguf::write(tag, &model);
        let got = load_cpu(&tmp)
            .expect("load synthetic hunyuan_vl")
            .prefill_logits_cpu(LONG_PROMPT)
            .expect("cpu prefill");
        let (tokens, want) = llama_debug_logits(exe_str, tmp.path(), &prompt_text, &args);
        assert_eq!(tokens, LONG_PROMPT, "{tag}: tokenization mismatch");
        let err = max_abs_diff(&want, &got);
        println!("{tag} max |logit diff| vs llama-debug: {err:e}");
        assert!(err < 1e-4, "{tag} diverges from llama-debug by {err:e}");
    }
}

#[test]
fn qwen3tts_and_hunyuan_vl_cpu_decode_row_count_identity() {
    for (tag, model) in [
        (
            "qwen3tts-full",
            build_qwen3_family_model("qwen3tts", VOCAB, Some(VOCAB), Some(2), false),
        ),
        (
            "qwen3tts-codec-32",
            build_qwen3_family_model("qwen3tts", VOCAB, Some(32), Some(2), false),
        ),
        (
            "hunyuan_vl-mrope-alpha",
            build_hunyuan_family_model(
                "hunyuan_vl",
                false,
                Some(MROPE_SECTIONS),
                Some(50.0),
                false,
                true,
            ),
        ),
    ] {
        let tmp = TempGguf::write(&format!("{tag}-row-id"), &model);
        let load = |cfg| SeamModel::load_with(tmp.path(), None, cfg).expect("synthetic model load");
        row_identity::assert_row_count_identity(
            &format!("synthetic {tag}"),
            &load,
            &infr_llama::EngineConfig::default(),
            LONG_PROMPT,
            4,
            &[0, 1, 4],
        );
    }
}
