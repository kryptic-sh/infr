//! Synthetic-GGUF parity & backend-refusal suite for `qwen3vl` and `qwen3vlmoe` text-decoder
//! backbones:
//! - verifies `qwen3vl` matches `qwen3` and `qwen3vlmoe` matches `qwen3moe` bit-identically on
//!   text-only prompts (IMROPE with uniform 1-D positions collapses to NEOX RoPE, and
//!   `n_deepstack_layers` is a no-op without vision features);
//! - verifies optional `output.weight` fallback (tied `token_embd.weight`);
//! - verifies tensor shape mismatch and EP backend refusals (`expert_parallel`), while CPU,
//!   Vulkan, and Metal are allowed;
//! - verifies Vulkan-vs-CPU prefill and multi-step decode logit parity on GPU;
//! - verifies Metal-vs-CPU prefill and multi-step decode logit parity, with the kernels each
//!   architecture must dispatch, when a Metal GPU is available;
//! - verifies live `llama-debug` CPU logit parity when `llama-debug` is present on `PATH`,
//!   `/usr/bin`, or `/usr/sbin` (skipping cleanly via `infr_testkit::note_skip` when absent).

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

const N_LAYER: usize = 4;
const NE: usize = 32;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const HD: usize = 8;
const N_FF: usize = 64;
const N_EXPERT: usize = 4;
const N_USED: usize = 2;
const N_FF_EXP: usize = 32;
const VOCAB: usize = 64;
const ROPE_THETA: f32 = 1.0e6;
const RMS_EPS: f32 = 1.0e-6;
const SECTIONS: [u32; 4] = [2, 1, 1, 0];

const SHORT_PROMPT: &[u32] = &[3];
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61, 14, 33, 20, 47];

fn build_model(arch: &str, with_output: bool, deepstack_layers: Option<u32>) -> SyntheticModel {
    let is_vl = arch == "qwen3vl" || arch == "qwen3vlmoe";
    let is_moe = arch == "qwen3moe" || arch == "qwen3vlmoe";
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
    if is_vl {
        meta.push((
            k("rope.dimension_sections"),
            Meta::U32Arr(SECTIONS.to_vec()),
        ));
        if let Some(ds) = deepstack_layers {
            meta.push((k("n_deepstack_layers"), Meta::U32(ds)));
        }
    }
    if is_moe {
        meta.extend([
            u("expert_count", N_EXPERT),
            u("expert_used_count", N_USED),
            u("expert_feed_forward_length", N_FF_EXP),
        ]);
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
        t("attn_q.weight", vec![NE, N_HEAD * HD], Fill::Rand(0.35));
        t("attn_k.weight", vec![NE, N_KV * HD], Fill::Rand(0.35));
        t("attn_v.weight", vec![NE, N_KV * HD], Fill::Rand(0.35));
        t(
            "attn_output.weight",
            vec![N_HEAD * HD, NE],
            Fill::Rand(0.25),
        );
        t("attn_q_norm.weight", vec![HD], Fill::Gain);
        t("attn_k_norm.weight", vec![HD], Fill::Gain);
        t("ffn_norm.weight", vec![NE], Fill::Gain);
        if is_moe {
            t("ffn_gate_inp.weight", vec![NE, N_EXPERT], Fill::Rand(0.6));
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
        } else {
            t("ffn_gate.weight", vec![NE, N_FF], Fill::Rand(0.3));
            t("ffn_up.weight", vec![NE, N_FF], Fill::Rand(0.3));
            t("ffn_down.weight", vec![N_FF, NE], Fill::Rand(0.2));
        }
    }

    SyntheticModel { meta, tensors }
}

fn kv_config(kv: &str) -> infr_llama::EngineConfig {
    let mut cfg = infr_testkit::env_device_config();
    let dt = infr_core::budget::parse_kv_dtype(kv).expect("kv dtype");
    cfg.kv.type_k = Some(dt);
    cfg.kv.type_k_specified = true;
    cfg.kv.type_v = Some(dt);
    cfg.kv.type_v_specified = true;
    cfg
}

fn load_with_kv(tmp: &TempGguf, kv: &str) -> anyhow::Result<SeamModel> {
    SeamModel::load_with(tmp.path(), None, Arc::new(kv_config(kv)))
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

#[test]
fn qwen3vl_text_logits_match_qwen3_and_tied_embeddings_work() {
    for (vl_arch, base_arch) in [("qwen3vl", "qwen3"), ("qwen3vlmoe", "qwen3moe")] {
        for with_output in [true, false] {
            let vl = build_model(vl_arch, with_output, Some(2));
            let base = build_model(base_arch, with_output, None);
            for prompt in [SHORT_PROMPT, LONG_PROMPT] {
                let got_vl = cpu_logits(
                    &format!("{vl_arch}-out{with_output}-len{}", prompt.len()),
                    &vl,
                    prompt,
                );
                let got_base = cpu_logits(
                    &format!("{base_arch}-out{with_output}-len{}", prompt.len()),
                    &base,
                    prompt,
                );
                let diff = max_abs_diff(&got_vl, &got_base);
                assert_eq!(
                    diff, 0.0,
                    "{vl_arch} (with_output={with_output}) differed from {base_arch} by {diff:e}"
                );
            }
        }
    }
}

#[test]
fn qwen3vl_and_qwen3vlmoe_allow_cpu_vulkan_metal_and_refuse_ep_and_bad_tensor_shapes() {
    for (arch, tensor_to_break) in [
        ("qwen3vl", "blk.0.ffn_gate.weight"),
        ("qwen3vlmoe", "blk.0.ffn_gate_exps.weight"),
    ] {
        let model = build_model(arch, true, Some(2));
        let tmp = TempGguf::write(&format!("{arch}-refuse"), &model);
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
        #[cfg(vulkan_backend)]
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

        // Break a weight tensor shape and verify load refuses it.
        let mut bad = build_model(arch, true, Some(2));
        for t in &mut bad.tensors {
            if t.name == tensor_to_break {
                t.shape = vec![NE, 1];
                t.fill = Fill::Exact(vec![0.0; NE]);
            }
        }
        let bad_tmp = TempGguf::write(&format!("{arch}-badshape"), &bad);
        let err = load_cpu(&bad_tmp)
            .and_then(|s| s.prefill_logits_cpu(SHORT_PROMPT))
            .expect_err("bad tensor shape must fail")
            .to_string();
        assert!(err.contains(tensor_to_break), "{err}");
    }
}

#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn qwen3vl_and_qwen3vlmoe_vulkan_matches_cpu() {
    let Some(_) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let decode_tokens: [u32; 4] = [9, 17, 25, 33];
    let bound = 2.0e-3f32;
    for (arch, with_output) in [
        ("qwen3vl", true),
        ("qwen3vl", false),
        ("qwen3vlmoe", true),
        ("qwen3vlmoe", false),
    ] {
        let tag = format!("{arch}-out{with_output}-vk");
        let model = build_model(arch, with_output, Some(2));
        let tmp = TempGguf::write(&tag, &model);
        let loaded = load_with_kv(&tmp, "f16").expect("synthetic Vulkan load");

        let want_pf = loaded.prefill_logits_cpu(LONG_PROMPT).expect("cpu prefill");
        let got_pf = loaded
            .prefill_logits_vulkan(LONG_PROMPT)
            .expect("vulkan prefill");
        let pf_err = max_abs_diff(&want_pf, &got_pf);
        println!(
            "{tag} prefill ({} tok): max |logit diff| = {pf_err:e}",
            LONG_PROMPT.len()
        );
        assert!(
            pf_err < bound,
            "{tag} prefill diverges on Vulkan: {pf_err:e} (bound {bound:e})"
        );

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

#[cfg(metal_backend)]
#[test]
fn qwen3vl_and_qwen3vlmoe_metal_matches_cpu() {
    if infr_metal::MetalBackend::new().is_err() {
        infr_testkit::note_skip(&"no Metal GPU available");
        return;
    }
    let decode_tokens: [u32; 4] = [9, 17, 25, 33];
    for (tag, model, is_moe, is_q8, bound) in [
        (
            "qwen3vl-out-true-mtl",
            build_model("qwen3vl", true, Some(2)),
            false,
            false,
            2.0e-3f32,
        ),
        (
            "qwen3vl-out-false-mtl",
            build_model("qwen3vl", false, Some(2)),
            false,
            false,
            2.0e-3f32,
        ),
        (
            "qwen3vlmoe-f32-mtl",
            build_model("qwen3vlmoe", true, Some(2)),
            true,
            false,
            2.0e-3f32,
        ),
        (
            "qwen3vlmoe-q8-mtl",
            qwen3vlmoe_q8_model(),
            true,
            true,
            1.5e-2f32,
        ),
    ] {
        let tmp = TempGguf::write(tag, &model);
        let loaded = load_with_kv(&tmp, "f16").expect("synthetic Metal load");
        let cpu_on = if is_q8 {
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
        assert!(
            mtl_f.kernels.iter().any(|k| k.starts_with("qknormrope")),
            "{tag}: expected Metal QkNormRope kernel, got {:?}",
            mtl_f.kernels
        );
        if is_moe && is_q8 {
            assert!(
                mtl_f.kernels.contains(&"linear_q8_0_moe")
                    && mtl_f.kernels.contains(&"moe_act_f32")
                    && mtl_f.kernels.contains(&"moe_reduce"),
                "{tag}: expected Metal Q8_0 MoE device kernels, got {:?}",
                mtl_f.kernels
            );
        }
        if is_q8 {
            assert!(
                mtl_f.kernels.contains(&"linear_q8_0_cmm")
                    && (mtl_f.kernels.contains(&"row_scale_f16")
                        || mtl_f.kernels.contains(&"rmsnorm_srow_f32")
                        || mtl_f.kernels.contains(&"gatedactfused_srow_f32")),
                "{tag}: expected Metal fused-QKV half-fragment kernels, got {:?}",
                mtl_f.kernels
            );
        }
        let err = max_abs_diff(&cpu_f.logits, &mtl_f.logits);
        let mag = cpu_f
            .logits
            .iter()
            .fold(0.0f32, |m, &v| m.max(v.abs()))
            .max(1.0);
        let rel = err / mag;
        println!(
            "{tag} prefill+{}-decode: max |logit diff| = {err:e} (max |logit| {mag:e}, rel {rel:e})",
            decode_tokens.len()
        );
        if is_q8 {
            // Q8_0 attn weights pass Metal's fused-QKV gate (`combined_gu` + native dense dtype),
            // so the prefill QKV GEMM runs `linear_q8_0_cmm`: the half-fragment tile stages its
            // weights and row-scaled activations as f16 (`row_scale_f16` or a fused `*_srow_f32`
            // producer) while `CpuReference`
            // stays pure f32. Bound relative to max|logit|, as the other quant Metal checks do.
            assert!(
                rel < bound,
                "{tag} prefill+{}-decode rel diff on Metal: {rel:e} (abs {err:e}, bound {bound:e})",
                decode_tokens.len()
            );
        } else {
            assert!(
                err < bound,
                "{tag} prefill+{}-decode diverges on Metal: {err:e} (bound {bound:e})",
                decode_tokens.len()
            );
        }
    }
}

#[test]
fn qwen3vl_and_qwen3vlmoe_cpu_logits_match_live_llama_debug() {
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

    for (arch, with_output) in [
        ("qwen3vl", true),
        ("qwen3vl", false),
        ("qwen3vlmoe", true),
        ("qwen3vlmoe", false),
    ] {
        let model = build_model(arch, with_output, Some(2));
        let tmp = TempGguf::write(&format!("{arch}-live-out{with_output}"), &model);
        let got = load_cpu(&tmp)
            .expect("load synthetic model")
            .prefill_logits_cpu(LONG_PROMPT)
            .expect("cpu prefill");

        let prompt_text: String = LONG_PROMPT.iter().map(|&id| token_text(id)).collect();
        let (tokens, want) = llama_debug_logits(exe_str, tmp.path(), &prompt_text, &args);
        assert_eq!(
            tokens, LONG_PROMPT,
            "llama.cpp tokenized prompt differently"
        );
        assert_eq!(want.len(), VOCAB);

        let err = max_abs_diff(&want, &got);
        println!("{arch} (output.weight={with_output}) max |logit diff| vs llama-debug: {err:e}");
        assert!(
            err < 1e-4,
            "{arch} (output.weight={with_output}) diverges from llama-debug by {err:e}"
        );
    }
}

fn qwen3vlmoe_q8_model() -> SyntheticModel {
    let mut model = build_model("qwen3vlmoe", false, Some(2));
    for t in &mut model.tensors {
        if t.name.starts_with("blk.")
            && (t.name.contains("attn_") || t.name.contains("ffn_"))
            && t.name.ends_with(".weight")
            && !t.name.ends_with("attn_norm.weight")
            && !t.name.ends_with("attn_q_norm.weight")
            && !t.name.ends_with("attn_k_norm.weight")
            && !t.name.ends_with("ffn_norm.weight")
            && !t.name.ends_with("ffn_gate_inp.weight")
        {
            t.fill = Fill::Quant(infr_core::tensor::DType::Q8_0);
        }
    }
    model
}

#[test]
fn qwen3vl_and_qwen3vlmoe_cpu_decode_row_count_identity_and_qkv_variants() {
    for arch in ["qwen3vl", "qwen3vlmoe"] {
        let model = if arch == "qwen3vlmoe" {
            qwen3vlmoe_q8_model()
        } else {
            build_model(arch, false, Some(2))
        };
        let ubatches: &[usize] = if arch == "qwen3vlmoe" {
            &[5, 3, 2, 1]
        } else {
            &[0, 1, 4]
        };
        let tmp = TempGguf::write(&format!("{arch}-row-id"), &model);
        let load = |cfg| {
            SeamModel::load_with(tmp.path(), None, cfg).expect("synthetic qwen3vl model load")
        };
        row_identity::assert_row_count_identity(
            &format!("synthetic {arch}"),
            &load,
            &infr_llama::EngineConfig::default(),
            LONG_PROMPT,
            4,
            ubatches,
        );

        // Verify split QKV with biases matches `qwen3`/`qwen3moe` with identical weights & biases.
        let base_arch = if arch == "qwen3vlmoe" {
            "qwen3moe"
        } else {
            "qwen3"
        };
        let mut biased_vl = build_model(arch, true, Some(2));
        let mut biased_base = build_model(base_arch, true, None);
        for l in 0..N_LAYER {
            for (suffix, dim) in [
                ("attn_q.bias", N_HEAD * HD),
                ("attn_k.bias", N_KV * HD),
                ("attn_v.bias", N_KV * HD),
            ] {
                biased_vl.tensors.push(TensorSpec::new(
                    format!("blk.{l}.{suffix}"),
                    vec![dim],
                    Fill::Rand(0.25),
                ));
                biased_base.tensors.push(TensorSpec::new(
                    format!("blk.{l}.{suffix}"),
                    vec![dim],
                    Fill::Rand(0.25),
                ));
            }
        }
        let vl_logits = cpu_logits(&format!("{arch}-bias"), &biased_vl, LONG_PROMPT);
        let base_logits = cpu_logits(&format!("{base_arch}-bias"), &biased_base, LONG_PROMPT);
        assert_eq!(
            max_abs_diff(&vl_logits, &base_logits),
            0.0,
            "{arch} biased QKV differed from {base_arch}"
        );
    }
}
