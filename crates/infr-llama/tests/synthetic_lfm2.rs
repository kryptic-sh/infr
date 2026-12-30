//! Synthetic-GGUF harness for `lfm2` and `lfm2moe`: gated short-convolution layers
//! (`Op::ShortConv`) interleaved with GQA attention layers carrying pre-RoPE QK-norm and NEOX
//! RoPE, `token_embd_norm.weight` as the final RMSNorm, optional uniform SWA on `lfm2` at global
//! `rope_theta`, dense leading layers + routed MoE (`exp_probs_b.bias`, `expert_gating_func`) on
//! `lfm2moe`, Vulkan parity against the CPU, and explicit refusals on Metal (`lfm2moe`) and EP.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_lfm2 --locked
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_lfm2 -- --ignored \
//!     synthetic_lfm2_regenerate_llama_cpp_fixtures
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

const N_LAYER: usize = 4;
const NE: usize = 64;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const HD: usize = 16;
const NFF: usize = 96;
const VOCAB: usize = 64;
const L_CACHE: usize = 4;
const WINDOW: usize = 4;
const ROPE_THETA: f32 = 1.0e6;
const RMS_EPS: f32 = 1.0e-5;

const DENSE_LEAD: usize = 1;
const N_EXPERT: usize = 6;
const N_USED: usize = 2;
const N_FF_EXP: usize = 32;

/// `attention.head_count_kv`: zero marks a short-convolution layer.
const KV_PER_LAYER: [u32; N_LAYER] = [0, N_KV as u32, 0, N_KV as u32];

const SHORT_PROMPT: &[u32] = &[3];
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61, 14, 33, 20, 47, 9];
const PROMPTS: [&[u32]; 2] = [SHORT_PROMPT, LONG_PROMPT];

const LFM2_FULL_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_lfm2_full_short_llama_cpp.txt",
    "tests/fixtures/synthetic_lfm2_full_llama_cpp.txt",
];
const LFM2_SWA_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_lfm2_swa_short_llama_cpp.txt",
    "tests/fixtures/synthetic_lfm2_swa_llama_cpp.txt",
];
const LFM2MOE_SOFTMAX_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_lfm2moe_short_llama_cpp.txt",
    "tests/fixtures/synthetic_lfm2moe_llama_cpp.txt",
];
const LFM2MOE_SIGMOID_FIXTURE: &str = "tests/fixtures/synthetic_lfm2moe_sigmoid_llama_cpp.txt";

const ORACLE_MAX_ABS: f32 = 1e-4;
const MOVE_MIN_ABS: f32 = 1e-3;
const ORACLE_KV: &str = "f32";

fn varied_gain(n: usize, phase: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.65 + 0.25 * (((i * 7 + phase) % 11) as f32 - 5.0) / 5.0)
        .collect()
}

fn common_tokenizer_meta() -> Vec<(String, Meta)> {
    vec![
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
    ]
}

fn push_mixer_tensors(tensors: &mut Vec<TensorSpec>, l: usize, ne: usize, quant: bool) {
    let w = |name: &str, shape: Vec<usize>, fill: Fill| {
        TensorSpec::new(format!("blk.{l}.{name}"), shape, fill)
    };
    if KV_PER_LAYER[l] == 0 {
        tensors.push(w(
            "shortconv.conv.weight",
            vec![L_CACHE, ne],
            Fill::Rand(0.5),
        ));
        tensors.push(w(
            "shortconv.in_proj.weight",
            vec![ne, 3 * ne],
            if quant {
                Fill::Quant(DType::Q8_0)
            } else {
                Fill::Rand(0.3)
            },
        ));
        tensors.push(w(
            "shortconv.out_proj.weight",
            vec![ne, ne],
            if quant {
                Fill::Quant(DType::Q8_0)
            } else {
                Fill::Rand(0.2)
            },
        ));
    } else {
        tensors.push(w(
            "attn_q.weight",
            vec![ne, N_HEAD * HD],
            if quant {
                Fill::Quant(DType::Q8_0)
            } else {
                Fill::Rand(0.3)
            },
        ));
        tensors.push(w(
            "attn_k.weight",
            vec![ne, N_KV * HD],
            if quant {
                Fill::Quant(DType::Q8_0)
            } else {
                Fill::Rand(0.3)
            },
        ));
        tensors.push(w(
            "attn_v.weight",
            vec![ne, N_KV * HD],
            if quant {
                Fill::Quant(DType::Q8_0)
            } else {
                Fill::Rand(0.3)
            },
        ));
        tensors.push(w(
            "attn_q_norm.weight",
            vec![HD],
            Fill::Exact(varied_gain(HD, l * 3 + 1)),
        ));
        tensors.push(w(
            "attn_k_norm.weight",
            vec![HD],
            Fill::Exact(varied_gain(HD, l * 5 + 2)),
        ));
        tensors.push(w(
            "attn_output.weight",
            vec![N_HEAD * HD, ne],
            if quant {
                Fill::Quant(DType::Q8_0)
            } else {
                Fill::Rand(0.2)
            },
        ));
    }
}

fn lfm2_model(ne: usize, with_swa: bool, tied_output: bool, quant: bool) -> SyntheticModel {
    let k = |key: &str| format!("lfm2.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = vec![
        ("general.architecture".into(), Meta::Str("lfm2".into())),
        u("block_count", N_LAYER),
        u("context_length", 64),
        u("embedding_length", ne),
        u("feed_forward_length", NFF),
        u("attention.head_count", N_HEAD),
        (
            k("attention.head_count_kv"),
            Meta::U32Arr(KV_PER_LAYER.to_vec()),
        ),
        u("attention.key_length", HD),
        u("attention.value_length", HD),
        u("rope.dimension_count", HD),
        (k("rope.freq_base"), Meta::F32(ROPE_THETA)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        u("shortconv.l_cache", L_CACHE),
    ];
    if with_swa {
        meta.push(u("attention.sliding_window", WINDOW));
    }
    meta.extend(common_tokenizer_meta());

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![ne, VOCAB], Fill::Rand(0.5)),
        TensorSpec::new(
            "token_embd_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, 13)),
        ),
    ];
    if !tied_output {
        tensors.push(TensorSpec::new(
            "output.weight",
            vec![ne, VOCAB],
            Fill::Rand(0.35),
        ));
    }
    for l in 0..N_LAYER {
        let w = |name: &str, shape: Vec<usize>, fill: Fill| {
            TensorSpec::new(format!("blk.{l}.{name}"), shape, fill)
        };
        tensors.push(w(
            "attn_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, l * 3 + 2)),
        ));
        tensors.push(w(
            "ffn_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, l * 5 + 3)),
        ));
        push_mixer_tensors(&mut tensors, l, ne, quant);
        tensors.push(w(
            "ffn_gate.weight",
            vec![ne, NFF],
            if quant {
                Fill::Quant(DType::Q4K)
            } else {
                Fill::Rand(0.2)
            },
        ));
        tensors.push(w(
            "ffn_up.weight",
            vec![ne, NFF],
            if quant {
                Fill::Quant(DType::Q4K)
            } else {
                Fill::Rand(0.2)
            },
        ));
        tensors.push(w(
            "ffn_down.weight",
            vec![NFF, ne],
            if quant {
                Fill::Quant(DType::Q5_0)
            } else {
                Fill::Rand(0.2)
            },
        ));
    }
    SyntheticModel { meta, tensors }
}

fn lfm2moe_model(ne: usize, gating_func: u8, quant: bool) -> SyntheticModel {
    let k = |key: &str| format!("lfm2moe.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = vec![
        ("general.architecture".into(), Meta::Str("lfm2moe".into())),
        u("block_count", N_LAYER),
        u("context_length", 64),
        u("embedding_length", ne),
        u("feed_forward_length", NFF),
        u("attention.head_count", N_HEAD),
        (
            k("attention.head_count_kv"),
            Meta::U32Arr(KV_PER_LAYER.to_vec()),
        ),
        u("attention.key_length", HD),
        u("attention.value_length", HD),
        u("rope.dimension_count", HD),
        (k("rope.freq_base"), Meta::F32(ROPE_THETA)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        u("shortconv.l_cache", L_CACHE),
        u("leading_dense_block_count", DENSE_LEAD),
        u("expert_count", N_EXPERT),
        u("expert_used_count", N_USED),
        u("expert_feed_forward_length", N_FF_EXP),
        u("expert_gating_func", usize::from(gating_func)),
    ];
    meta.extend(common_tokenizer_meta());

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![ne, VOCAB], Fill::Rand(0.5)),
        TensorSpec::new(
            "token_embd_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, 17)),
        ),
        TensorSpec::new("output.weight", vec![ne, VOCAB], Fill::Rand(0.35)),
    ];
    for l in 0..N_LAYER {
        let w = |name: &str, shape: Vec<usize>, fill: Fill| {
            TensorSpec::new(format!("blk.{l}.{name}"), shape, fill)
        };
        tensors.push(w(
            "attn_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, l * 3 + 2)),
        ));
        tensors.push(w(
            "ffn_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, l * 5 + 3)),
        ));
        push_mixer_tensors(&mut tensors, l, ne, quant);
        if l < DENSE_LEAD {
            tensors.push(w(
                "ffn_gate.weight",
                vec![ne, NFF],
                if quant {
                    Fill::Quant(DType::Q4K)
                } else {
                    Fill::Rand(0.25)
                },
            ));
            tensors.push(w(
                "ffn_up.weight",
                vec![ne, NFF],
                if quant {
                    Fill::Quant(DType::Q4K)
                } else {
                    Fill::Rand(0.25)
                },
            ));
            tensors.push(w(
                "ffn_down.weight",
                vec![NFF, ne],
                if quant {
                    Fill::Quant(DType::Q5_0)
                } else {
                    Fill::Rand(0.2)
                },
            ));
        } else {
            tensors.push(w(
                "ffn_gate_inp.weight",
                vec![ne, N_EXPERT],
                Fill::Rand(0.6),
            ));
            let epb: Vec<f32> = (0..N_EXPERT)
                .map(|e| 0.35 * (((e + l * 3) % 5) as f32 - 2.0))
                .collect();
            tensors.push(w("exp_probs_b.bias", vec![N_EXPERT], Fill::Exact(epb)));
            tensors.push(w(
                "ffn_gate_exps.weight",
                vec![ne, N_FF_EXP, N_EXPERT],
                if quant {
                    Fill::Quant(DType::Q8_0)
                } else {
                    Fill::Rand(0.3)
                },
            ));
            tensors.push(w(
                "ffn_up_exps.weight",
                vec![ne, N_FF_EXP, N_EXPERT],
                if quant {
                    Fill::Quant(DType::Q8_0)
                } else {
                    Fill::Rand(0.3)
                },
            ));
            tensors.push(w(
                "ffn_down_exps.weight",
                vec![N_FF_EXP, ne, N_EXPERT],
                if quant {
                    Fill::Quant(DType::Q8_0)
                } else {
                    Fill::Rand(0.2)
                },
            ));
        }
    }
    SyntheticModel { meta, tensors }
}

fn load_with_kv(tmp: &TempGguf, kv: &str) -> anyhow::Result<infr_llama::SeamModel> {
    let mut cfg = infr_testkit::env_device_config();
    let dt = infr_core::budget::parse_kv_dtype(kv).expect("a KV format name");
    cfg.kv.type_k = Some(dt);
    cfg.kv.type_v = Some(dt);
    cfg.kv.type_k_specified = true;
    cfg.kv.type_v_specified = true;
    infr_llama::SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(cfg))
}

fn cpu_logits(tag: &str, model: &SyntheticModel, prompt: &[u32]) -> Vec<f32> {
    let tmp = TempGguf::write(tag, model);
    load_with_kv(&tmp, ORACLE_KV)
        .expect("synthetic model load")
        .prefill_logits_cpu(prompt)
        .expect("cpu prefill")
}

fn with_constant(model: &SyntheticModel, name: &str, v: f32) -> SyntheticModel {
    let mut m = SyntheticModel {
        meta: model.meta.clone(),
        tensors: model.tensors.clone(),
    };
    let t = m
        .tensors
        .iter_mut()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("no tensor {name}"));
    t.fill = Fill::Exact(vec![v; t.shape.iter().product()]);
    m
}

fn read_oracle_fixture(rel_path: &str) -> (Vec<u32>, Vec<f32>) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel_path);
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut tokens = None;
    let mut logits = Vec::new();
    for line in text.lines() {
        if let Some(ids) = line.strip_prefix("# tokens:") {
            tokens = Some(
                ids.split_whitespace()
                    .map(|t| t.parse().expect("a token id"))
                    .collect(),
            );
        } else if !line.starts_with('#') && !line.trim().is_empty() {
            logits.push(line.trim().parse().expect("a logit"));
        }
    }
    (tokens.expect("the fixture names its token ids"), logits)
}

#[test]
fn synthetic_lfm2_and_lfm2moe_parse_and_refuse_metal_and_ep_backends() {
    let lfm2_swa = TempGguf::write("lfm2-swa-refuse", &lfm2_model(NE, true, true, false));
    let lfm2 = load_with_kv(&lfm2_swa, ORACLE_KV).expect("lfm2 loads");
    let c = lfm2.config();
    assert!(c.lfm2 && c.qk_norm && !c.lfm3 && !c.sandwich_norm && !c.rope_freq_factors);
    assert_eq!(c.swa_window, WINDOW);
    assert_eq!(c.swa_rope_theta, ROPE_THETA);
    assert!(c.is_shortconv_layer(0) && !c.is_swa_layer(0));
    assert!(!c.is_shortconv_layer(1) && c.is_swa_layer(1));
    assert!(c.is_shortconv_layer(2) && !c.is_swa_layer(2));
    assert!(!c.is_shortconv_layer(3) && c.is_swa_layer(3));

    for be in ["cpu", "vulkan", "metal"] {
        assert!(
            infr_llama::seam::refuse_unimplemented_arch_on(c, be).is_ok(),
            "lfm2 should allow {be}"
        );
    }
    let ep_err = lfm2
        .generate_ep_ids(&[0], SHORT_PROMPT, 1, |_| {})
        .expect_err("EP must refuse lfm2")
        .to_string();
    assert!(
        ep_err.contains("lfm2") && ep_err.contains("not yet implemented"),
        "unexpected EP refusal: {ep_err}"
    );

    let lfm2moe_tmp = TempGguf::write("lfm2moe-refuse", &lfm2moe_model(NE, 1, false));
    let lfm2moe = load_with_kv(&lfm2moe_tmp, ORACLE_KV).expect("lfm2moe loads");
    let cm = lfm2moe.config();
    assert!(cm.lfm2 && cm.moe.is_some() && cm.swa_window == 0);
    assert_eq!(cm.n_layer_dense_lead, DENSE_LEAD);
    assert!(!cm.is_moe_layer(0) && cm.is_moe_layer(1));
    for be in ["cpu", "vulkan", "metal"] {
        assert!(
            infr_llama::seam::refuse_unimplemented_arch_on(cm, be).is_ok(),
            "lfm2moe should allow {be}"
        );
    }
    let ep_moe_err = lfm2moe
        .generate_ep_ids(&[0], SHORT_PROMPT, 1, |_| {})
        .expect_err("EP must refuse lfm2moe")
        .to_string();
    assert!(
        ep_moe_err.contains("lfm2moe") && ep_moe_err.contains("not yet implemented"),
        "unexpected EP refusal: {ep_moe_err}"
    );
}

fn with_q8_0_weights(mut model: SyntheticModel) -> SyntheticModel {
    for t in &mut model.tensors {
        if matches!(t.fill, Fill::Quant(_)) {
            t.fill = Fill::Quant(DType::Q8_0);
        }
    }
    model
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn synthetic_lfm2_and_lfm2moe_vulkan_matches_cpu() {
    if infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()).is_none() {
        return;
    }
    let prof_ops = infr_testkit::env_config().prof.ops;
    if prof_ops {
        infr_prof_rt::arm_device_report();
    }
    let decode_tokens: [u32; 4] = [9, 17, 25, 33];
    for (tag, model, bound, is_quant) in [
        (
            "lfm2-full-f32-vk",
            lfm2_model(NE, false, false, false),
            5.0e-3f32,
            false,
        ),
        (
            "lfm2-swa-f32-vk",
            lfm2_model(NE, true, true, false),
            5.0e-3f32,
            false,
        ),
        (
            "lfm2-swa-q8-vk",
            with_q8_0_weights(lfm2_model(NE, true, true, true)),
            6.0e-2f32,
            true,
        ),
        (
            "lfm2moe-softmax-f32-vk",
            lfm2moe_model(NE, 1, false),
            5.0e-3f32,
            false,
        ),
        (
            "lfm2moe-softmax-q8-vk",
            with_q8_0_weights(lfm2moe_model(NE, 1, true)),
            6.0e-2f32,
            true,
        ),
        (
            "lfm2moe-sigmoid-q8-vk",
            with_q8_0_weights(lfm2moe_model(NE, 2, true)),
            6.0e-2f32,
            true,
        ),
    ] {
        let tmp = TempGguf::write(tag, &model);
        let loaded = load_with_kv(&tmp, "f16").expect("lfm2/lfm2moe Vulkan load");
        if !is_quant {
            for prompt in PROMPTS {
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
        for (chunk_label, ubatch) in [("unchunked", None), ("ub3", Some(3usize))] {
            let vk_f = loaded
                .forced_logits(
                    infr_llama::seam::ForcedOn::Vulkan,
                    |c| {
                        c.prof.ops = prof_ops;
                        if let Some(ub) = ubatch {
                            c.device.ubatch = Some(ub);
                            c.device.ubatch_specified = true;
                        }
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
                "{tag} ({chunk_label}) prefill+{}-decode: max |logit diff| {err:e} (max |logit| {mag:e}, rel {rel:e})",
                decode_tokens.len()
            );
            if is_quant {
                assert!(
                    rel < bound,
                    "{tag} ({chunk_label}) prefill+{}-decode rel diff on Vulkan: {rel:e} (bound {bound:e})",
                    decode_tokens.len()
                );
            } else {
                assert!(
                    err < bound,
                    "{tag} ({chunk_label}) prefill+{}-decode diverges on Vulkan: {err:e} (bound {bound:e})",
                    decode_tokens.len()
                );
            }
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
fn synthetic_lfm2_metal_matches_cpu() {
    if infr_metal::MetalBackend::new().is_err() {
        infr_testkit::note_skip(&"no Metal GPU available");
        return;
    }
    let decode_tokens: [u32; 4] = [9, 17, 25, 33];
    for (tag, model, bound, is_quant) in [
        (
            "lfm2-full-f32-mtl",
            lfm2_model(NE, false, false, false),
            5.0e-3f32,
            false,
        ),
        (
            "lfm2-swa-f32-mtl",
            lfm2_model(NE, true, true, false),
            5.0e-3f32,
            false,
        ),
        (
            "lfm2-swa-q8-mtl",
            with_q8_0_weights(lfm2_model(NE, true, true, true)),
            6.0e-2f32,
            true,
        ),
    ] {
        let tmp = TempGguf::write(tag, &model);
        let loaded = load_with_kv(&tmp, "f16").expect("lfm2 Metal load");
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
        for (chunk_label, ubatch) in [("unchunked", None), ("ub3", Some(3usize))] {
            let mtl_f = loaded
                .forced_logits(
                    infr_llama::seam::ForcedOn::Metal,
                    |c| {
                        if let Some(ub) = ubatch {
                            c.device.ubatch = Some(ub);
                            c.device.ubatch_specified = true;
                        }
                    },
                    LONG_PROMPT,
                    decode_tokens.len(),
                    infr_llama::seam::PrefillHead::All,
                    cpu_f.routing.as_ref(),
                    |step, _| decode_tokens[step],
                )
                .expect("metal forced_logits");
            assert!(
                mtl_f.kernels.iter().any(|k| k.starts_with("linear")),
                "{tag} ({chunk_label}): expected Metal linear kernel, got {:?}",
                mtl_f.kernels
            );
            assert!(
                mtl_f
                    .kernels
                    .iter()
                    .any(|k| k.starts_with("attn") || k.starts_with("attention_")),
                "{tag} ({chunk_label}): expected Metal attention kernel, got {:?}",
                mtl_f.kernels
            );
            assert!(
                mtl_f.kernels.iter().any(|k| k.starts_with("qknormrope")),
                "{tag} ({chunk_label}): expected Metal QkNormRope kernel, got {:?}",
                mtl_f.kernels
            );
            assert!(
                mtl_f.kernels.iter().any(|k| k.starts_with("shortconv_")),
                "{tag} ({chunk_label}): expected Metal ShortConv kernel, got {:?}",
                mtl_f.kernels
            );
            let err = max_abs_diff(&cpu_f.logits, &mtl_f.logits);
            let mag = cpu_f
                .logits
                .iter()
                .fold(0.0f32, |m, &v| m.max(v.abs()))
                .max(1.0);
            let rel = err / mag;
            println!(
                "{tag} ({chunk_label}) prefill+{}-decode: max |logit diff| {err:e} (max |logit| {mag:e}, rel {rel:e})",
                decode_tokens.len()
            );
            if is_quant {
                assert!(
                    rel < bound,
                    "{tag} ({chunk_label}) prefill+{}-decode rel diff on Metal: {rel:e} (bound {bound:e})",
                    decode_tokens.len()
                );
            } else {
                assert!(
                    err < bound,
                    "{tag} ({chunk_label}) prefill+{}-decode diverges on Metal: {err:e} (bound {bound:e})",
                    decode_tokens.len()
                );
            }
        }
    }
}

#[test]
fn synthetic_lfm2_cpu_logits_match_llama_cpp() {
    for (tag, model, fixtures) in [
        (
            "lfm2-full-oracle",
            lfm2_model(NE, false, false, false),
            LFM2_FULL_FIXTURES,
        ),
        (
            "lfm2-swa-oracle",
            lfm2_model(NE, true, true, false),
            LFM2_SWA_FIXTURES,
        ),
    ] {
        let tmp = TempGguf::write(tag, &model);
        let loaded = load_with_kv(&tmp, ORACLE_KV).expect("synthetic lfm2 load");
        for (prompt, fixture) in PROMPTS.into_iter().zip(fixtures) {
            let (tokens, want) = read_oracle_fixture(fixture);
            assert_eq!(tokens, prompt, "fixture prompt mismatch in {fixture}");
            assert_eq!(want.len(), VOCAB, "fixture vocab mismatch in {fixture}");
            let got = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
            let err = max_abs_diff(&want, &got);
            println!(
                "{tag} ({} tok) cpu-vs-llama.cpp max |logit diff| {err:e}",
                prompt.len()
            );
            assert!(
                err < ORACLE_MAX_ABS,
                "{tag} ({} tok) misses llama.cpp by {err}",
                prompt.len()
            );
        }
    }
}

#[test]
fn synthetic_lfm2moe_cpu_logits_match_llama_cpp() {
    let softmax_model = lfm2moe_model(NE, 1, false);
    let tmp = TempGguf::write("lfm2moe-softmax-oracle", &softmax_model);
    let loaded = load_with_kv(&tmp, ORACLE_KV).expect("synthetic lfm2moe softmax load");
    for (prompt, fixture) in PROMPTS.into_iter().zip(LFM2MOE_SOFTMAX_FIXTURES) {
        let (tokens, want) = read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "fixture prompt mismatch in {fixture}");
        assert_eq!(want.len(), VOCAB, "fixture vocab mismatch in {fixture}");
        let got = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
        let err = max_abs_diff(&want, &got);
        println!(
            "lfm2moe-softmax ({} tok) cpu-vs-llama.cpp max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "lfm2moe softmax ({} tok) misses llama.cpp by {err}",
            prompt.len()
        );
    }

    let sigmoid_model = lfm2moe_model(NE, 2, false);
    let (tokens, want) = read_oracle_fixture(LFM2MOE_SIGMOID_FIXTURE);
    assert_eq!(tokens, LONG_PROMPT);
    let got = cpu_logits("lfm2moe-sigmoid-oracle", &sigmoid_model, LONG_PROMPT);
    let err = max_abs_diff(&want, &got);
    println!(
        "lfm2moe-sigmoid ({} tok) cpu-vs-llama.cpp max |logit diff| {err:e}",
        LONG_PROMPT.len()
    );
    assert!(
        err < ORACLE_MAX_ABS,
        "lfm2moe sigmoid misses llama.cpp by {err}"
    );
}

#[test]
fn synthetic_lfm2_and_lfm2moe_ablations_move_logits() {
    let swa_base = lfm2_model(NE, true, true, false);
    let swa_logits = cpu_logits("lfm2-ablate-base", &swa_base, LONG_PROMPT);
    assert!(swa_logits.iter().all(|v| v.is_finite()));

    for (what, ablated) in [
        (
            "shortconv.conv",
            with_constant(&swa_base, "blk.0.shortconv.conv.weight", 0.0),
        ),
        (
            "shortconv.in_proj",
            with_constant(&swa_base, "blk.2.shortconv.in_proj.weight", 0.0),
        ),
        (
            "attn_q_norm",
            with_constant(&swa_base, "blk.1.attn_q_norm.weight", 1.0),
        ),
        (
            "attn_k_norm",
            with_constant(&swa_base, "blk.3.attn_k_norm.weight", 1.0),
        ),
        (
            "token_embd_norm",
            with_constant(&swa_base, "token_embd_norm.weight", 1.0),
        ),
        ("sliding_window=0 vs 4", lfm2_model(NE, false, true, false)),
    ] {
        let moved = max_abs_diff(
            &swa_logits,
            &cpu_logits(&format!("lfm2-ablate-{what}"), &ablated, LONG_PROMPT),
        );
        println!("lfm2 ablation ({what}): max|Δ| {moved:e}");
        assert!(
            moved > MOVE_MIN_ABS,
            "lfm2 ablation {what} moved logits by only {moved}"
        );
    }

    let moe_base = lfm2moe_model(NE, 1, false);
    let moe_logits = cpu_logits("lfm2moe-ablate-base", &moe_base, LONG_PROMPT);
    assert!(moe_logits.iter().all(|v| v.is_finite()));

    for (what, ablated) in [
        (
            "dense-lead shortconv.conv",
            with_constant(&moe_base, "blk.0.shortconv.conv.weight", 0.0),
        ),
        (
            "moe shortconv.conv",
            with_constant(&moe_base, "blk.2.shortconv.conv.weight", 0.0),
        ),
        (
            "router weights",
            with_constant(&moe_base, "blk.1.ffn_gate_inp.weight", 0.0),
        ),
        (
            "exp_probs_b.bias",
            with_constant(&moe_base, "blk.1.exp_probs_b.bias", 0.0),
        ),
        (
            "moe experts",
            with_constant(&moe_base, "blk.3.ffn_down_exps.weight", 0.0),
        ),
        ("sigmoid vs softmax gating", lfm2moe_model(NE, 2, false)),
    ] {
        let moved = max_abs_diff(
            &moe_logits,
            &cpu_logits(&format!("lfm2moe-ablate-{what}"), &ablated, LONG_PROMPT),
        );
        println!("lfm2moe ablation ({what}): max|Δ| {moved:e}");
        assert!(
            moved > MOVE_MIN_ABS,
            "lfm2moe ablation {what} moved logits by only {moved}"
        );
    }
}

#[test]
fn synthetic_lfm2_and_lfm2moe_cpu_rows_give_the_same_bits_in_any_chunks() {
    for (label, mut model) in [
        ("synthetic lfm2 full", lfm2_model(NE, false, false, false)),
        ("synthetic lfm2 swa", lfm2_model(NE, true, true, false)),
        (
            "synthetic lfm2 swa quantized",
            lfm2_model(256, true, true, true),
        ),
        (
            "synthetic lfm2moe softmax quantized",
            lfm2moe_model(256, 1, true),
        ),
        (
            "synthetic lfm2moe sigmoid quantized",
            lfm2moe_model(256, 2, true),
        ),
    ] {
        // Prevent a random argmax from matching eos_token_id before all 4 decode steps finish.
        for (k, v) in &mut model.meta {
            if k == "tokenizer.ggml.eos_token_id" {
                *v = Meta::U32(VOCAB as u32);
            }
        }
        let tmp = TempGguf::write(label, &model);
        let load = |cfg| {
            infr_llama::SeamModel::load_with(tmp.path(), None, cfg).expect("synthetic model load")
        };
        row_identity::assert_row_count_identity(
            label,
            &load,
            &infr_llama::EngineConfig::default(),
            LONG_PROMPT,
            4,
            &[64, 5, 3, 1],
        );
    }
}

#[test]
#[ignore = "recomputes the llama.cpp fixtures: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn synthetic_lfm2_regenerate_llama_cpp_fixtures() {
    let Ok(exe) = std::env::var("INFR_LLAMA_DEBUG") else {
        infr_testkit::note_skip(&"INFR_LLAMA_DEBUG not set");
        return;
    };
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

    let mut cases: Vec<(&str, &str, SyntheticModel, &[u32], &str)> = Vec::new();
    for (prompt, fixture) in PROMPTS.into_iter().zip(LFM2_FULL_FIXTURES) {
        cases.push((
            "lfm2-full-regen",
            "lfm2 (full)",
            lfm2_model(NE, false, false, false),
            prompt,
            fixture,
        ));
    }
    for (prompt, fixture) in PROMPTS.into_iter().zip(LFM2_SWA_FIXTURES) {
        cases.push((
            "lfm2-swa-regen",
            "lfm2 (swa)",
            lfm2_model(NE, true, true, false),
            prompt,
            fixture,
        ));
    }
    for (prompt, fixture) in PROMPTS.into_iter().zip(LFM2MOE_SOFTMAX_FIXTURES) {
        cases.push((
            "lfm2moe-sm-regen",
            "lfm2moe (softmax)",
            lfm2moe_model(NE, 1, false),
            prompt,
            fixture,
        ));
    }
    cases.push((
        "lfm2moe-sig-regen",
        "lfm2moe (sigmoid)",
        lfm2moe_model(NE, 2, false),
        LONG_PROMPT,
        LFM2MOE_SIGMOID_FIXTURE,
    ));

    for (tag, label, model, prompt, fixture) in cases {
        let tmp = TempGguf::write(tag, &model);
        let text: String = prompt.iter().map(|&i| token_text(i)).collect();
        let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &text, &args);
        assert_eq!(tokens, prompt, "llama.cpp read the prompt as other ids");
        assert_eq!(logits.len(), VOCAB);
        let ours = cpu_logits(&format!("{tag}-cpu"), &model, prompt);
        let mut out = format!(
            "# llama.cpp logits for the synthetic {label} of synthetic_lfm2.rs at\n\
             # the last position of its prompt, one per vocabulary id.\n\
             # llama.cpp {version}, on the CPU (`--device none`).\n\
             # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
             #   -p infr-llama --test synthetic_lfm2 -- --ignored \\\n\
             #   synthetic_lfm2_regenerate_llama_cpp_fixtures\n\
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
