//! Synthetic-GGUF harness for `cohere2` and `cohere2moe`: parallel attention + SwiGLU FFN
//! sharing `attn_norm`, mean-centered `Op::LayerNorm` (and `cohere2moe`'s RMSNorm mode when
//! `attention.layer_norm_rms_epsilon` is non-zero), SWA + NoPE patterns (`dense_first = false` on
//! `cohere2`, `dense_first = true` + RoPE-on-dense-prefix on `cohere2moe`), `logit_scale`
//! multiplication on output logits, dense leading blocks + routed MoE + `0.5 * (moe + shexp)`
//! shared-expert averaging, skipped trailing NextN blocks, chunked prefill bit-identity, and
//! explicit refusals on non-CPU backends.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_cohere2 --locked
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_cohere2 -- --ignored \
//!     synthetic_cohere2_regenerate_llama_cpp_fixtures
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
const WINDOW: usize = 4;
const ROPE_THETA: f32 = 1.0e4;
const NORM_EPS: f32 = 1.0e-5;
const RMS_EPS: f32 = 1.0e-6;

const DENSE_LEAD: usize = 1;
const N_EXPERT: usize = 4;
const N_USED: usize = 2;
const N_FF_EXP: usize = 32;
const N_FF_SHEXP: usize = 64;

const SHORT_PROMPT: &[u32] = &[3];
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61, 14, 33, 20, 47, 9];
const PROMPTS: [&[u32]; 2] = [SHORT_PROMPT, LONG_PROMPT];

const COHERE2_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_cohere2_short_llama_cpp.txt",
    "tests/fixtures/synthetic_cohere2_llama_cpp.txt",
];
const COHERE2MOE_LN_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_cohere2moe_ln_short_llama_cpp.txt",
    "tests/fixtures/synthetic_cohere2moe_ln_llama_cpp.txt",
];
const COHERE2MOE_RMS_FIXTURE: &str = "tests/fixtures/synthetic_cohere2moe_rms_llama_cpp.txt";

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

fn push_attn_tensors(tensors: &mut Vec<TensorSpec>, l: usize, ne: usize, quant: bool) {
    let w = |name: &str, shape: Vec<usize>, fill: Fill| {
        TensorSpec::new(format!("blk.{l}.{name}"), shape, fill)
    };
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
        "attn_output.weight",
        vec![N_HEAD * HD, ne],
        if quant {
            Fill::Quant(DType::Q8_0)
        } else {
            Fill::Rand(0.2)
        },
    ));
}

#[derive(Clone, Copy)]
struct Cohere2Opts {
    ne: usize,
    window: usize,
    swa_pattern: u32,
    logit_scale: f32,
    quant: bool,
}

impl Default for Cohere2Opts {
    fn default() -> Self {
        Self {
            ne: NE,
            window: WINDOW,
            swa_pattern: 4,
            logit_scale: 0.25,
            quant: false,
        }
    }
}

fn cohere2_model(opts: Cohere2Opts) -> SyntheticModel {
    let ne = opts.ne;
    // `cohere2.cpp` sizes `attn_q` and `attn_output` by `n_embd`, so `N_HEAD * HD == ne` for the
    // standard 64-wide fixture; for quantized 256-wide row-identity checks keep `N_HEAD * HD == ne`.
    let hd = ne / N_HEAD;
    let k = |key: &str| format!("cohere2.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = vec![
        ("general.architecture".into(), Meta::Str("cohere2".into())),
        u("block_count", N_LAYER),
        u("context_length", 64),
        u("embedding_length", ne),
        u("feed_forward_length", NFF),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", N_KV),
        u("attention.key_length", hd),
        u("attention.value_length", hd),
        u("rope.dimension_count", hd),
        (k("rope.freq_base"), Meta::F32(ROPE_THETA)),
        (k("attention.layer_norm_epsilon"), Meta::F32(NORM_EPS)),
        u("attention.sliding_window", opts.window),
        (
            k("attention.sliding_window_pattern"),
            Meta::U32(opts.swa_pattern),
        ),
        (k("logit_scale"), Meta::F32(opts.logit_scale)),
    ];
    meta.extend(common_tokenizer_meta());

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![ne, VOCAB], Fill::Rand(0.5)),
        TensorSpec::new(
            "output_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, 13)),
        ),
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
            "attn_q.weight",
            vec![ne, N_HEAD * hd],
            if opts.quant {
                Fill::Quant(DType::Q8_0)
            } else {
                Fill::Rand(0.3)
            },
        ));
        tensors.push(w(
            "attn_k.weight",
            vec![ne, N_KV * hd],
            if opts.quant {
                Fill::Quant(DType::Q8_0)
            } else {
                Fill::Rand(0.3)
            },
        ));
        tensors.push(w(
            "attn_v.weight",
            vec![ne, N_KV * hd],
            if opts.quant {
                Fill::Quant(DType::Q8_0)
            } else {
                Fill::Rand(0.3)
            },
        ));
        tensors.push(w(
            "attn_output.weight",
            vec![N_HEAD * hd, ne],
            if opts.quant {
                Fill::Quant(DType::Q8_0)
            } else {
                Fill::Rand(0.2)
            },
        ));
        tensors.push(w(
            "ffn_gate.weight",
            vec![ne, NFF],
            if opts.quant {
                Fill::Quant(DType::Q4K)
            } else {
                Fill::Rand(0.2)
            },
        ));
        tensors.push(w(
            "ffn_up.weight",
            vec![ne, NFF],
            if opts.quant {
                Fill::Quant(DType::Q4K)
            } else {
                Fill::Rand(0.2)
            },
        ));
        tensors.push(w(
            "ffn_down.weight",
            vec![NFF, ne],
            if opts.quant {
                Fill::Quant(DType::Q5_0)
            } else {
                Fill::Rand(0.2)
            },
        ));
    }
    SyntheticModel { meta, tensors }
}

#[derive(Clone, Copy)]
struct Cohere2MoeOpts {
    ne: usize,
    use_rms_norm: bool,
    dense_lead: usize,
    swa_pattern: u32,
    gating_func: Option<u8>,
    weights_norm: bool,
    weights_scale: f32,
    with_shared_expert: bool,
    fused_exps: bool,
    untied_output: bool,
    logit_scale: f32,
    n_nextn: usize,
    quant: bool,
}

impl Default for Cohere2MoeOpts {
    fn default() -> Self {
        Self {
            ne: NE,
            use_rms_norm: false,
            dense_lead: DENSE_LEAD,
            swa_pattern: 2,
            gating_func: None,
            weights_norm: true,
            weights_scale: 1.5,
            with_shared_expert: true,
            fused_exps: false,
            untied_output: false,
            logit_scale: 0.375,
            n_nextn: 1,
            quant: false,
        }
    }
}

fn cohere2moe_model(opts: Cohere2MoeOpts) -> SyntheticModel {
    let ne = opts.ne;
    let n_all = N_LAYER + opts.n_nextn;
    let k = |key: &str| format!("cohere2moe.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = vec![
        (
            "general.architecture".into(),
            Meta::Str("cohere2moe".into()),
        ),
        u("block_count", n_all),
        u("context_length", 64),
        u("embedding_length", ne),
        u("feed_forward_length", NFF),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", N_KV),
        u("attention.key_length", HD),
        u("attention.value_length", HD),
        u("rope.dimension_count", HD),
        (k("rope.freq_base"), Meta::F32(ROPE_THETA)),
        u("attention.sliding_window", WINDOW),
        (
            k("attention.sliding_window_pattern"),
            Meta::U32(opts.swa_pattern),
        ),
        (k("logit_scale"), Meta::F32(opts.logit_scale)),
        u("leading_dense_block_count", opts.dense_lead),
        u("expert_count", N_EXPERT),
        u("expert_used_count", N_USED),
        u("expert_feed_forward_length", N_FF_EXP),
        (k("expert_weights_norm"), Meta::Bool(opts.weights_norm)),
        (k("expert_weights_scale"), Meta::F32(opts.weights_scale)),
    ];
    if opts.use_rms_norm {
        meta.push((k("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)));
    } else {
        meta.push((k("attention.layer_norm_epsilon"), Meta::F32(NORM_EPS)));
    }
    if let Some(gf) = opts.gating_func {
        meta.push((k("expert_gating_func"), Meta::U32(u32::from(gf))));
    }
    if opts.with_shared_expert {
        meta.push(u("expert_shared_count", 1));
        meta.push(u("expert_shared_feed_forward_length", N_FF_SHEXP));
    }
    if opts.n_nextn > 0 {
        meta.push(u("nextn_predict_layers", opts.n_nextn));
    }
    meta.extend(common_tokenizer_meta());

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![ne, VOCAB], Fill::Rand(0.5)),
        TensorSpec::new(
            "output_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, 17)),
        ),
    ];
    if opts.untied_output {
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
        push_attn_tensors(&mut tensors, l, ne, opts.quant);
        if l < opts.dense_lead {
            tensors.push(w(
                "ffn_gate.weight",
                vec![ne, NFF],
                if opts.quant {
                    Fill::Quant(DType::Q4K)
                } else {
                    Fill::Rand(0.25)
                },
            ));
            tensors.push(w(
                "ffn_up.weight",
                vec![ne, NFF],
                if opts.quant {
                    Fill::Quant(DType::Q4K)
                } else {
                    Fill::Rand(0.25)
                },
            ));
            tensors.push(w(
                "ffn_down.weight",
                vec![NFF, ne],
                if opts.quant {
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
            if opts.fused_exps {
                tensors.push(w(
                    "ffn_gate_up_exps.weight",
                    vec![ne, 2 * N_FF_EXP, N_EXPERT],
                    if opts.quant {
                        Fill::Quant(DType::Q8_0)
                    } else {
                        Fill::Rand(0.3)
                    },
                ));
            } else {
                tensors.push(w(
                    "ffn_gate_exps.weight",
                    vec![ne, N_FF_EXP, N_EXPERT],
                    if opts.quant {
                        Fill::Quant(DType::Q8_0)
                    } else {
                        Fill::Rand(0.3)
                    },
                ));
                tensors.push(w(
                    "ffn_up_exps.weight",
                    vec![ne, N_FF_EXP, N_EXPERT],
                    if opts.quant {
                        Fill::Quant(DType::Q8_0)
                    } else {
                        Fill::Rand(0.3)
                    },
                ));
            }
            tensors.push(w(
                "ffn_down_exps.weight",
                vec![N_FF_EXP, ne, N_EXPERT],
                if opts.quant {
                    Fill::Quant(DType::Q8_0)
                } else {
                    Fill::Rand(0.2)
                },
            ));
            if opts.with_shared_expert {
                tensors.push(w(
                    "ffn_gate_shexp.weight",
                    vec![ne, N_FF_SHEXP],
                    if opts.quant {
                        Fill::Quant(DType::Q4K)
                    } else {
                        Fill::Rand(0.25)
                    },
                ));
                tensors.push(w(
                    "ffn_up_shexp.weight",
                    vec![ne, N_FF_SHEXP],
                    if opts.quant {
                        Fill::Quant(DType::Q4K)
                    } else {
                        Fill::Rand(0.25)
                    },
                ));
                tensors.push(w(
                    "ffn_down_shexp.weight",
                    vec![N_FF_SHEXP, ne],
                    if opts.quant {
                        Fill::Quant(DType::Q5_0)
                    } else {
                        Fill::Rand(0.2)
                    },
                ));
            }
        }
    }
    // Trailing NextN/MTP block skipped in the main pass (`cohere2moe.cpp::load_arch_tensors`).
    for l in N_LAYER..n_all {
        let w = |name: &str, shape: Vec<usize>, fill: Fill| {
            TensorSpec::new(format!("blk.{l}.{name}"), shape, fill)
        };
        tensors.push(w("attn_norm.weight", vec![ne], Fill::Exact(vec![1.0; ne])));
        push_attn_tensors(&mut tensors, l, ne, false);
        tensors.push(w(
            "ffn_gate_inp.weight",
            vec![ne, N_EXPERT],
            Fill::Rand(0.1),
        ));
        if opts.fused_exps {
            tensors.push(w(
                "ffn_gate_up_exps.weight",
                vec![ne, 2 * N_FF_EXP, N_EXPERT],
                Fill::Rand(0.1),
            ));
        } else {
            tensors.push(w(
                "ffn_gate_exps.weight",
                vec![ne, N_FF_EXP, N_EXPERT],
                Fill::Rand(0.1),
            ));
            tensors.push(w(
                "ffn_up_exps.weight",
                vec![ne, N_FF_EXP, N_EXPERT],
                Fill::Rand(0.1),
            ));
        }
        tensors.push(w(
            "ffn_down_exps.weight",
            vec![N_FF_EXP, ne, N_EXPERT],
            Fill::Rand(0.1),
        ));
        if opts.with_shared_expert {
            tensors.push(w(
                "ffn_gate_shexp.weight",
                vec![ne, N_FF_SHEXP],
                Fill::Rand(0.1),
            ));
            tensors.push(w(
                "ffn_up_shexp.weight",
                vec![ne, N_FF_SHEXP],
                Fill::Rand(0.1),
            ));
            tensors.push(w(
                "ffn_down_shexp.weight",
                vec![N_FF_SHEXP, ne],
                Fill::Rand(0.1),
            ));
        }
        tensors.push(w("nextn.eh_proj.weight", vec![2 * ne, ne], Fill::Rand(0.1)));
        tensors.push(w(
            "nextn.enorm.weight",
            vec![ne],
            Fill::Exact(vec![1.0; ne]),
        ));
        tensors.push(w(
            "nextn.hnorm.weight",
            vec![ne],
            Fill::Exact(vec![1.0; ne]),
        ));
    }
    SyntheticModel { meta, tensors }
}

fn cohere2moe_rms_opts() -> Cohere2MoeOpts {
    Cohere2MoeOpts {
        use_rms_norm: true,
        dense_lead: 1,
        swa_pattern: 4,
        gating_func: Some(1),
        weights_norm: false,
        weights_scale: 0.0,
        with_shared_expert: false,
        fused_exps: true,
        untied_output: true,
        logit_scale: 1.75,
        n_nextn: 0,
        ..Default::default()
    }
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
fn synthetic_cohere2_and_cohere2moe_parse_and_refuse_metal_and_ep() {
    let c2_tmp = TempGguf::write("cohere2-refuse", &cohere2_model(Cohere2Opts::default()));
    let c2 = load_with_kv(&c2_tmp, ORACLE_KV).expect("cohere2 loads");
    let c = c2.config();
    assert!(c.cohere2 && c.layer_norm && !c.qk_norm && !c.permute_qk_neox);
    assert_eq!(c.swa_window, WINDOW);
    assert_eq!(c.swa_rope_theta, ROPE_THETA);
    assert_eq!(c.logit_scale, 0.25);
    assert!(c.is_swa_layer(0) && c.is_swa_layer(2) && !c.is_swa_layer(3));
    assert!(!c.is_nope_layer(0) && !c.is_nope_layer(2) && c.is_nope_layer(3));

    for be in ["cpu", "vulkan", "metal"] {
        assert!(
            infr_llama::seam::refuse_unimplemented_arch_on(c, be).is_ok(),
            "cohere2 should allow {be}"
        );
    }
    let ep_err = c2
        .generate_ep_ids(&[0], SHORT_PROMPT, 1, |_| {})
        .expect_err("EP must refuse cohere2")
        .to_string();
    assert!(
        ep_err.contains("cohere2") && ep_err.contains("not yet implemented"),
        "unexpected EP refusal: {ep_err}"
    );

    let c2m_tmp = TempGguf::write(
        "cohere2moe-refuse",
        &cohere2moe_model(Cohere2MoeOpts::default()),
    );
    let c2m = load_with_kv(&c2m_tmp, ORACLE_KV).expect("cohere2moe loads");
    let cm = c2m.config();
    assert!(cm.cohere2 && cm.layer_norm && cm.moe.is_some());
    assert_eq!(cm.n_layer_dense_lead, DENSE_LEAD);
    assert_eq!(cm.n_layer_nextn, 1);
    assert_eq!(cm.shexp_ff, N_FF_SHEXP);
    assert!(!cm.is_moe_layer(0) && cm.is_moe_layer(1) && cm.is_moe_layer(2));
    // Pattern 2 with dense_first = true: [F, T, F, T]; dense_lead = 1 keeps RoPE on layer 0,
    // leaving only layer 2 as NoPE.
    assert!(!cm.is_swa_layer(0) && cm.is_swa_layer(1) && !cm.is_swa_layer(2));
    assert!(!cm.is_nope_layer(0) && !cm.is_nope_layer(1) && cm.is_nope_layer(2));

    for be in ["cpu", "vulkan", "metal"] {
        assert!(
            infr_llama::seam::refuse_unimplemented_arch_on(cm, be).is_ok(),
            "cohere2moe should allow {be}"
        );
    }
    let ep_moe_err = c2m
        .generate_ep_ids(&[0], SHORT_PROMPT, 1, |_| {})
        .expect_err("EP must refuse cohere2moe")
        .to_string();
    assert!(
        ep_moe_err.contains("cohere2moe") && ep_moe_err.contains("not yet implemented"),
        "unexpected EP refusal: {ep_moe_err}"
    );
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn synthetic_cohere2_and_cohere2moe_vulkan_matches_cpu() {
    let Some(_) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let prof_ops = infr_testkit::env_config().prof.ops;
    if prof_ops {
        infr_prof_rt::arm_device_report();
    }
    let decode_tokens: [u32; 4] = [9, 17, 25, 33];
    for (tag, model, bound, is_quant) in [
        (
            "cohere2-f32-vk",
            cohere2_model(Cohere2Opts::default()),
            2.0e-3f32,
            false,
        ),
        (
            "cohere2moe-ln-f32-vk",
            cohere2moe_model(Cohere2MoeOpts::default()),
            2.0e-3f32,
            false,
        ),
        (
            "cohere2moe-rms-f32-vk",
            cohere2moe_model(cohere2moe_rms_opts()),
            3.0e-3f32,
            false,
        ),
        (
            "cohere2moe-ln-q8-vk",
            cohere2moe_model(Cohere2MoeOpts {
                ne: 256,
                quant: true,
                ..Default::default()
            }),
            5.0e-2f32,
            true,
        ),
        (
            "cohere2moe-rms-q8-vk",
            cohere2moe_model(Cohere2MoeOpts {
                ne: 256,
                quant: true,
                ..cohere2moe_rms_opts()
            }),
            5.0e-2f32,
            true,
        ),
        (
            "cohere2-q8-vk",
            cohere2_model(Cohere2Opts {
                ne: 256,
                quant: true,
                ..Default::default()
            }),
            5.0e-2f32,
            true,
        ),
    ] {
        let tmp = TempGguf::write(tag, &model);
        let loaded = load_with_kv(&tmp, "f16").expect("cohere2 Vulkan load");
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

#[cfg(target_os = "macos")]
#[test]
fn synthetic_cohere2_metal_matches_cpu() {
    if infr_metal::MetalBackend::new().is_err() {
        infr_testkit::note_skip(&"no Metal GPU available");
        return;
    }
    let decode_tokens: [u32; 4] = [9, 17, 25, 33];
    for (tag, model, bound, is_quant) in [
        (
            "cohere2-f32-mtl",
            cohere2_model(Cohere2Opts::default()),
            2.0e-3f32,
            false,
        ),
        (
            "cohere2-q8-mtl",
            cohere2_model(Cohere2Opts {
                ne: 256,
                quant: true,
                ..Default::default()
            }),
            5.0e-2f32,
            true,
        ),
    ] {
        let tmp = TempGguf::write(tag, &model);
        let loaded = load_with_kv(&tmp, "f16").expect("cohere2 Metal load");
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
            mtl_f.kernels.contains(&"layernorm_f32"),
            "{tag}: expected Metal LayerNorm kernel, got {:?}",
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
        let err = max_abs_diff(&cpu_f.logits, &mtl_f.logits);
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
                "{tag} prefill+{}-decode rel diff on Metal: {rel:e} (bound {bound:e})",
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
fn synthetic_cohere2_cpu_logits_match_llama_cpp() {
    let model = cohere2_model(Cohere2Opts::default());
    let tmp = TempGguf::write("cohere2-oracle", &model);
    let loaded = load_with_kv(&tmp, ORACLE_KV).expect("synthetic cohere2 load");
    for (prompt, fixture) in PROMPTS.into_iter().zip(COHERE2_FIXTURES) {
        let (tokens, want) = read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "fixture prompt mismatch in {fixture}");
        assert_eq!(want.len(), VOCAB, "fixture vocab mismatch in {fixture}");
        let got = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
        let err = max_abs_diff(&want, &got);
        println!(
            "cohere2 ({} tok) cpu-vs-llama.cpp max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "cohere2 ({} tok) misses llama.cpp by {err}",
            prompt.len()
        );
    }
}

#[test]
fn synthetic_cohere2moe_cpu_logits_match_llama_cpp() {
    let ln_model = cohere2moe_model(Cohere2MoeOpts::default());
    let tmp = TempGguf::write("cohere2moe-ln-oracle", &ln_model);
    let loaded = load_with_kv(&tmp, ORACLE_KV).expect("synthetic cohere2moe LN load");
    for (prompt, fixture) in PROMPTS.into_iter().zip(COHERE2MOE_LN_FIXTURES) {
        let (tokens, want) = read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "fixture prompt mismatch in {fixture}");
        assert_eq!(want.len(), VOCAB, "fixture vocab mismatch in {fixture}");
        let got = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
        let err = max_abs_diff(&want, &got);
        println!(
            "cohere2moe-ln ({} tok) cpu-vs-llama.cpp max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "cohere2moe LN ({} tok) misses llama.cpp by {err}",
            prompt.len()
        );
    }

    let rms_model = cohere2moe_model(cohere2moe_rms_opts());
    let (tokens, want) = read_oracle_fixture(COHERE2MOE_RMS_FIXTURE);
    assert_eq!(tokens, LONG_PROMPT);
    let got = cpu_logits("cohere2moe-rms-oracle", &rms_model, LONG_PROMPT);
    let err = max_abs_diff(&want, &got);
    println!(
        "cohere2moe-rms ({} tok) cpu-vs-llama.cpp max |logit diff| {err:e}",
        LONG_PROMPT.len()
    );
    assert!(
        err < ORACLE_MAX_ABS,
        "cohere2moe RMS misses llama.cpp by {err}"
    );
}

#[test]
fn synthetic_cohere2_and_cohere2moe_ablations_move_logits() {
    let c2_base = cohere2_model(Cohere2Opts::default());
    let c2_logits = cpu_logits("cohere2-ablate-base", &c2_base, LONG_PROMPT);
    assert!(c2_logits.iter().all(|v| v.is_finite()));

    for (what, ablated) in [
        (
            "sliding_window 4 vs 16",
            cohere2_model(Cohere2Opts {
                window: 16,
                ..Default::default()
            }),
        ),
        (
            "swa_pattern 4 vs all-NoPE 1",
            cohere2_model(Cohere2Opts {
                swa_pattern: 1,
                ..Default::default()
            }),
        ),
        (
            "logit_scale 0.25 vs 1.0",
            cohere2_model(Cohere2Opts {
                logit_scale: 1.0,
                ..Default::default()
            }),
        ),
        (
            "attn_norm",
            with_constant(&c2_base, "blk.0.attn_norm.weight", 1.0),
        ),
        (
            "parallel ffn_gate",
            with_constant(&c2_base, "blk.1.ffn_gate.weight", 0.0),
        ),
        (
            "parallel attn_output",
            with_constant(&c2_base, "blk.2.attn_output.weight", 0.0),
        ),
        (
            "output_norm",
            with_constant(&c2_base, "output_norm.weight", 1.0),
        ),
    ] {
        let moved = max_abs_diff(
            &c2_logits,
            &cpu_logits(&format!("cohere2-ablate-{what}"), &ablated, LONG_PROMPT),
        );
        println!("cohere2 ablation ({what}): max|Δ| {moved:e}");
        assert!(
            moved > MOVE_MIN_ABS,
            "cohere2 ablation {what} moved logits by only {moved}"
        );
    }

    let moe_base = cohere2moe_model(Cohere2MoeOpts::default());
    let moe_logits = cpu_logits("cohere2moe-ablate-base", &moe_base, LONG_PROMPT);
    assert!(moe_logits.iter().all(|v| v.is_finite()));

    for (what, ablated) in [
        (
            "LayerNorm vs RMSNorm",
            cohere2moe_model(Cohere2MoeOpts {
                use_rms_norm: true,
                ..Default::default()
            }),
        ),
        (
            "dense_lead RoPE (1 vs 0)",
            cohere2moe_model(Cohere2MoeOpts {
                dense_lead: 0,
                ..Default::default()
            }),
        ),
        (
            "logit_scale 0.375 vs 1.0",
            cohere2moe_model(Cohere2MoeOpts {
                logit_scale: 1.0,
                ..Default::default()
            }),
        ),
        (
            "router weights",
            with_constant(&moe_base, "blk.1.ffn_gate_inp.weight", 0.0),
        ),
        (
            "moe experts",
            with_constant(&moe_base, "blk.2.ffn_down_exps.weight", 0.0),
        ),
        (
            "shared expert (0.5*(moe+shexp))",
            with_constant(&moe_base, "blk.1.ffn_down_shexp.weight", 0.0),
        ),
        (
            "sigmoid vs softmax gating",
            cohere2moe_model(Cohere2MoeOpts {
                gating_func: Some(1),
                ..Default::default()
            }),
        ),
        (
            "expert_weights_norm",
            cohere2moe_model(Cohere2MoeOpts {
                weights_norm: false,
                ..Default::default()
            }),
        ),
        (
            "expert_weights_scale",
            cohere2moe_model(Cohere2MoeOpts {
                weights_scale: 0.0,
                ..Default::default()
            }),
        ),
    ] {
        let moved = max_abs_diff(
            &moe_logits,
            &cpu_logits(&format!("cohere2moe-ablate-{what}"), &ablated, LONG_PROMPT),
        );
        println!("cohere2moe ablation ({what}): max|Δ| {moved:e}");
        assert!(
            moved > MOVE_MIN_ABS,
            "cohere2moe ablation {what} moved logits by only {moved}"
        );
    }
}

#[test]
fn synthetic_cohere2_and_cohere2moe_cpu_rows_give_the_same_bits_in_any_chunks() {
    for (label, mut model) in [
        (
            "synthetic cohere2 f32",
            cohere2_model(Cohere2Opts::default()),
        ),
        (
            "synthetic cohere2 quantized",
            cohere2_model(Cohere2Opts {
                ne: 256,
                quant: true,
                ..Default::default()
            }),
        ),
        (
            "synthetic cohere2moe LN quantized",
            cohere2moe_model(Cohere2MoeOpts {
                ne: 256,
                quant: true,
                ..Default::default()
            }),
        ),
        (
            "synthetic cohere2moe RMS fused_exps quantized",
            cohere2moe_model(Cohere2MoeOpts {
                ne: 256,
                quant: true,
                ..cohere2moe_rms_opts()
            }),
        ),
    ] {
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
fn synthetic_cohere2_regenerate_llama_cpp_fixtures() {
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
    for (prompt, fixture) in PROMPTS.into_iter().zip(COHERE2_FIXTURES) {
        cases.push((
            "cohere2-regen",
            "cohere2",
            cohere2_model(Cohere2Opts::default()),
            prompt,
            fixture,
        ));
    }
    for (prompt, fixture) in PROMPTS.into_iter().zip(COHERE2MOE_LN_FIXTURES) {
        cases.push((
            "cohere2moe-ln-regen",
            "cohere2moe (LayerNorm + shared expert)",
            cohere2moe_model(Cohere2MoeOpts::default()),
            prompt,
            fixture,
        ));
    }
    cases.push((
        "cohere2moe-rms-regen",
        "cohere2moe (RMSNorm + fused gate_up_exps)",
        cohere2moe_model(cohere2moe_rms_opts()),
        LONG_PROMPT,
        COHERE2MOE_RMS_FIXTURE,
    ));

    for (tag, label, model, prompt, fixture) in cases {
        let tmp = TempGguf::write(tag, &model);
        let text: String = prompt.iter().map(|&i| token_text(i)).collect();
        let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &text, &args);
        assert_eq!(tokens, prompt, "llama.cpp read the prompt as other ids");
        assert_eq!(logits.len(), VOCAB);
        let ours = cpu_logits(&format!("{tag}-cpu"), &model, prompt);
        let mut out = format!(
            "# llama.cpp logits for the synthetic {label} of synthetic_cohere2.rs at\n\
             # the last position of its prompt, one per vocabulary id.\n\
             # llama.cpp {version}, on the CPU (`--device none`).\n\
             # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
             #   -p infr-llama --test synthetic_cohere2 -- --ignored \\\n\
             #   synthetic_cohere2_regenerate_llama_cpp_fixtures\n\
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
