//! Synthetic-GGUF harness for `minicpm5_moe` and `afmoe`: elementwise sigmoid attention
//! output gates (`attn_gate`), NEOX RoPE via row permutation (`minicpm5_moe`), `sqrt(n_embd)`
//! embedding scale + SWA/NoPE + pre-RoPE QK-norm + sandwich norms (`afmoe`), leading dense SiLU
//! blocks + routed MoE (`exp_probs_b.bias`, multi-function gating, `expert_weights_norm`,
//! `expert_weights_scale`) summed with an ungated shared SwiGLU expert, chunked prefill
//! bit-identity, and explicit refusals on non-CPU backends.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_minicpm5_afmoe --locked
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_minicpm5_afmoe -- --ignored \
//!     synthetic_minicpm5_afmoe_regenerate_llama_cpp_fixtures
//! ```

#[path = "support/llama_fixture.rs"]
mod llama_fixture;
#[path = "support/row_identity.rs"]
mod row_identity;

use infr_core::tensor::DType;
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
use infr_testkit::llama_cpp::{llama_cpp_version, llama_debug_logits, write_or_compare_fixture};
use llama_fixture::{max_abs_diff, read_oracle_fixture, token_text};
use std::fmt::Write as _;

const NE_MINICPM: usize = 80;
const NE_AFMOE: usize = 64;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const HD: usize = 16;
const NFF: usize = 96;
const VOCAB: usize = 64;
const ROPE_THETA: f32 = 1.0e4;
const RMS_EPS: f32 = 1.0e-6;

const N_EXPERT: usize = 4;
const N_USED: usize = 2;
const N_FF_EXP: usize = 32;

const SHORT_PROMPT: &[u32] = &[3];
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61, 14, 33, 20, 47, 9];
const PROMPTS: [&[u32]; 2] = [SHORT_PROMPT, LONG_PROMPT];

const MINICPM5_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_minicpm5_moe_short_llama_cpp.txt",
    "tests/fixtures/synthetic_minicpm5_moe_llama_cpp.txt",
];
const MINICPM5_SOFTMAX_FIXTURE: &str =
    "tests/fixtures/synthetic_minicpm5_moe_softmax_llama_cpp.txt";
const AFMOE_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_afmoe_short_llama_cpp.txt",
    "tests/fixtures/synthetic_afmoe_llama_cpp.txt",
];
const AFMOE_SOFTMAX_FIXTURE: &str = "tests/fixtures/synthetic_afmoe_softmax_llama_cpp.txt";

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

fn fill_weight(quant: bool, scale: f32) -> Fill {
    if quant {
        Fill::Quant(DType::Q8_0)
    } else {
        Fill::Rand(scale)
    }
}

#[derive(Clone, Copy)]
struct Minicpm5Opts {
    ne: usize,
    hd: usize,
    rope_dim: usize,
    dense_lead: usize,
    gating_func: Option<u32>,
    weights_norm: bool,
    weights_scale: f32,
    shared_count: usize,
    fused_qkv: bool,
    with_qkv_bias: bool,
    tied_output: bool,
    quant: bool,
}

impl Default for Minicpm5Opts {
    fn default() -> Self {
        Self {
            ne: NE_MINICPM,
            hd: HD,
            rope_dim: HD,
            dense_lead: 1,
            gating_func: None,
            weights_norm: true,
            weights_scale: 0.75,
            shared_count: 2,
            fused_qkv: false,
            with_qkv_bias: false,
            tied_output: true,
            quant: false,
        }
    }
}

fn minicpm5_softmax_opts() -> Minicpm5Opts {
    Minicpm5Opts {
        rope_dim: HD / 2,
        dense_lead: 0,
        gating_func: Some(1),
        weights_norm: false,
        weights_scale: 0.0,
        shared_count: 0,
        fused_qkv: true,
        with_qkv_bias: true,
        tied_output: false,
        ..Default::default()
    }
}

fn minicpm5_moe_model(opts: Minicpm5Opts) -> SyntheticModel {
    let n_layer = 3usize;
    let ne = opts.ne;
    let hd = opts.hd;
    let qrow = N_HEAD * hd;
    let kvrow = N_KV * hd;
    let k = |key: &str| format!("minicpm5_moe.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = vec![
        (
            "general.architecture".into(),
            Meta::Str("minicpm5_moe".into()),
        ),
        u("block_count", n_layer),
        u("context_length", 64),
        u("embedding_length", ne),
        u("feed_forward_length", NFF),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", N_KV),
        u("attention.key_length", hd),
        u("attention.value_length", hd),
        u("rope.dimension_count", opts.rope_dim),
        (k("rope.freq_base"), Meta::F32(ROPE_THETA)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        u("leading_dense_block_count", opts.dense_lead),
        u("expert_count", N_EXPERT),
        u("expert_used_count", N_USED),
        u("expert_feed_forward_length", N_FF_EXP),
        u("expert_shared_count", opts.shared_count),
        (k("expert_weights_norm"), Meta::Bool(opts.weights_norm)),
        (k("expert_weights_scale"), Meta::F32(opts.weights_scale)),
    ];
    if let Some(gf) = opts.gating_func {
        meta.push((k("expert_gating_func"), Meta::U32(gf)));
    }
    meta.extend(common_tokenizer_meta());

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![ne, VOCAB], Fill::Rand(0.5)),
        TensorSpec::new(
            "output_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, 11)),
        ),
    ];
    if !opts.tied_output {
        tensors.push(TensorSpec::new(
            "output.weight",
            vec![ne, VOCAB],
            fill_weight(opts.quant, 0.25),
        ));
    }

    for l in 0..n_layer {
        let w = |name: &str, shape: Vec<usize>, fill: Fill| {
            TensorSpec::new(format!("blk.{l}.{name}"), shape, fill)
        };
        tensors.push(w(
            "attn_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, l * 3 + 1)),
        ));
        if opts.fused_qkv {
            tensors.push(w(
                "attn_qkv.weight",
                vec![ne, qrow + 2 * kvrow],
                fill_weight(opts.quant, 0.25),
            ));
        } else {
            tensors.push(w(
                "attn_q.weight",
                vec![ne, qrow],
                fill_weight(opts.quant, 0.25),
            ));
            tensors.push(w(
                "attn_k.weight",
                vec![ne, kvrow],
                fill_weight(opts.quant, 0.25),
            ));
            tensors.push(w(
                "attn_v.weight",
                vec![ne, kvrow],
                fill_weight(opts.quant, 0.25),
            ));
        }
        if opts.with_qkv_bias {
            tensors.push(w("attn_q.bias", vec![qrow], Fill::Rand(0.08)));
            tensors.push(w("attn_k.bias", vec![kvrow], Fill::Rand(0.08)));
            tensors.push(w("attn_v.bias", vec![kvrow], Fill::Rand(0.08)));
        }
        tensors.push(w(
            "attn_output.weight",
            vec![qrow, ne],
            fill_weight(opts.quant, 0.2),
        ));
        tensors.push(w(
            "attn_gate.weight",
            vec![ne, qrow],
            fill_weight(opts.quant, 0.3),
        ));
        tensors.push(w(
            "ffn_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, l * 3 + 5)),
        ));

        if l < opts.dense_lead {
            tensors.push(w(
                "ffn_gate.weight",
                vec![ne, NFF],
                fill_weight(opts.quant, 0.2),
            ));
            tensors.push(w(
                "ffn_up.weight",
                vec![ne, NFF],
                fill_weight(opts.quant, 0.2),
            ));
            tensors.push(w(
                "ffn_down.weight",
                vec![NFF, ne],
                fill_weight(opts.quant, 0.2),
            ));
        } else {
            tensors.push(w(
                "ffn_gate_inp.weight",
                vec![ne, N_EXPERT],
                Fill::Rand(0.35),
            ));
            tensors.push(w(
                "exp_probs_b.bias",
                vec![N_EXPERT],
                Fill::Exact(vec![0.15, -0.1, 0.25, -0.2]),
            ));
            tensors.push(w(
                "ffn_gate_exps.weight",
                vec![ne, N_FF_EXP, N_EXPERT],
                fill_weight(opts.quant, 0.2),
            ));
            tensors.push(w(
                "ffn_up_exps.weight",
                vec![ne, N_FF_EXP, N_EXPERT],
                fill_weight(opts.quant, 0.2),
            ));
            tensors.push(w(
                "ffn_down_exps.weight",
                vec![N_FF_EXP, ne, N_EXPERT],
                fill_weight(opts.quant, 0.2),
            ));
            if opts.shared_count > 0 {
                let sff = N_FF_EXP * opts.shared_count;
                tensors.push(w(
                    "ffn_gate_shexp.weight",
                    vec![ne, sff],
                    fill_weight(opts.quant, 0.2),
                ));
                tensors.push(w(
                    "ffn_up_shexp.weight",
                    vec![ne, sff],
                    fill_weight(opts.quant, 0.2),
                ));
                tensors.push(w(
                    "ffn_down_shexp.weight",
                    vec![sff, ne],
                    fill_weight(opts.quant, 0.2),
                ));
            }
        }
    }
    SyntheticModel { meta, tensors }
}

#[derive(Clone, Copy)]
struct AfmoeOpts {
    ne: usize,
    hd: usize,
    rope_dim: usize,
    dense_lead: Option<usize>,
    swa: Option<usize>,
    swa_base: Option<f32>,
    gating_func: Option<u32>,
    weights_norm: bool,
    weights_scale: f32,
    shared_count: usize,
    fused_qkv: bool,
    with_qkv_bias: bool,
    tied_output: bool,
    quant: bool,
}

impl Default for AfmoeOpts {
    fn default() -> Self {
        Self {
            ne: NE_AFMOE,
            hd: HD,
            rope_dim: HD,
            dense_lead: Some(1),
            swa: Some(6),
            swa_base: Some(1.0e4),
            gating_func: None,
            weights_norm: true,
            weights_scale: 1.25,
            shared_count: 2,
            fused_qkv: false,
            with_qkv_bias: false,
            tied_output: true,
            quant: false,
        }
    }
}

fn afmoe_softmax_opts() -> AfmoeOpts {
    AfmoeOpts {
        dense_lead: None,
        swa: Some(4),
        swa_base: None,
        gating_func: Some(1),
        weights_norm: false,
        weights_scale: 0.0,
        shared_count: 0,
        fused_qkv: true,
        with_qkv_bias: true,
        tied_output: false,
        ..Default::default()
    }
}

fn afmoe_model(opts: AfmoeOpts) -> SyntheticModel {
    // 4 layers exercises both SWA layers (0, 1, 2) and the full + NoPE layer (3).
    let n_layer = 4usize;
    let ne = opts.ne;
    let hd = opts.hd;
    let qrow = N_HEAD * hd;
    let kvrow = N_KV * hd;
    let k = |key: &str| format!("afmoe.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = vec![
        ("general.architecture".into(), Meta::Str("afmoe".into())),
        u("block_count", n_layer),
        u("context_length", 64),
        u("embedding_length", ne),
        u("feed_forward_length", NFF),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", N_KV),
        u("attention.key_length", hd),
        u("attention.value_length", hd),
        u("rope.dimension_count", opts.rope_dim),
        (k("rope.freq_base"), Meta::F32(1.0e5)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        u("expert_count", N_EXPERT),
        u("expert_used_count", N_USED),
        u("expert_feed_forward_length", N_FF_EXP),
        u("expert_shared_count", opts.shared_count),
        (k("expert_weights_norm"), Meta::Bool(opts.weights_norm)),
        (k("expert_weights_scale"), Meta::F32(opts.weights_scale)),
    ];
    if let Some(lead) = opts.dense_lead {
        meta.push(u("leading_dense_block_count", lead));
    }
    if let Some(w) = opts.swa {
        meta.push(u("attention.sliding_window", w));
    }
    if let Some(b) = opts.swa_base {
        meta.push((k("rope.freq_base_swa"), Meta::F32(b)));
    }
    if let Some(gf) = opts.gating_func {
        meta.push((k("expert_gating_func"), Meta::U32(gf)));
    }
    meta.extend(common_tokenizer_meta());

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![ne, VOCAB], Fill::Rand(0.15)),
        TensorSpec::new(
            "output_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, 9)),
        ),
    ];
    if !opts.tied_output {
        tensors.push(TensorSpec::new(
            "output.weight",
            vec![ne, VOCAB],
            fill_weight(opts.quant, 0.25),
        ));
    }

    let lead = opts.dense_lead.unwrap_or(0);
    for l in 0..n_layer {
        let w = |name: &str, shape: Vec<usize>, fill: Fill| {
            TensorSpec::new(format!("blk.{l}.{name}"), shape, fill)
        };
        tensors.push(w(
            "attn_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, l * 3 + 2)),
        ));
        tensors.push(w(
            "post_attention_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, l * 3 + 4)),
        ));
        if opts.fused_qkv {
            tensors.push(w(
                "attn_qkv.weight",
                vec![ne, qrow + 2 * kvrow],
                fill_weight(opts.quant, 0.22),
            ));
        } else {
            tensors.push(w(
                "attn_q.weight",
                vec![ne, qrow],
                fill_weight(opts.quant, 0.22),
            ));
            tensors.push(w(
                "attn_k.weight",
                vec![ne, kvrow],
                fill_weight(opts.quant, 0.22),
            ));
            tensors.push(w(
                "attn_v.weight",
                vec![ne, kvrow],
                fill_weight(opts.quant, 0.22),
            ));
        }
        if opts.with_qkv_bias {
            tensors.push(w("attn_q.bias", vec![qrow], Fill::Rand(0.08)));
            tensors.push(w("attn_k.bias", vec![kvrow], Fill::Rand(0.08)));
            tensors.push(w("attn_v.bias", vec![kvrow], Fill::Rand(0.08)));
        }
        tensors.push(w(
            "attn_output.weight",
            vec![qrow, ne],
            fill_weight(opts.quant, 0.2),
        ));
        tensors.push(w(
            "attn_q_norm.weight",
            vec![hd],
            Fill::Exact(varied_gain(hd, l * 5 + 1)),
        ));
        tensors.push(w(
            "attn_k_norm.weight",
            vec![hd],
            Fill::Exact(varied_gain(hd, l * 7 + 3)),
        ));
        tensors.push(w(
            "attn_gate.weight",
            vec![ne, qrow],
            fill_weight(opts.quant, 0.3),
        ));
        tensors.push(w(
            "ffn_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, l * 3 + 6)),
        ));
        tensors.push(w(
            "post_ffw_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, l * 3 + 8)),
        ));

        if l < lead {
            tensors.push(w(
                "ffn_gate.weight",
                vec![ne, NFF],
                fill_weight(opts.quant, 0.2),
            ));
            tensors.push(w(
                "ffn_up.weight",
                vec![ne, NFF],
                fill_weight(opts.quant, 0.2),
            ));
            tensors.push(w(
                "ffn_down.weight",
                vec![NFF, ne],
                fill_weight(opts.quant, 0.2),
            ));
        } else {
            tensors.push(w(
                "ffn_gate_inp.weight",
                vec![ne, N_EXPERT],
                Fill::Rand(0.35),
            ));
            tensors.push(w(
                "exp_probs_b.bias",
                vec![N_EXPERT],
                Fill::Exact(vec![-0.15, 0.2, -0.05, 0.1]),
            ));
            tensors.push(w(
                "ffn_gate_exps.weight",
                vec![ne, N_FF_EXP, N_EXPERT],
                fill_weight(opts.quant, 0.2),
            ));
            tensors.push(w(
                "ffn_up_exps.weight",
                vec![ne, N_FF_EXP, N_EXPERT],
                fill_weight(opts.quant, 0.2),
            ));
            tensors.push(w(
                "ffn_down_exps.weight",
                vec![N_FF_EXP, ne, N_EXPERT],
                fill_weight(opts.quant, 0.2),
            ));
            if opts.shared_count > 0 {
                let sff = N_FF_EXP * opts.shared_count;
                tensors.push(w(
                    "ffn_gate_shexp.weight",
                    vec![ne, sff],
                    fill_weight(opts.quant, 0.2),
                ));
                tensors.push(w(
                    "ffn_up_shexp.weight",
                    vec![ne, sff],
                    fill_weight(opts.quant, 0.2),
                ));
                tensors.push(w(
                    "ffn_down_shexp.weight",
                    vec![sff, ne],
                    fill_weight(opts.quant, 0.2),
                ));
            }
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

#[test]
fn synthetic_minicpm5_moe_and_afmoe_parse_and_refuse_metal_and_ep() {
    let mc_tmp = TempGguf::write(
        "minicpm5-refuse",
        &minicpm5_moe_model(Minicpm5Opts::default()),
    );
    let mc = load_with_kv(&mc_tmp, ORACLE_KV).expect("minicpm5_moe loads");
    let cm = mc.config();
    assert!(cm.minicpm5_moe && !cm.qk_norm && cm.permute_qk_neox && !cm.sandwich_norm);
    assert_eq!((cm.n_embd, cm.n_head, cm.n_kv, cm.head_dim), (80, 4, 2, 16));
    assert_eq!(cm.shexp_ff, N_FF_EXP * 2);

    let metal_mc_err = mc
        .forced_logits(
            infr_llama::seam::ForcedOn::Metal,
            |_| {},
            SHORT_PROMPT,
            0,
            infr_llama::seam::PrefillHead::All,
            None,
            |_, _| 0,
        )
        .expect_err("metal must refuse minicpm5_moe")
        .to_string();
    assert!(
        metal_mc_err.contains("arch=minicpm5_moe on the metal backend is not yet implemented")
            || metal_mc_err.contains("macOS only"),
        "unexpected metal refusal: {metal_mc_err}"
    );
    let ep_mc_err = mc
        .generate_ep_ids(&[0], SHORT_PROMPT, 1, |_| {})
        .expect_err("EP must refuse minicpm5_moe")
        .to_string();
    assert!(
        ep_mc_err.contains("minicpm5_moe") && ep_mc_err.contains("not yet implemented"),
        "unexpected EP refusal: {ep_mc_err}"
    );

    let af_tmp = TempGguf::write("afmoe-refuse", &afmoe_model(AfmoeOpts::default()));
    let af = load_with_kv(&af_tmp, ORACLE_KV).expect("afmoe loads");
    let ca = af.config();
    assert!(ca.afmoe && ca.qk_norm && !ca.permute_qk_neox && ca.sandwich_norm);
    assert_eq!(
        (ca.n_layer, ca.n_layer_dense_lead, ca.swa_window),
        (4, 1, 6)
    );
    assert!(ca.is_swa_layer(0) && ca.is_swa_layer(2) && !ca.is_swa_layer(3));
    assert!(!ca.is_nope_layer(2) && ca.is_nope_layer(3));
    assert!((ca.embed_scale() - (NE_AFMOE as f32).sqrt()).abs() < 1e-6);

    let metal_af_err = af
        .forced_logits(
            infr_llama::seam::ForcedOn::Metal,
            |_| {},
            SHORT_PROMPT,
            0,
            infr_llama::seam::PrefillHead::All,
            None,
            |_, _| 0,
        )
        .expect_err("metal must refuse afmoe")
        .to_string();
    assert!(
        metal_af_err.contains("arch=afmoe on the metal backend is not yet implemented")
            || metal_af_err.contains("macOS only"),
        "unexpected metal refusal: {metal_af_err}"
    );
    let ep_af_err = af
        .generate_ep_ids(&[0], SHORT_PROMPT, 1, |_| {})
        .expect_err("EP must refuse afmoe")
        .to_string();
    assert!(
        ep_af_err.contains("afmoe") && ep_af_err.contains("not yet implemented"),
        "unexpected EP refusal: {ep_af_err}"
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn synthetic_minicpm5_moe_and_afmoe_vulkan_matches_cpu() {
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
            "minicpm5-sigmoid-f32-vk",
            minicpm5_moe_model(Minicpm5Opts {
                ne: 96,
                ..Default::default()
            }),
            2.0e-3f32,
            false,
        ),
        (
            "minicpm5-softmax-f32-vk",
            minicpm5_moe_model(Minicpm5Opts {
                ne: 96,
                ..minicpm5_softmax_opts()
            }),
            2.0e-3f32,
            false,
        ),
        (
            "minicpm5-sigmoid-q8-vk",
            minicpm5_moe_model(Minicpm5Opts {
                ne: 256,
                hd: 64,
                rope_dim: 64,
                quant: true,
                ..Default::default()
            }),
            6.0e-2f32,
            true,
        ),
        (
            "afmoe-swa-f32-vk",
            afmoe_model(AfmoeOpts::default()),
            2.0e-3f32,
            false,
        ),
        (
            "afmoe-softmax-f32-vk",
            afmoe_model(afmoe_softmax_opts()),
            2.0e-3f32,
            false,
        ),
        (
            "afmoe-swa-q8-vk",
            afmoe_model(AfmoeOpts {
                ne: 256,
                hd: 64,
                rope_dim: 64,
                quant: true,
                ..Default::default()
            }),
            5.0e-3f32,
            true,
        ),
    ] {
        let tmp = TempGguf::write(tag, &model);
        let loaded = load_with_kv(&tmp, "f16").expect("minicpm5_moe/afmoe Vulkan load");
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

#[test]
fn synthetic_minicpm5_moe_cpu_logits_match_llama_cpp() {
    let model = minicpm5_moe_model(Minicpm5Opts::default());
    let tmp = TempGguf::write("minicpm5-oracle", &model);
    let loaded = load_with_kv(&tmp, ORACLE_KV).expect("synthetic minicpm5_moe load");
    for (prompt, fixture) in PROMPTS.into_iter().zip(MINICPM5_FIXTURES) {
        let (tokens, want) = read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "fixture prompt mismatch in {fixture}");
        assert_eq!(want.len(), VOCAB, "fixture vocab mismatch in {fixture}");
        let got = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
        let err = max_abs_diff(&want, &got);
        println!(
            "minicpm5_moe ({} tok) cpu-vs-llama.cpp max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "minicpm5_moe ({} tok) misses llama.cpp by {err}",
            prompt.len()
        );
    }

    let sm_model = minicpm5_moe_model(minicpm5_softmax_opts());
    let (tokens, want) = read_oracle_fixture(MINICPM5_SOFTMAX_FIXTURE);
    assert_eq!(tokens, LONG_PROMPT);
    let got = cpu_logits("minicpm5-softmax-oracle", &sm_model, LONG_PROMPT);
    let err = max_abs_diff(&want, &got);
    println!(
        "minicpm5_moe-softmax ({} tok) cpu-vs-llama.cpp max |logit diff| {err:e}",
        LONG_PROMPT.len()
    );
    assert!(
        err < ORACLE_MAX_ABS,
        "minicpm5_moe softmax misses llama.cpp by {err}"
    );
}

#[test]
fn synthetic_afmoe_cpu_logits_match_llama_cpp() {
    let model = afmoe_model(AfmoeOpts::default());
    let tmp = TempGguf::write("afmoe-oracle", &model);
    let loaded = load_with_kv(&tmp, ORACLE_KV).expect("synthetic afmoe load");
    for (prompt, fixture) in PROMPTS.into_iter().zip(AFMOE_FIXTURES) {
        let (tokens, want) = read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "fixture prompt mismatch in {fixture}");
        assert_eq!(want.len(), VOCAB, "fixture vocab mismatch in {fixture}");
        let got = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
        let err = max_abs_diff(&want, &got);
        println!(
            "afmoe ({} tok) cpu-vs-llama.cpp max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "afmoe ({} tok) misses llama.cpp by {err}",
            prompt.len()
        );
    }

    let sm_model = afmoe_model(afmoe_softmax_opts());
    let (tokens, want) = read_oracle_fixture(AFMOE_SOFTMAX_FIXTURE);
    assert_eq!(tokens, LONG_PROMPT);
    let got = cpu_logits("afmoe-softmax-oracle", &sm_model, LONG_PROMPT);
    let err = max_abs_diff(&want, &got);
    println!(
        "afmoe-softmax ({} tok) cpu-vs-llama.cpp max |logit diff| {err:e}",
        LONG_PROMPT.len()
    );
    assert!(
        err < ORACLE_MAX_ABS,
        "afmoe softmax misses llama.cpp by {err}"
    );
}

#[test]
fn synthetic_minicpm5_moe_and_afmoe_ablations_move_logits() {
    let mc_base = minicpm5_moe_model(Minicpm5Opts::default());
    let mc_logits = cpu_logits("minicpm5-ablate-base", &mc_base, LONG_PROMPT);
    assert!(mc_logits.iter().all(|v| v.is_finite()));

    for (what, ablated) in [
        (
            "attn_gate",
            with_constant(&mc_base, "blk.1.attn_gate.weight", 0.0),
        ),
        (
            "partial rope_dim (16 vs 8)",
            minicpm5_moe_model(Minicpm5Opts {
                rope_dim: HD / 2,
                ..Default::default()
            }),
        ),
        (
            "dense_lead ffn",
            with_constant(&mc_base, "blk.0.ffn_down.weight", 0.0),
        ),
        (
            "router weights",
            with_constant(&mc_base, "blk.1.ffn_gate_inp.weight", 0.0),
        ),
        (
            "exp_probs_b.bias",
            with_constant(&mc_base, "blk.1.exp_probs_b.bias", 0.0),
        ),
        (
            "moe experts",
            with_constant(&mc_base, "blk.2.ffn_down_exps.weight", 0.0),
        ),
        (
            "shared expert",
            with_constant(&mc_base, "blk.1.ffn_down_shexp.weight", 0.0),
        ),
        (
            "sigmoid vs softmax gating",
            minicpm5_moe_model(Minicpm5Opts {
                gating_func: Some(1),
                ..Default::default()
            }),
        ),
        (
            "expert_weights_norm",
            minicpm5_moe_model(Minicpm5Opts {
                weights_norm: false,
                ..Default::default()
            }),
        ),
        (
            "expert_weights_scale",
            minicpm5_moe_model(Minicpm5Opts {
                weights_scale: 1.0,
                ..Default::default()
            }),
        ),
    ] {
        let moved = max_abs_diff(
            &mc_logits,
            &cpu_logits(&format!("minicpm5-ablate-{what}"), &ablated, LONG_PROMPT),
        );
        println!("minicpm5_moe ablation ({what}): max|Δ| {moved:e}");
        assert!(
            moved > MOVE_MIN_ABS,
            "minicpm5_moe ablation {what} moved logits by only {moved}"
        );
    }

    let af_base = afmoe_model(AfmoeOpts::default());
    let af_logits = cpu_logits("afmoe-ablate-base", &af_base, LONG_PROMPT);
    assert!(af_logits.iter().all(|v| v.is_finite()));

    for (what, ablated) in [
        (
            "attn_gate (swa layer)",
            with_constant(&af_base, "blk.1.attn_gate.weight", 0.0),
        ),
        (
            "attn_gate (nope layer 3)",
            with_constant(&af_base, "blk.3.attn_gate.weight", 0.0),
        ),
        (
            "attn_q_norm (swa layer)",
            with_constant(&af_base, "blk.1.attn_q_norm.weight", 1.0),
        ),
        (
            "attn_k_norm (nope layer 3)",
            with_constant(&af_base, "blk.3.attn_k_norm.weight", 1.0),
        ),
        (
            "post_attention_norm",
            with_constant(&af_base, "blk.1.post_attention_norm.weight", 1.0),
        ),
        (
            "post_ffw_norm",
            with_constant(&af_base, "blk.2.post_ffw_norm.weight", 1.0),
        ),
        (
            "swa window (6 vs none)",
            afmoe_model(AfmoeOpts {
                swa: None,
                swa_base: None,
                ..Default::default()
            }),
        ),
        (
            "rope.freq_base_swa",
            afmoe_model(AfmoeOpts {
                swa_base: Some(1.0e5),
                ..Default::default()
            }),
        ),
        (
            "dense_lead ffn",
            with_constant(&af_base, "blk.0.ffn_down.weight", 0.0),
        ),
        (
            "router weights",
            with_constant(&af_base, "blk.1.ffn_gate_inp.weight", 0.0),
        ),
        (
            "exp_probs_b.bias",
            with_constant(&af_base, "blk.2.exp_probs_b.bias", 0.0),
        ),
        (
            "moe experts",
            with_constant(&af_base, "blk.2.ffn_down_exps.weight", 0.0),
        ),
        (
            "shared expert",
            with_constant(&af_base, "blk.1.ffn_down_shexp.weight", 0.0),
        ),
        (
            "sigmoid vs softmax gating",
            afmoe_model(AfmoeOpts {
                gating_func: Some(1),
                ..Default::default()
            }),
        ),
        (
            "expert_weights_norm",
            afmoe_model(AfmoeOpts {
                weights_norm: false,
                ..Default::default()
            }),
        ),
        (
            "expert_weights_scale",
            afmoe_model(AfmoeOpts {
                weights_scale: 1.0,
                ..Default::default()
            }),
        ),
    ] {
        let moved = max_abs_diff(
            &af_logits,
            &cpu_logits(&format!("afmoe-ablate-{what}"), &ablated, LONG_PROMPT),
        );
        println!("afmoe ablation ({what}): max|Δ| {moved:e}");
        assert!(
            moved > MOVE_MIN_ABS,
            "afmoe ablation {what} moved logits by only {moved}"
        );
    }
}

#[test]
fn synthetic_minicpm5_moe_and_afmoe_cpu_rows_give_the_same_bits_in_any_chunks() {
    for (label, mut model) in [
        (
            "synthetic minicpm5_moe sigmoid quantized",
            minicpm5_moe_model(Minicpm5Opts {
                ne: 256,
                hd: 64,
                rope_dim: 64,
                quant: true,
                ..Default::default()
            }),
        ),
        (
            "synthetic minicpm5_moe softmax fused quantized",
            minicpm5_moe_model(Minicpm5Opts {
                ne: 256,
                hd: 64,
                rope_dim: 32,
                quant: true,
                ..minicpm5_softmax_opts()
            }),
        ),
        (
            "synthetic afmoe swa quantized",
            afmoe_model(AfmoeOpts {
                ne: 256,
                hd: 64,
                rope_dim: 64,
                quant: true,
                ..Default::default()
            }),
        ),
        (
            "synthetic afmoe softmax fused quantized",
            afmoe_model(AfmoeOpts {
                ne: 256,
                hd: 64,
                rope_dim: 64,
                quant: true,
                ..afmoe_softmax_opts()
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
fn synthetic_minicpm5_afmoe_regenerate_llama_cpp_fixtures() {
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
    for (prompt, fixture) in PROMPTS.into_iter().zip(MINICPM5_FIXTURES) {
        cases.push((
            "minicpm5-regen",
            "minicpm5_moe (sigmoid + epb + dense lead + shared + tied)",
            minicpm5_moe_model(Minicpm5Opts::default()),
            prompt,
            fixture,
        ));
    }
    cases.push((
        "minicpm5-softmax-regen",
        "minicpm5_moe (softmax + partial RoPE + fused QKV + bias + untied)",
        minicpm5_moe_model(minicpm5_softmax_opts()),
        LONG_PROMPT,
        MINICPM5_SOFTMAX_FIXTURE,
    ));
    for (prompt, fixture) in PROMPTS.into_iter().zip(AFMOE_FIXTURES) {
        cases.push((
            "afmoe-regen",
            "afmoe (SWA + NoPE + QK-norm + sandwich + sigmoid + shared + tied)",
            afmoe_model(AfmoeOpts::default()),
            prompt,
            fixture,
        ));
    }
    cases.push((
        "afmoe-softmax-regen",
        "afmoe (SWA + fallback swa_base + NoPE + softmax + fused QKV + bias + untied)",
        afmoe_model(afmoe_softmax_opts()),
        LONG_PROMPT,
        AFMOE_SOFTMAX_FIXTURE,
    ));

    for (tag, label, model, prompt, fixture) in cases {
        let tmp = TempGguf::write(tag, &model);
        let text: String = prompt.iter().map(|&i| token_text(i)).collect();
        let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &text, &args);
        assert_eq!(tokens, prompt, "llama.cpp read the prompt as other ids");
        assert_eq!(logits.len(), VOCAB);
        let ours = cpu_logits(&format!("{tag}-cpu"), &model, prompt);
        let mut out = format!(
            "# llama.cpp logits for the synthetic {label} of synthetic_minicpm5_afmoe.rs at\n\
             # the last position of its prompt, one per vocabulary id.\n\
             # llama.cpp {version}, on the CPU (`--device none`).\n\
             # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
             #   -p infr-llama --test synthetic_minicpm5_afmoe -- --ignored \\\n\
             #   synthetic_minicpm5_afmoe_regenerate_llama_cpp_fixtures\n\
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
