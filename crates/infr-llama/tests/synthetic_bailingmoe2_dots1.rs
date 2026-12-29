//! Synthetic-GGUF harness for `bailingmoe2` and `dots1`: per-head pre-RoPE QK-norm + NEOX
//! RoPE (`Op::QkNormRope`), fused `attn_qkv.weight` (`bailingmoe2`) and split/fused QKV with
//! optional QKV biases (`dots1`), leading dense SiLU blocks + routed MoE (`exp_probs_b.bias`,
//! multi-function gating, `expert_weights_norm`, `expert_weights_scale`) summed with an ungated
//! shared SwiGLU expert, skipped trailing NextN blocks (`bailingmoe2`), chunked prefill
//! bit-identity, and explicit refusals on non-CPU backends.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_bailingmoe2_dots1 --locked
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_bailingmoe2_dots1 -- --ignored \
//!     synthetic_bailingmoe2_dots1_regenerate_llama_cpp_fixtures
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
const NE: usize = 64;
const N_HEAD: usize = 4;
const N_KV_BAILING: usize = 2;
const HD: usize = 16;
const NFF: usize = 96;
const VOCAB: usize = 64;
const ROPE_THETA: f32 = 1.0e4;
const RMS_EPS: f32 = 1.0e-6;

const DENSE_LEAD: usize = 1;
const N_EXPERT: usize = 4;
const N_USED: usize = 2;
const N_FF_EXP: usize = 32;

const SHORT_PROMPT: &[u32] = &[3];
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61, 14, 33, 20, 47, 9];
const PROMPTS: [&[u32]; 2] = [SHORT_PROMPT, LONG_PROMPT];

const BAILING_SIGMOID_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_bailingmoe2_short_llama_cpp.txt",
    "tests/fixtures/synthetic_bailingmoe2_llama_cpp.txt",
];
const BAILING_SOFTMAX_FIXTURE: &str = "tests/fixtures/synthetic_bailingmoe2_softmax_llama_cpp.txt";
const DOTS1_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_dots1_short_llama_cpp.txt",
    "tests/fixtures/synthetic_dots1_llama_cpp.txt",
];
const DOTS1_SOFTMAX_FUSED_FIXTURE: &str =
    "tests/fixtures/synthetic_dots1_softmax_fused_llama_cpp.txt";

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
struct BailingOpts {
    ne: usize,
    rope_dim: usize,
    dense_lead: usize,
    gating_func: u32,
    weights_norm: bool,
    weights_scale: f32,
    shexp_ff_key: usize,
    shared_count: usize,
    with_epb: bool,
    n_nextn: usize,
    quant: bool,
}

impl Default for BailingOpts {
    fn default() -> Self {
        Self {
            ne: NE,
            rope_dim: HD,
            dense_lead: DENSE_LEAD,
            gating_func: 2,
            weights_norm: true,
            weights_scale: 0.5,
            shexp_ff_key: 48,
            shared_count: 1,
            with_epb: true,
            n_nextn: 1,
            quant: false,
        }
    }
}

fn bailingmoe2_softmax_opts() -> BailingOpts {
    BailingOpts {
        rope_dim: HD / 2,
        dense_lead: 0,
        gating_func: 1,
        weights_norm: false,
        weights_scale: 0.0,
        shexp_ff_key: 0,
        shared_count: 2,
        with_epb: false,
        n_nextn: 0,
        ..Default::default()
    }
}

fn bailingmoe2_model(opts: BailingOpts) -> SyntheticModel {
    let ne = opts.ne;
    let hd = ne / N_HEAD;
    let rope_dim = if opts.ne == NE { opts.rope_dim } else { hd };
    let n_all = N_LAYER + opts.n_nextn;
    let k = |key: &str| format!("bailingmoe2.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = vec![
        (
            "general.architecture".into(),
            Meta::Str("bailingmoe2".into()),
        ),
        u("block_count", n_all),
        u("context_length", 64),
        u("embedding_length", ne),
        u("feed_forward_length", NFF),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", N_KV_BAILING),
        u("attention.key_length", hd),
        u("attention.value_length", hd),
        u("rope.dimension_count", rope_dim),
        (k("rope.freq_base"), Meta::F32(ROPE_THETA)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        u("leading_dense_block_count", opts.dense_lead),
        u("expert_count", N_EXPERT),
        u("expert_used_count", N_USED),
        u("expert_feed_forward_length", N_FF_EXP),
        u("expert_shared_count", opts.shared_count),
        u("expert_gating_func", opts.gating_func as usize),
        (k("expert_weights_norm"), Meta::Bool(opts.weights_norm)),
        (k("expert_weights_scale"), Meta::F32(opts.weights_scale)),
    ];
    if opts.shexp_ff_key > 0 {
        meta.push(u("expert_shared_feed_forward_length", opts.shexp_ff_key));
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
            Fill::Exact(varied_gain(ne, 11)),
        ),
        TensorSpec::new(
            "output.weight",
            vec![ne, VOCAB],
            fill_weight(opts.quant, 0.25),
        ),
    ];
    for l in 0..N_LAYER {
        let w = |name: &str, shape: Vec<usize>, fill: Fill| {
            TensorSpec::new(format!("blk.{l}.{name}"), shape, fill)
        };
        let qrow = N_HEAD * hd;
        let kvrow = N_KV_BAILING * hd;
        tensors.push(w(
            "attn_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, l * 3 + 1)),
        ));
        tensors.push(w(
            "attn_qkv.weight",
            vec![ne, qrow + 2 * kvrow],
            fill_weight(opts.quant, 0.25),
        ));
        tensors.push(w(
            "attn_output.weight",
            vec![qrow, ne],
            fill_weight(opts.quant, 0.2),
        ));
        tensors.push(w(
            "attn_q_norm.weight",
            vec![hd],
            Fill::Exact(varied_gain(hd, l * 5 + 3)),
        ));
        tensors.push(w(
            "attn_k_norm.weight",
            vec![hd],
            Fill::Exact(varied_gain(hd, l * 7 + 2)),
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
            if opts.with_epb {
                tensors.push(w(
                    "exp_probs_b.bias",
                    vec![N_EXPERT],
                    Fill::Exact(vec![0.15, -0.1, 0.25, -0.2]),
                ));
            }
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
                let sff = (if opts.shexp_ff_key > 0 {
                    opts.shexp_ff_key
                } else {
                    N_FF_EXP
                }) * opts.shared_count;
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
    for l in N_LAYER..n_all {
        let w = |name: &str, shape: Vec<usize>, fill: Fill| {
            TensorSpec::new(format!("blk.{l}.{name}"), shape, fill)
        };
        let qrow = N_HEAD * hd;
        let kvrow = N_KV_BAILING * hd;
        tensors.push(w("attn_norm.weight", vec![ne], Fill::Gain));
        tensors.push(w(
            "attn_qkv.weight",
            vec![ne, qrow + 2 * kvrow],
            Fill::Rand(0.1),
        ));
        tensors.push(w("attn_output.weight", vec![qrow, ne], Fill::Rand(0.1)));
        tensors.push(w("attn_q_norm.weight", vec![hd], Fill::Gain));
        tensors.push(w("attn_k_norm.weight", vec![hd], Fill::Gain));
        tensors.push(w("ffn_norm.weight", vec![ne], Fill::Gain));
        tensors.push(w(
            "ffn_gate_inp.weight",
            vec![ne, N_EXPERT],
            Fill::Rand(0.1),
        ));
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
        tensors.push(w(
            "ffn_down_exps.weight",
            vec![N_FF_EXP, ne, N_EXPERT],
            Fill::Rand(0.1),
        ));
        let sff = (if opts.shexp_ff_key > 0 {
            opts.shexp_ff_key
        } else {
            N_FF_EXP
        }) * opts.shared_count.max(1);
        tensors.push(w("ffn_gate_shexp.weight", vec![ne, sff], Fill::Rand(0.1)));
        tensors.push(w("ffn_up_shexp.weight", vec![ne, sff], Fill::Rand(0.1)));
        tensors.push(w("ffn_down_shexp.weight", vec![sff, ne], Fill::Rand(0.1)));
        tensors.push(w("nextn.eh_proj.weight", vec![2 * ne, ne], Fill::Rand(0.1)));
        tensors.push(w("nextn.enorm.weight", vec![ne], Fill::Gain));
        tensors.push(w("nextn.hnorm.weight", vec![ne], Fill::Gain));
        tensors.push(w("layer_output_norm.weight", vec![ne], Fill::Gain));
    }
    SyntheticModel { meta, tensors }
}

#[derive(Clone, Copy)]
struct Dots1Opts {
    ne: usize,
    hd: usize,
    dense_lead: usize,
    gating_func: u32,
    weights_norm: bool,
    weights_scale: f32,
    shared_count: usize,
    with_epb: bool,
    fused_qkv: bool,
    with_qkv_bias: bool,
    quant: bool,
}

impl Default for Dots1Opts {
    fn default() -> Self {
        // Test `n_head * hd != ne` (4 * 16 = 64 != 80) just like real `dots.llm1`.
        Self {
            ne: 80,
            hd: HD,
            dense_lead: DENSE_LEAD,
            gating_func: 2,
            weights_norm: true,
            weights_scale: 0.75,
            shared_count: 2,
            with_epb: true,
            fused_qkv: false,
            with_qkv_bias: true,
            quant: false,
        }
    }
}

fn dots1_softmax_fused_opts() -> Dots1Opts {
    Dots1Opts {
        dense_lead: 0,
        gating_func: 1,
        weights_norm: false,
        weights_scale: 0.0,
        shared_count: 1,
        with_epb: false,
        fused_qkv: true,
        with_qkv_bias: false,
        ..Default::default()
    }
}

fn dots1_model(opts: Dots1Opts) -> SyntheticModel {
    let ne = opts.ne;
    let hd = opts.hd;
    let qrow = N_HEAD * hd;
    let k = |key: &str| format!("dots1.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = vec![
        ("general.architecture".into(), Meta::Str("dots1".into())),
        u("block_count", N_LAYER),
        u("context_length", 64),
        u("embedding_length", ne),
        u("feed_forward_length", NFF),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", N_HEAD),
        u("attention.key_length", hd),
        u("attention.value_length", hd),
        u("rope.dimension_count", hd),
        (k("rope.freq_base"), Meta::F32(ROPE_THETA)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        u("leading_dense_block_count", opts.dense_lead),
        u("expert_count", N_EXPERT),
        u("expert_used_count", N_USED),
        u("expert_feed_forward_length", N_FF_EXP),
        u("expert_shared_count", opts.shared_count),
        u("expert_gating_func", opts.gating_func as usize),
        (k("expert_weights_norm"), Meta::Bool(opts.weights_norm)),
        (k("expert_weights_scale"), Meta::F32(opts.weights_scale)),
    ];
    meta.extend(common_tokenizer_meta());

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![ne, VOCAB], Fill::Rand(0.5)),
        TensorSpec::new(
            "output_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, 9)),
        ),
        TensorSpec::new(
            "output.weight",
            vec![ne, VOCAB],
            fill_weight(opts.quant, 0.25),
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
        if opts.fused_qkv {
            tensors.push(w(
                "attn_qkv.weight",
                vec![ne, 3 * qrow],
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
                vec![ne, qrow],
                fill_weight(opts.quant, 0.25),
            ));
            tensors.push(w(
                "attn_v.weight",
                vec![ne, qrow],
                fill_weight(opts.quant, 0.25),
            ));
        }
        if opts.with_qkv_bias {
            tensors.push(w("attn_q.bias", vec![qrow], Fill::Rand(0.08)));
            tensors.push(w("attn_k.bias", vec![qrow], Fill::Rand(0.08)));
            tensors.push(w("attn_v.bias", vec![qrow], Fill::Rand(0.08)));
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
            Fill::Exact(varied_gain(hd, l * 7 + 4)),
        ));
        tensors.push(w(
            "ffn_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, l * 3 + 6)),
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
            if opts.with_epb {
                tensors.push(w(
                    "exp_probs_b.bias",
                    vec![N_EXPERT],
                    Fill::Exact(vec![-0.15, 0.2, -0.05, 0.1]),
                ));
            }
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
fn synthetic_bailingmoe2_and_dots1_parse_and_refuse_metal_and_ep() {
    let bm_tmp = TempGguf::write(
        "bailingmoe2-refuse",
        &bailingmoe2_model(BailingOpts::default()),
    );
    let bm = load_with_kv(&bm_tmp, ORACLE_KV).expect("bailingmoe2 loads");
    let cb = bm.config();
    assert!(cb.bailingmoe2 && cb.qk_norm && !cb.permute_qk_neox);
    assert_eq!(
        (cb.n_layer, cb.n_layer_nextn, cb.n_layer_dense_lead),
        (3, 1, 1)
    );
    assert_eq!(cb.shexp_ff, 48);

    let metal_err = bm
        .forced_logits(
            infr_llama::seam::ForcedOn::Metal,
            |_| {},
            SHORT_PROMPT,
            0,
            infr_llama::seam::PrefillHead::All,
            None,
            |_, _| 0,
        )
        .expect_err("metal must refuse bailingmoe2")
        .to_string();
    assert!(
        metal_err.contains("arch=bailingmoe2 on the metal backend is not yet implemented")
            || metal_err.contains("macOS only"),
        "unexpected metal refusal: {metal_err}"
    );
    let ep_err = bm
        .generate_ep_ids(&[0], SHORT_PROMPT, 1, |_| {})
        .expect_err("EP must refuse bailingmoe2")
        .to_string();
    assert!(
        ep_err.contains("bailingmoe2") && ep_err.contains("not yet implemented"),
        "unexpected EP refusal: {ep_err}"
    );

    let d1_tmp = TempGguf::write("dots1-refuse", &dots1_model(Dots1Opts::default()));
    let d1 = load_with_kv(&d1_tmp, ORACLE_KV).expect("dots1 loads");
    let cd = d1.config();
    assert!(cd.dots1 && cd.qk_norm && !cd.permute_qk_neox && cd.qkv_bias);
    assert_eq!((cd.n_embd, cd.n_head, cd.n_kv, cd.head_dim), (80, 4, 4, 16));
    assert_eq!(cd.shexp_ff, N_FF_EXP * 2);

    let metal_d1_err = d1
        .forced_logits(
            infr_llama::seam::ForcedOn::Metal,
            |_| {},
            SHORT_PROMPT,
            0,
            infr_llama::seam::PrefillHead::All,
            None,
            |_, _| 0,
        )
        .expect_err("metal must refuse dots1")
        .to_string();
    assert!(
        metal_d1_err.contains("arch=dots1 on the metal backend is not yet implemented")
            || metal_d1_err.contains("macOS only"),
        "unexpected metal refusal: {metal_d1_err}"
    );
    let ep_d1_err = d1
        .generate_ep_ids(&[0], SHORT_PROMPT, 1, |_| {})
        .expect_err("EP must refuse dots1")
        .to_string();
    assert!(
        ep_d1_err.contains("dots1") && ep_d1_err.contains("not yet implemented"),
        "unexpected EP refusal: {ep_d1_err}"
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn synthetic_bailingmoe2_and_dots1_vulkan_matches_cpu() {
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
            "bailingmoe2-sigmoid-f32-vk",
            bailingmoe2_model(BailingOpts::default()),
            2.0e-3f32,
            false,
        ),
        (
            "bailingmoe2-softmax-f32-vk",
            bailingmoe2_model(bailingmoe2_softmax_opts()),
            2.0e-3f32,
            false,
        ),
        (
            "bailingmoe2-sigmoid-q8-vk",
            bailingmoe2_model(BailingOpts {
                ne: 256,
                shexp_ff_key: 64,
                quant: true,
                ..Default::default()
            }),
            5.0e-3f32,
            true,
        ),
        (
            "dots1-split-f32-vk",
            dots1_model(Dots1Opts {
                ne: 96,
                ..Default::default()
            }),
            2.0e-3f32,
            false,
        ),
        (
            "dots1-fused-f32-vk",
            dots1_model(Dots1Opts {
                ne: 96,
                ..dots1_softmax_fused_opts()
            }),
            2.0e-3f32,
            false,
        ),
        (
            "dots1-split-q8-vk",
            dots1_model(Dots1Opts {
                ne: 256,
                hd: 64,
                quant: true,
                ..Default::default()
            }),
            5.0e-3f32,
            true,
        ),
        (
            "dots1-fused-q8-vk",
            dots1_model(Dots1Opts {
                ne: 256,
                hd: 64,
                quant: true,
                ..dots1_softmax_fused_opts()
            }),
            5.0e-3f32,
            true,
        ),
    ] {
        let tmp = TempGguf::write(tag, &model);
        let loaded = load_with_kv(&tmp, "f16").expect("bailingmoe2/dots1 Vulkan load");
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
fn synthetic_bailingmoe2_cpu_logits_match_llama_cpp() {
    let model = bailingmoe2_model(BailingOpts::default());
    let tmp = TempGguf::write("bailingmoe2-oracle", &model);
    let loaded = load_with_kv(&tmp, ORACLE_KV).expect("synthetic bailingmoe2 load");
    for (prompt, fixture) in PROMPTS.into_iter().zip(BAILING_SIGMOID_FIXTURES) {
        let (tokens, want) = read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "fixture prompt mismatch in {fixture}");
        assert_eq!(want.len(), VOCAB, "fixture vocab mismatch in {fixture}");
        let got = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
        let err = max_abs_diff(&want, &got);
        println!(
            "bailingmoe2 ({} tok) cpu-vs-llama.cpp max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "bailingmoe2 ({} tok) misses llama.cpp by {err}",
            prompt.len()
        );
    }

    let sm_model = bailingmoe2_model(bailingmoe2_softmax_opts());
    let (tokens, want) = read_oracle_fixture(BAILING_SOFTMAX_FIXTURE);
    assert_eq!(tokens, LONG_PROMPT);
    let got = cpu_logits("bailingmoe2-softmax-oracle", &sm_model, LONG_PROMPT);
    let err = max_abs_diff(&want, &got);
    println!(
        "bailingmoe2-softmax ({} tok) cpu-vs-llama.cpp max |logit diff| {err:e}",
        LONG_PROMPT.len()
    );
    assert!(
        err < ORACLE_MAX_ABS,
        "bailingmoe2 softmax misses llama.cpp by {err}"
    );
}

#[test]
fn synthetic_dots1_cpu_logits_match_llama_cpp() {
    let model = dots1_model(Dots1Opts::default());
    let tmp = TempGguf::write("dots1-oracle", &model);
    let loaded = load_with_kv(&tmp, ORACLE_KV).expect("synthetic dots1 load");
    for (prompt, fixture) in PROMPTS.into_iter().zip(DOTS1_FIXTURES) {
        let (tokens, want) = read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "fixture prompt mismatch in {fixture}");
        assert_eq!(want.len(), VOCAB, "fixture vocab mismatch in {fixture}");
        let got = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
        let err = max_abs_diff(&want, &got);
        println!(
            "dots1 ({} tok) cpu-vs-llama.cpp max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "dots1 ({} tok) misses llama.cpp by {err}",
            prompt.len()
        );
    }

    let sm_model = dots1_model(dots1_softmax_fused_opts());
    let (tokens, want) = read_oracle_fixture(DOTS1_SOFTMAX_FUSED_FIXTURE);
    assert_eq!(tokens, LONG_PROMPT);
    let got = cpu_logits("dots1-softmax-fused-oracle", &sm_model, LONG_PROMPT);
    let err = max_abs_diff(&want, &got);
    println!(
        "dots1-softmax-fused ({} tok) cpu-vs-llama.cpp max |logit diff| {err:e}",
        LONG_PROMPT.len()
    );
    assert!(
        err < ORACLE_MAX_ABS,
        "dots1 softmax fused misses llama.cpp by {err}"
    );
}

#[test]
fn synthetic_bailingmoe2_and_dots1_ablations_move_logits() {
    let bm_base = bailingmoe2_model(BailingOpts::default());
    let bm_logits = cpu_logits("bailingmoe2-ablate-base", &bm_base, LONG_PROMPT);
    assert!(bm_logits.iter().all(|v| v.is_finite()));

    for (what, ablated) in [
        (
            "attn_q_norm",
            with_constant(&bm_base, "blk.1.attn_q_norm.weight", 1.0),
        ),
        (
            "attn_k_norm",
            with_constant(&bm_base, "blk.1.attn_k_norm.weight", 1.0),
        ),
        (
            "partial rope_dim (16 vs 8)",
            bailingmoe2_model(BailingOpts {
                rope_dim: HD / 2,
                ..Default::default()
            }),
        ),
        (
            "dense_lead ffn",
            with_constant(&bm_base, "blk.0.ffn_down.weight", 0.0),
        ),
        (
            "router weights",
            with_constant(&bm_base, "blk.1.ffn_gate_inp.weight", 0.0),
        ),
        (
            "exp_probs_b.bias",
            bailingmoe2_model(BailingOpts {
                with_epb: false,
                ..Default::default()
            }),
        ),
        (
            "moe experts",
            with_constant(&bm_base, "blk.2.ffn_down_exps.weight", 0.0),
        ),
        (
            "shared expert",
            with_constant(&bm_base, "blk.1.ffn_down_shexp.weight", 0.0),
        ),
        (
            "sigmoid vs softmax gating",
            bailingmoe2_model(BailingOpts {
                gating_func: 1,
                ..Default::default()
            }),
        ),
        (
            "expert_weights_norm",
            bailingmoe2_model(BailingOpts {
                weights_norm: false,
                ..Default::default()
            }),
        ),
        (
            "expert_weights_scale",
            bailingmoe2_model(BailingOpts {
                weights_scale: 1.0,
                ..Default::default()
            }),
        ),
    ] {
        let moved = max_abs_diff(
            &bm_logits,
            &cpu_logits(&format!("bailingmoe2-ablate-{what}"), &ablated, LONG_PROMPT),
        );
        println!("bailingmoe2 ablation ({what}): max|Δ| {moved:e}");
        assert!(
            moved > MOVE_MIN_ABS,
            "bailingmoe2 ablation {what} moved logits by only {moved}"
        );
    }

    // Skipped NextN layer must not change trunk logits.
    let bm_no_nextn = bailingmoe2_model(BailingOpts {
        n_nextn: 0,
        ..Default::default()
    });
    let nextn_diff = max_abs_diff(
        &bm_logits,
        &cpu_logits("bailingmoe2-no-nextn", &bm_no_nextn, LONG_PROMPT),
    );
    assert!(
        nextn_diff < 1e-6,
        "skipped NextN layer changed bailingmoe2 logits by {nextn_diff}"
    );

    let d1_base = dots1_model(Dots1Opts::default());
    let d1_logits = cpu_logits("dots1-ablate-base", &d1_base, LONG_PROMPT);
    assert!(d1_logits.iter().all(|v| v.is_finite()));

    for (what, ablated) in [
        (
            "attn_q_norm",
            with_constant(&d1_base, "blk.1.attn_q_norm.weight", 1.0),
        ),
        (
            "attn_k_norm",
            with_constant(&d1_base, "blk.1.attn_k_norm.weight", 1.0),
        ),
        (
            "qkv_bias",
            dots1_model(Dots1Opts {
                with_qkv_bias: false,
                ..Default::default()
            }),
        ),
        (
            "dense_lead ffn",
            with_constant(&d1_base, "blk.0.ffn_down.weight", 0.0),
        ),
        (
            "router weights",
            with_constant(&d1_base, "blk.1.ffn_gate_inp.weight", 0.0),
        ),
        (
            "exp_probs_b.bias",
            dots1_model(Dots1Opts {
                with_epb: false,
                ..Default::default()
            }),
        ),
        (
            "moe experts",
            with_constant(&d1_base, "blk.2.ffn_down_exps.weight", 0.0),
        ),
        (
            "shared expert",
            with_constant(&d1_base, "blk.1.ffn_down_shexp.weight", 0.0),
        ),
        (
            "sigmoid vs softmax gating",
            dots1_model(Dots1Opts {
                gating_func: 1,
                ..Default::default()
            }),
        ),
        (
            "expert_weights_norm",
            dots1_model(Dots1Opts {
                weights_norm: false,
                ..Default::default()
            }),
        ),
        (
            "expert_weights_scale",
            dots1_model(Dots1Opts {
                weights_scale: 1.0,
                ..Default::default()
            }),
        ),
    ] {
        let moved = max_abs_diff(
            &d1_logits,
            &cpu_logits(&format!("dots1-ablate-{what}"), &ablated, LONG_PROMPT),
        );
        println!("dots1 ablation ({what}): max|Δ| {moved:e}");
        assert!(
            moved > MOVE_MIN_ABS,
            "dots1 ablation {what} moved logits by only {moved}"
        );
    }
}

#[test]
fn synthetic_bailingmoe2_and_dots1_cpu_rows_give_the_same_bits_in_any_chunks() {
    for (label, mut model) in [
        (
            "synthetic bailingmoe2 sigmoid quantized",
            bailingmoe2_model(BailingOpts {
                ne: 256,
                shexp_ff_key: 64,
                quant: true,
                ..Default::default()
            }),
        ),
        (
            "synthetic bailingmoe2 softmax quantized",
            bailingmoe2_model(BailingOpts {
                ne: 256,
                quant: true,
                ..bailingmoe2_softmax_opts()
            }),
        ),
        (
            "synthetic dots1 split quantized",
            dots1_model(Dots1Opts {
                ne: 256,
                hd: 64,
                quant: true,
                ..Default::default()
            }),
        ),
        (
            "synthetic dots1 fused quantized",
            dots1_model(Dots1Opts {
                ne: 256,
                hd: 64,
                quant: true,
                ..dots1_softmax_fused_opts()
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
fn synthetic_bailingmoe2_dots1_regenerate_llama_cpp_fixtures() {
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
    for (prompt, fixture) in PROMPTS.into_iter().zip(BAILING_SIGMOID_FIXTURES) {
        cases.push((
            "bailingmoe2-regen",
            "bailingmoe2 (sigmoid + epb + NextN)",
            bailingmoe2_model(BailingOpts::default()),
            prompt,
            fixture,
        ));
    }
    cases.push((
        "bailingmoe2-softmax-regen",
        "bailingmoe2 (softmax + partial RoPE + fallback shexp)",
        bailingmoe2_model(bailingmoe2_softmax_opts()),
        LONG_PROMPT,
        BAILING_SOFTMAX_FIXTURE,
    ));
    for (prompt, fixture) in PROMPTS.into_iter().zip(DOTS1_FIXTURES) {
        cases.push((
            "dots1-regen",
            "dots1 (split QKV + biases + sigmoid + epb)",
            dots1_model(Dots1Opts::default()),
            prompt,
            fixture,
        ));
    }
    cases.push((
        "dots1-softmax-fused-regen",
        "dots1 (fused QKV + softmax)",
        dots1_model(dots1_softmax_fused_opts()),
        LONG_PROMPT,
        DOTS1_SOFTMAX_FUSED_FIXTURE,
    ));

    for (tag, label, model, prompt, fixture) in cases {
        let tmp = TempGguf::write(tag, &model);
        let text: String = prompt.iter().map(|&i| token_text(i)).collect();
        let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &text, &args);
        assert_eq!(tokens, prompt, "llama.cpp read the prompt as other ids");
        assert_eq!(logits.len(), VOCAB);
        let ours = cpu_logits(&format!("{tag}-cpu"), &model, prompt);
        let mut out = format!(
            "# llama.cpp logits for the synthetic {label} of synthetic_bailingmoe2_dots1.rs at\n\
             # the last position of its prompt, one per vocabulary id.\n\
             # llama.cpp {version}, on the CPU (`--device none`).\n\
             # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
             #   -p infr-llama --test synthetic_bailingmoe2_dots1 -- --ignored \\\n\
             #   synthetic_bailingmoe2_dots1_regenerate_llama_cpp_fixtures\n\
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
