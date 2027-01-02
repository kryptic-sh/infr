//! Synthetic-GGUF harness for `gemma-embedding`, `gemma-embedding2`, and `llama-embed`
//! (`llama.cpp/src/models/{gemma-embedding,gemma-embedding2,llama-embed}.cpp`):
//! - `gemma-embedding`: Gemma 3 bidirectional encoder (`AttnMask::BidirectionalSwa` on SWA layers,
//!   `AttnMask::Canvas { lo: 0 }` on full layers), pre-RoPE Q/K RMSNorm + NEOX RoPE, dual RoPE
//!   base `rope.freq_base_swa`, GeGLU FFN, sandwich norms, fused/split QKV with optional biases,
//!   optional post-pooling `dense_2.weight` / `dense_3.weight` projection layers.
//! - `gemma-embedding2`: Gemma 4 bidirectional encoder (`attention.scale = 1.0`, weightless V-norm,
//!   heterogeneous SWA head/RoPE/KV dims, GeGLU FFN, sandwich norms, per-layer residual projection
//!   via `per_layer_model_proj` / `per_layer_proj_norm` without `per_layer_token_embd`,
//!   `layer_output_scale.weight`, `output.weight` projection to `embedding_length_out`).
//! - `llama-embed`: Llama embedding-only encoder supporting both `attention.causal = false`
//!   (bidirectional, default `Mean` pooling) and `causal = true`/omitted (causal, default `Last`
//!   pooling), optional biases and `rope_freqs.weight`.
//! - Live `/usr/bin/llama-embedding` parity (cleanly skipped via `infr_testkit::note_skip` when
//!   `llama-embedding` is absent), ablations, symmetric-window boundary verification, and explicit
//!   non-CPU backend & text-generation refusals.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_gemma_llama_embed --locked
//! ```

#[path = "support/llama_fixture.rs"]
mod llama_fixture;
#[cfg(vulkan_backend)]
#[path = "support/parallel_embed.rs"]
mod parallel_embed;

use infr_core::tensor::DType;
use infr_llama::chat::{ChatModel, CpuDenseChat};
use infr_llama::{EmbeddingsUnsupported, SeamModel};
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
use llama_fixture::{max_abs_diff, token_text};

const NE: usize = 32;
const N_FF: usize = 64;
const VOCAB: usize = 64;
const ROPE_THETA_FULL: f32 = 1_000_000.0;
const ROPE_THETA_SWA: f32 = 10_000.0;
const RMS_EPS: f32 = 1.0e-6;

fn varied_gain(n: usize, phase: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.75 + 0.25 * (((i * 7 + phase) % 11) as f32 - 5.0) / 5.0)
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
        (
            "tokenizer.ggml.token_type".into(),
            Meta::I32Arr(vec![1; VOCAB]),
        ),
        ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
        ("tokenizer.ggml.bos_token_id".into(), Meta::U32(0)),
        ("tokenizer.ggml.eos_token_id".into(), Meta::U32(2)),
        ("tokenizer.ggml.add_bos_token".into(), Meta::Bool(false)),
        ("tokenizer.ggml.add_eos_token".into(), Meta::Bool(false)),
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
struct GemmaEmbedOpts {
    n_layer: usize,
    swa_window: usize,
    swa_pattern: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    fused_qkv: bool,
    with_qkv_bias: bool,
    with_dense_2: bool,
    with_dense_3: bool,
    dense_2_out: usize,
    pooling_type: Option<u32>,
    quant: bool,
}

impl Default for GemmaEmbedOpts {
    fn default() -> Self {
        Self {
            n_layer: 6,
            swa_window: 4,
            swa_pattern: 6,
            n_head: 4,
            n_kv: 2,
            hd: 16,
            fused_qkv: false,
            with_qkv_bias: false,
            with_dense_2: false,
            with_dense_3: false,
            dense_2_out: 48,
            pooling_type: Some(1),
            quant: false,
        }
    }
}

fn gemma_embedding_model(opts: GemmaEmbedOpts) -> SyntheticModel {
    let arch = "gemma-embedding";
    let k = |key: &str| format!("{arch}.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = vec![
        ("general.architecture".into(), Meta::Str(arch.into())),
        u("block_count", opts.n_layer),
        u("context_length", 512),
        u("embedding_length", NE),
        u("feed_forward_length", N_FF),
        u("attention.head_count", opts.n_head),
        u("attention.head_count_kv", opts.n_kv),
        u("attention.key_length", opts.hd),
        u("attention.value_length", opts.hd),
        u("attention.sliding_window", opts.swa_window),
        u("attention.sliding_window_pattern", opts.swa_pattern),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        (k("rope.freq_base"), Meta::F32(ROPE_THETA_FULL)),
        (k("rope.freq_base_swa"), Meta::F32(ROPE_THETA_SWA)),
    ];
    if let Some(p) = opts.pooling_type {
        meta.push((k("pooling_type"), Meta::U32(p)));
    }
    if opts.with_dense_2 {
        meta.extend([
            u("dense_2_feat_in", NE),
            u("dense_2_feat_out", opts.dense_2_out),
        ]);
    }
    if opts.with_dense_3 {
        let d3_in = if opts.with_dense_2 {
            opts.dense_2_out
        } else {
            NE
        };
        meta.extend([u("dense_3_feat_in", d3_in), u("dense_3_feat_out", NE)]);
    }
    meta.extend(common_tokenizer_meta());

    let qrow = opts.n_head * opts.hd;
    let kvrow = opts.n_kv * opts.hd;
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.4)),
        TensorSpec::new(
            "output_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, 1)),
        ),
    ];
    if opts.with_dense_2 {
        tensors.push(TensorSpec::new(
            "dense_2.weight",
            vec![NE, opts.dense_2_out],
            fill_weight(opts.quant, 0.2),
        ));
    }
    if opts.with_dense_3 {
        let d3_in = if opts.with_dense_2 {
            opts.dense_2_out
        } else {
            NE
        };
        tensors.push(TensorSpec::new(
            "dense_3.weight",
            vec![d3_in, NE],
            fill_weight(opts.quant, 0.2),
        ));
    }

    for l in 0..opts.n_layer {
        let w = |name: &str, shape: Vec<usize>, fill: Fill| {
            TensorSpec::new(format!("blk.{l}.{name}"), shape, fill)
        };
        tensors.push(w(
            "attn_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 3 + 1)),
        ));
        if opts.fused_qkv {
            tensors.push(w(
                "attn_qkv.weight",
                vec![NE, qrow + 2 * kvrow],
                fill_weight(opts.quant, 0.22),
            ));
        } else {
            tensors.push(w(
                "attn_q.weight",
                vec![NE, qrow],
                fill_weight(opts.quant, 0.22),
            ));
            tensors.push(w(
                "attn_k.weight",
                vec![NE, kvrow],
                fill_weight(opts.quant, 0.22),
            ));
            tensors.push(w(
                "attn_v.weight",
                vec![NE, kvrow],
                fill_weight(opts.quant, 0.22),
            ));
        }
        if opts.with_qkv_bias {
            tensors.push(w("attn_qkv.bias", vec![qrow + 2 * kvrow], Fill::Rand(0.06)));
        }
        tensors.push(w(
            "attn_output.weight",
            vec![qrow, NE],
            fill_weight(opts.quant, 0.18),
        ));
        tensors.push(w(
            "attn_q_norm.weight",
            vec![opts.hd],
            Fill::Exact(varied_gain(opts.hd, l + 2)),
        ));
        tensors.push(w(
            "attn_k_norm.weight",
            vec![opts.hd],
            Fill::Exact(varied_gain(opts.hd, l + 5)),
        ));
        tensors.push(w(
            "post_attention_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 3 + 2)),
        ));
        tensors.push(w(
            "ffn_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 3 + 3)),
        ));
        tensors.push(w(
            "ffn_gate.weight",
            vec![NE, N_FF],
            fill_weight(opts.quant, 0.22),
        ));
        tensors.push(w(
            "ffn_up.weight",
            vec![NE, N_FF],
            fill_weight(opts.quant, 0.22),
        ));
        tensors.push(w(
            "ffn_down.weight",
            vec![N_FF, NE],
            fill_weight(opts.quant, 0.18),
        ));
        tensors.push(w(
            "post_ffw_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 3 + 4)),
        ));
    }

    SyntheticModel { meta, tensors }
}

#[derive(Clone, Copy)]
struct GemmaEmbed2Opts {
    n_layer: usize,
    swa_window: usize,
    n_embd_per_layer: usize,
    n_embd_out: Option<usize>,
    pooling_type: Option<u32>,
    quant: bool,
}

impl Default for GemmaEmbed2Opts {
    fn default() -> Self {
        Self {
            n_layer: 2,
            swa_window: 4,
            n_embd_per_layer: 16,
            n_embd_out: Some(24),
            pooling_type: Some(1),
            quant: false,
        }
    }
}

fn gemma_embedding2_model(opts: GemmaEmbed2Opts) -> SyntheticModel {
    let arch = "gemma-embedding2";
    let k = |key: &str| format!("{arch}.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let (nh, hd_full, hd_swa, nkv_full, nkv_swa) = (4usize, 16usize, 8usize, 1usize, 2usize);
    let swa_flags: Vec<bool> = (0..opts.n_layer).map(|l| (l + 1) % 6 != 0).collect();
    let kv_counts: Vec<u32> = swa_flags
        .iter()
        .map(|&s| if s { nkv_swa as u32 } else { nkv_full as u32 })
        .collect();

    let mut meta = vec![
        ("general.architecture".into(), Meta::Str(arch.into())),
        u("block_count", opts.n_layer),
        u("context_length", 512),
        u("embedding_length", NE),
        u("embedding_length_per_layer_input", opts.n_embd_per_layer),
        u("feed_forward_length", N_FF),
        u("attention.head_count", nh),
        (k("attention.head_count_kv"), Meta::U32Arr(kv_counts)),
        u("attention.key_length", hd_full),
        u("attention.value_length", hd_full),
        u("attention.key_length_swa", hd_swa),
        u("attention.value_length_swa", hd_swa),
        u("rope.dimension_count", hd_full),
        u("rope.dimension_count_swa", hd_swa),
        u("attention.sliding_window", opts.swa_window),
        (
            k("attention.sliding_window_pattern"),
            Meta::BoolArr(swa_flags.clone()),
        ),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        (k("rope.freq_base"), Meta::F32(ROPE_THETA_FULL)),
        (k("rope.freq_base_swa"), Meta::F32(ROPE_THETA_SWA)),
    ];
    if let Some(out) = opts.n_embd_out {
        meta.push(u("embedding_length_out", out));
    }
    if let Some(p) = opts.pooling_type {
        meta.push((k("pooling_type"), Meta::U32(p)));
    }
    meta.extend(common_tokenizer_meta());

    let out_dim = opts.n_embd_out.unwrap_or(NE);
    let npl = opts.n_embd_per_layer;
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.35)),
        TensorSpec::new(
            "per_layer_model_proj.weight",
            vec![NE, npl * opts.n_layer],
            fill_weight(opts.quant, 0.2),
        ),
        TensorSpec::new(
            "per_layer_proj_norm.weight",
            vec![npl],
            Fill::Exact(varied_gain(npl, 9)),
        ),
        TensorSpec::new(
            "output_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, 10)),
        ),
        TensorSpec::new(
            "output.weight",
            vec![NE, out_dim],
            fill_weight(opts.quant, 0.2),
        ),
    ];

    for (l, &is_swa) in swa_flags.iter().enumerate() {
        let hd = if is_swa { hd_swa } else { hd_full };
        let nkv = if is_swa { nkv_swa } else { nkv_full };
        let qrow = nh * hd;
        let kvrow = nkv * hd;
        let w = |name: &str, shape: Vec<usize>, fill: Fill| {
            TensorSpec::new(format!("blk.{l}.{name}"), shape, fill)
        };
        tensors.extend([
            w(
                "attn_norm.weight",
                vec![NE],
                Fill::Exact(varied_gain(NE, l * 4 + 1)),
            ),
            w(
                "attn_q.weight",
                vec![NE, qrow],
                fill_weight(opts.quant, 0.22),
            ),
            w(
                "attn_k.weight",
                vec![NE, kvrow],
                fill_weight(opts.quant, 0.22),
            ),
            w(
                "attn_v.weight",
                vec![NE, kvrow],
                fill_weight(opts.quant, 0.22),
            ),
            w(
                "attn_output.weight",
                vec![qrow, NE],
                fill_weight(opts.quant, 0.18),
            ),
            w(
                "attn_q_norm.weight",
                vec![hd],
                Fill::Exact(varied_gain(hd, l + 2)),
            ),
            w(
                "attn_k_norm.weight",
                vec![hd],
                Fill::Exact(varied_gain(hd, l + 3)),
            ),
            w(
                "post_attention_norm.weight",
                vec![NE],
                Fill::Exact(varied_gain(NE, l * 4 + 2)),
            ),
            w(
                "ffn_norm.weight",
                vec![NE],
                Fill::Exact(varied_gain(NE, l * 4 + 3)),
            ),
            w(
                "ffn_gate.weight",
                vec![NE, N_FF],
                fill_weight(opts.quant, 0.22),
            ),
            w(
                "ffn_up.weight",
                vec![NE, N_FF],
                fill_weight(opts.quant, 0.22),
            ),
            w(
                "ffn_down.weight",
                vec![N_FF, NE],
                fill_weight(opts.quant, 0.18),
            ),
            w(
                "post_ffw_norm.weight",
                vec![NE],
                Fill::Exact(varied_gain(NE, l * 4 + 4)),
            ),
            w(
                "inp_gate.weight",
                vec![NE, npl],
                fill_weight(opts.quant, 0.2),
            ),
            w("proj.weight", vec![npl, NE], fill_weight(opts.quant, 0.2)),
            w(
                "post_norm.weight",
                vec![NE],
                Fill::Exact(varied_gain(NE, l * 4 + 5)),
            ),
            w(
                "layer_output_scale.weight",
                vec![1],
                Fill::Exact(vec![0.85 + 0.1 * (l as f32)]),
            ),
        ]);
    }

    SyntheticModel { meta, tensors }
}

#[derive(Clone, Copy)]
struct LlamaEmbedOpts {
    n_layer: usize,
    causal: Option<bool>,
    fused_qkv: bool,
    with_qkv_bias: bool,
    with_out_bias: bool,
    with_ffn_bias: bool,
    with_rope_freqs: bool,
    pooling_type: Option<u32>,
    quant: bool,
}

impl Default for LlamaEmbedOpts {
    fn default() -> Self {
        Self {
            n_layer: 2,
            causal: Some(false),
            fused_qkv: false,
            with_qkv_bias: false,
            with_out_bias: false,
            with_ffn_bias: false,
            with_rope_freqs: false,
            pooling_type: None,
            quant: false,
        }
    }
}

fn llama_embed_model(opts: LlamaEmbedOpts) -> SyntheticModel {
    let arch = "llama-embed";
    let k = |key: &str| format!("{arch}.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let (nh, nkv, hd) = (4usize, 2usize, 8usize);
    let mut meta = vec![
        ("general.architecture".into(), Meta::Str(arch.into())),
        u("block_count", opts.n_layer),
        u("context_length", 512),
        u("embedding_length", NE),
        u("feed_forward_length", N_FF),
        u("attention.head_count", nh),
        u("attention.head_count_kv", nkv),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-5)),
        (k("rope.freq_base"), Meta::F32(ROPE_THETA_SWA)),
    ];
    if let Some(c) = opts.causal {
        meta.push((k("attention.causal"), Meta::Bool(c)));
    }
    if let Some(p) = opts.pooling_type {
        meta.push((k("pooling_type"), Meta::U32(p)));
    }
    meta.extend(common_tokenizer_meta());

    let qrow = nh * hd;
    let kvrow = nkv * hd;
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.4)),
        TensorSpec::new(
            "output_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, 1)),
        ),
    ];
    if opts.with_rope_freqs {
        tensors.push(TensorSpec::new(
            "rope_freqs.weight",
            vec![hd / 2],
            Fill::Exact(vec![1.0, 1.5, 2.0, 2.5]),
        ));
    }

    for l in 0..opts.n_layer {
        let w = |name: &str, shape: Vec<usize>, fill: Fill| {
            TensorSpec::new(format!("blk.{l}.{name}"), shape, fill)
        };
        tensors.push(w(
            "attn_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 3 + 1)),
        ));
        if opts.fused_qkv {
            tensors.push(w(
                "attn_qkv.weight",
                vec![NE, qrow + 2 * kvrow],
                fill_weight(opts.quant, 0.25),
            ));
        } else {
            tensors.extend([
                w(
                    "attn_q.weight",
                    vec![NE, qrow],
                    fill_weight(opts.quant, 0.25),
                ),
                w(
                    "attn_k.weight",
                    vec![NE, kvrow],
                    fill_weight(opts.quant, 0.25),
                ),
                w(
                    "attn_v.weight",
                    vec![NE, kvrow],
                    fill_weight(opts.quant, 0.25),
                ),
            ]);
        }
        if opts.with_qkv_bias {
            if opts.fused_qkv {
                tensors.push(w("attn_qkv.bias", vec![qrow + 2 * kvrow], Fill::Rand(0.06)));
            } else {
                tensors.extend([
                    w("attn_q.bias", vec![qrow], Fill::Rand(0.06)),
                    w("attn_k.bias", vec![kvrow], Fill::Rand(0.06)),
                    w("attn_v.bias", vec![kvrow], Fill::Rand(0.06)),
                ]);
            }
        }
        tensors.push(w(
            "attn_output.weight",
            vec![qrow, NE],
            fill_weight(opts.quant, 0.2),
        ));
        if opts.with_out_bias {
            tensors.push(w("attn_output.bias", vec![NE], Fill::Rand(0.05)));
        }
        tensors.push(w(
            "ffn_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 3 + 2)),
        ));
        tensors.extend([
            w(
                "ffn_gate.weight",
                vec![NE, N_FF],
                fill_weight(opts.quant, 0.25),
            ),
            w(
                "ffn_up.weight",
                vec![NE, N_FF],
                fill_weight(opts.quant, 0.25),
            ),
            w(
                "ffn_down.weight",
                vec![N_FF, NE],
                fill_weight(opts.quant, 0.2),
            ),
        ]);
        if opts.with_ffn_bias {
            tensors.extend([
                w("ffn_gate.bias", vec![N_FF], Fill::Rand(0.05)),
                w("ffn_up.bias", vec![N_FF], Fill::Rand(0.05)),
                w("ffn_down.bias", vec![NE], Fill::Rand(0.05)),
            ]);
        }
    }

    SyntheticModel { meta, tensors }
}

fn load_cpu(tag: &str, model: &SyntheticModel) -> SeamModel {
    let tmp = TempGguf::write(tag, model);
    let mut cfg = infr_testkit::env_device_config();
    cfg.kernels.cpu.reference = true;
    SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(cfg)).expect("load cpu model")
}

fn embed_with(tag: &str, model: &SyntheticModel, tokens: &[u32]) -> Vec<f32> {
    load_cpu(tag, model).embed_ids(tokens).expect("embed_ids")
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
        .unwrap_or_else(|| panic!("missing tensor {name}"));
    t.fill = Fill::Exact(vec![v; t.shape.iter().product()]);
    m
}

fn assert_unit_norm_len(v: &[f32], want_len: usize, label: &str) {
    assert_eq!(v.len(), want_len, "{label}: length");
    assert!(v.iter().all(|x| x.is_finite()), "{label}: non-finite");
    let norm: f64 = v
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    assert!(
        (norm - 1.0).abs() < 1e-5,
        "{label}: expected unit L2 norm, got {norm}"
    );
}

#[test]
fn gemma_embed_and_llama_embed_refuse_ep_and_text_generation() {
    let models = [
        (
            "ge-refuse",
            gemma_embedding_model(GemmaEmbedOpts::default()),
        ),
        (
            "ge2-refuse",
            gemma_embedding2_model(GemmaEmbed2Opts::default()),
        ),
        ("le-refuse", llama_embed_model(LlamaEmbedOpts::default())),
        (
            "le-causal-refuse",
            llama_embed_model(LlamaEmbedOpts {
                causal: Some(true),
                ..Default::default()
            }),
        ),
    ];
    for (tag, spec) in models {
        let model = load_cpu(tag, &spec);
        for be in ["cpu", "vulkan", "metal"] {
            assert!(
                infr_llama::seam::refuse_unimplemented_arch_on(model.config(), be).is_ok(),
                "{tag} on {be}"
            );
        }
        assert!(
            infr_llama::seam::refuse_unimplemented_arch_on(model.config(), "expert_parallel")
                .is_err(),
            "{tag} must refuse expert_parallel"
        );
        let prompt = format!("{}{}", token_text(3), token_text(4));
        let gen_err = model
            .generate_cpu(&prompt, 1, None, |_| {})
            .expect_err("text generation must refuse embedding-only encoder");
        assert!(
            format!("{gen_err:#}").contains("embedding-only encoder"),
            "{tag} gen err: {gen_err:#}"
        );
    }
}

#[test]
fn bidirectional_and_symmetric_swa_bounds_behave_as_specified() {
    // 1. gemma-embedding & gemma-embedding2: CLS pooling row 0 must depend on later tokens.
    let ge_cls = load_cpu(
        "ge-bidir-cls",
        &gemma_embedding_model(GemmaEmbedOpts {
            pooling_type: Some(2),
            ..Default::default()
        }),
    );
    let diff_ge = max_abs_diff(
        &ge_cls.embed_ids(&[4, 9, 15, 22]).unwrap(),
        &ge_cls.embed_ids(&[4, 9, 15, 37]).unwrap(),
    );
    assert!(diff_ge > 1e-3, "gemma-embedding CLS not bidirectional");

    let ge2_cls = load_cpu(
        "ge2-bidir-cls",
        &gemma_embedding2_model(GemmaEmbed2Opts {
            pooling_type: Some(2),
            ..Default::default()
        }),
    );
    let diff_ge2 = max_abs_diff(
        &ge2_cls.embed_ids(&[4, 9, 15, 22]).unwrap(),
        &ge2_cls.embed_ids(&[4, 9, 15, 37]).unwrap(),
    );
    assert!(diff_ge2 > 1e-3, "gemma-embedding2 CLS not bidirectional");

    // 2. Symmetric SWA window boundary check: 1-layer SWA-only gemma-embedding with window = 2
    //    (half = 1, so token 0 attends only [0, 1]). Changing token 1 MUST move CLS (row 0),
    //    while changing token 2 MUST NOT move CLS (row 0).
    let swa_only = load_cpu(
        "ge-swa-boundary",
        &gemma_embedding_model(GemmaEmbedOpts {
            n_layer: 1,
            swa_window: 2,
            swa_pattern: 6,
            pooling_type: Some(2),
            ..Default::default()
        }),
    );
    let base = swa_only.embed_ids(&[4, 9, 15, 22]).unwrap();
    let in_win = swa_only.embed_ids(&[4, 18, 15, 22]).unwrap();
    let out_win = swa_only.embed_ids(&[4, 9, 44, 51]).unwrap();
    assert!(
        max_abs_diff(&base, &in_win) > 1e-3,
        "symmetric SWA failed to include future neighbor at +1"
    );
    assert!(
        max_abs_diff(&base, &out_win) < 1e-6,
        "symmetric SWA leaked keys past +window/2: diff={:e}",
        max_abs_diff(&base, &out_win)
    );

    // 3. llama-embed: causal=false is bidirectional (changing last token moves row 0);
    //    causal omitted (defaults to true) is strictly causal (changing last token leaves row 0 identical).
    let le_bidir = load_cpu(
        "le-bidir",
        &llama_embed_model(LlamaEmbedOpts {
            causal: Some(false),
            pooling_type: Some(2),
            ..Default::default()
        }),
    );
    let diff_le_bidir = max_abs_diff(
        &le_bidir.embed_ids(&[4, 9, 15, 22]).unwrap(),
        &le_bidir.embed_ids(&[4, 9, 15, 37]).unwrap(),
    );
    assert!(
        diff_le_bidir > 1e-3,
        "non-causal llama-embed not bidirectional"
    );

    let le_causal = load_cpu(
        "le-causal",
        &llama_embed_model(LlamaEmbedOpts {
            causal: None,
            pooling_type: Some(2),
            ..Default::default()
        }),
    );
    let diff_le_causal = max_abs_diff(
        &le_causal.embed_ids(&[4, 9, 15, 22]).unwrap(),
        &le_causal.embed_ids(&[4, 9, 15, 37]).unwrap(),
    );
    assert!(
        diff_le_causal < 1e-6,
        "causal llama-embed leaked future token into row 0: diff={diff_le_causal:e}"
    );
}

#[test]
fn ablations_verify_dense_heads_ple_scale_and_biases_are_live() {
    let prompt = [3, 11, 5, 40, 27, 8];

    // gemma-embedding dense_2 + dense_3 ablation
    let ge_dense = gemma_embedding_model(GemmaEmbedOpts {
        fused_qkv: true,
        with_qkv_bias: true,
        with_dense_2: true,
        with_dense_3: true,
        ..Default::default()
    });
    let v_ge = embed_with("ge-ablate-base", &ge_dense, &prompt);
    assert_unit_norm_len(&v_ge, NE, "ge-ablate-base");
    for (label, m) in [
        ("dense_2", with_constant(&ge_dense, "dense_2.weight", 0.05)),
        ("dense_3", with_constant(&ge_dense, "dense_3.weight", 0.05)),
        (
            "attn_qkv.bias",
            with_constant(&ge_dense, "blk.0.attn_qkv.bias", 0.0),
        ),
    ] {
        let moved = max_abs_diff(&v_ge, &embed_with(&format!("ge-abl-{label}"), &m, &prompt));
        assert!(moved > 1e-3, "gemma-embedding ablation {label}: {moved:e}");
    }

    // gemma-embedding2 PLE projection, layer_output_scale, and output.weight ablation
    let ge2_base = gemma_embedding2_model(GemmaEmbed2Opts::default());
    let v_ge2 = embed_with("ge2-ablate-base", &ge2_base, &prompt);
    assert_unit_norm_len(&v_ge2, 24, "ge2-ablate-base");
    for (label, m) in [
        (
            "per_layer_model_proj",
            with_constant(&ge2_base, "per_layer_model_proj.weight", 0.0),
        ),
        (
            "per_layer_proj_norm",
            with_constant(&ge2_base, "per_layer_proj_norm.weight", 1.0),
        ),
        (
            "inp_gate",
            with_constant(&ge2_base, "blk.0.inp_gate.weight", 0.0),
        ),
        (
            "layer_output_scale",
            with_constant(&ge2_base, "blk.0.layer_output_scale.weight", 1.0),
        ),
        ("output", with_constant(&ge2_base, "output.weight", 0.05)),
    ] {
        let moved = max_abs_diff(
            &v_ge2,
            &embed_with(&format!("ge2-abl-{label}"), &m, &prompt),
        );
        assert!(moved > 1e-3, "gemma-embedding2 ablation {label}: {moved:e}");
    }

    // llama-embed biases + rope_freqs ablation
    let le_base = llama_embed_model(LlamaEmbedOpts {
        causal: Some(false),
        fused_qkv: true,
        with_qkv_bias: true,
        with_out_bias: true,
        with_ffn_bias: true,
        with_rope_freqs: true,
        pooling_type: Some(1),
        ..Default::default()
    });
    let v_le = embed_with("le-ablate-base", &le_base, &prompt);
    assert_unit_norm_len(&v_le, NE, "le-ablate-base");
    for (label, m) in [
        (
            "attn_qkv.bias",
            with_constant(&le_base, "blk.0.attn_qkv.bias", 0.0),
        ),
        (
            "attn_output.bias",
            with_constant(&le_base, "blk.0.attn_output.bias", 0.0),
        ),
        (
            "ffn_gate.bias",
            with_constant(&le_base, "blk.0.ffn_gate.bias", 0.0),
        ),
        (
            "ffn_up.bias",
            with_constant(&le_base, "blk.0.ffn_up.bias", 0.0),
        ),
        (
            "ffn_down.bias",
            with_constant(&le_base, "blk.0.ffn_down.bias", 0.0),
        ),
        (
            "rope_freqs",
            with_constant(&le_base, "rope_freqs.weight", 1.0),
        ),
    ] {
        let moved = max_abs_diff(&v_le, &embed_with(&format!("le-abl-{label}"), &m, &prompt));
        assert!(moved > 1e-3, "llama-embed ablation {label}: {moved:e}");
    }

    // Unsupported pooling modes & causal llama-embed session smoke test.
    for (tag, raw) in [("ge-pool-none", 0), ("ge2-pool-rank", 4)] {
        let spec = if tag.starts_with("ge2") {
            gemma_embedding2_model(GemmaEmbed2Opts {
                pooling_type: Some(raw),
                ..Default::default()
            })
        } else {
            gemma_embedding_model(GemmaEmbedOpts {
                pooling_type: Some(raw),
                ..Default::default()
            })
        };
        let err = load_cpu(tag, &spec)
            .embed_ids(&[3, 4])
            .expect_err("none/rank pooling refused");
        assert!(err.downcast_ref::<EmbeddingsUnsupported>().is_some());
    }

    let causal_model = load_cpu(
        "le-causal-sess",
        &llama_embed_model(LlamaEmbedOpts {
            causal: Some(true),
            pooling_type: Some(3),
            ..Default::default()
        }),
    );
    let expected = causal_model.embed_ids(&prompt).expect("causal embed");
    let mut chat = CpuDenseChat::new(causal_model);
    let (got, _) = chat
        .embed_ids_with_stats(&prompt, None)
        .expect("chat embed");
    assert!(max_abs_diff(&expected, &got) < 1e-6);
}

#[test]
fn gemma_embed_and_llama_embed_match_llama_embedding_when_installed() {
    let bin = std::env::var_os("PATH").and_then(|path_var| {
        std::env::split_paths(&path_var)
            .map(|d| d.join("llama-embedding"))
            .find(|p| p.is_file())
    });
    let Some(bin) = bin else {
        infr_testkit::note_skip(
            &"NOT RUN gemma_embed_and_llama_embed_match_llama_embedding_when_installed: llama-embedding not on PATH",
        );
        return;
    };

    let prompt_ids: Vec<u32> = vec![3, 11, 5, 40, 27, 8, 19, 31];
    let prompt_text: String = prompt_ids.iter().map(|&id| token_text(id)).collect();

    let cases: [(&str, &str, bool, usize, SyntheticModel); 7] = [
        (
            "ge-llama-split",
            "mean",
            false,
            NE,
            gemma_embedding_model(GemmaEmbedOpts::default()),
        ),
        (
            "ge-llama-dense-fused-bias",
            "mean",
            false,
            NE,
            gemma_embedding_model(GemmaEmbedOpts {
                fused_qkv: true,
                with_qkv_bias: true,
                with_dense_2: true,
                with_dense_3: true,
                ..Default::default()
            }),
        ),
        (
            "ge-llama-q8",
            "mean",
            true,
            NE,
            gemma_embedding_model(GemmaEmbedOpts {
                with_dense_2: true,
                with_dense_3: true,
                dense_2_out: 64,
                quant: true,
                ..Default::default()
            }),
        ),
        (
            "ge2-llama-out",
            "mean",
            false,
            24,
            gemma_embedding2_model(GemmaEmbed2Opts {
                n_layer: 6,
                ..Default::default()
            }),
        ),
        (
            "ge2-llama-q8",
            "mean",
            true,
            24,
            gemma_embedding2_model(GemmaEmbed2Opts {
                n_layer: 6,
                n_embd_per_layer: 32,
                quant: true,
                ..Default::default()
            }),
        ),
        (
            "le-llama-bidir-bias",
            "mean",
            false,
            NE,
            llama_embed_model(LlamaEmbedOpts {
                causal: Some(false),
                fused_qkv: true,
                with_qkv_bias: true,
                with_out_bias: true,
                with_ffn_bias: true,
                with_rope_freqs: true,
                pooling_type: Some(1),
                ..Default::default()
            }),
        ),
        (
            "le-llama-causal-q8",
            "last",
            true,
            NE,
            llama_embed_model(LlamaEmbedOpts {
                causal: Some(true),
                pooling_type: Some(3),
                quant: true,
                ..Default::default()
            }),
        ),
    ];

    for (tag, pool_flag, quant, want_len, model_spec) in cases {
        let tmp = TempGguf::write(tag, &model_spec);
        let output = std::process::Command::new(&bin)
            .arg("-m")
            .arg(tmp.path())
            .arg("--no-warmup")
            .arg("-p")
            .arg(&prompt_text)
            .arg("--pooling")
            .arg(pool_flag)
            .arg("--embd-normalize")
            .arg("2")
            .arg("--embd-output-format")
            .arg("array")
            .arg("-fa")
            .arg("off")
            .arg("--device")
            .arg("none")
            .output()
            .expect("invoke llama-embedding");
        assert!(
            output.status.success(),
            "{tag}: llama-embedding failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        let arr: Vec<Vec<f32>> = serde_json::from_str(stdout.trim())
            .unwrap_or_else(|e| panic!("{tag}: parse llama-embedding json: {e}\nstdout={stdout}"));
        let llama_vec = arr.first().expect("llama-embedding empty output");

        let mut cfg = infr_testkit::env_device_config();
        cfg.kernels.cpu.reference = !quant;
        let infr_model =
            SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(cfg)).expect("load");
        let encoded = infr_model
            .encode_for_embedding(&prompt_text)
            .expect("encode");
        assert_eq!(encoded, prompt_ids, "{tag}: tokenizer mismatch");
        let infr_vec = infr_model.embed(&prompt_text).expect("infr embed");
        assert_unit_norm_len(&infr_vec, want_len, tag);

        let err = max_abs_diff(&infr_vec, llama_vec);
        let dot: f64 = infr_vec
            .iter()
            .zip(llama_vec.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        println!("{tag}: vs llama-embedding max_abs_diff={err:e} cosine={dot:.9}");
        let (max_err, min_dot) = if quant {
            (1e-2, 0.999)
        } else if tag.starts_with("le-") {
            (1e-5, 0.999_999)
        } else {
            // llama.cpp's ggml-cpu evaluates GeLU through an f16 lookup table (`ggml_table_gelu_f16`),
            // so 6 GeGLU layers accumulate ~1e-4 difference while keeping cosine > 0.999999.
            (5e-4, 0.999_99)
        };
        assert!(
            err < max_err && dot > min_dot,
            "{tag}: diverges from llama-embedding (max_abs_diff={err:e}, cosine={dot})"
        );
    }
}

/// End-to-end Vulkan-vs-CPU embedding parity for `gemma-embedding`, `gemma-embedding2`, and
/// `llama-embed` across F32 and Q8_0 weights, bidirectional SWA + global layers, `dense_2` /
/// `dense_3` projections, `output.weight` projection, causal vs bidirectional `llama-embed`, and
/// Mean/Cls/Last pooling + L2 norm.
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn gemma_embed_and_llama_embed_vulkan_matches_cpu() {
    let Some(_vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let prompt_ids = [3u32, 7, 11, 19, 23, 5];
    let cases = [
        (
            "ge-vk-f32-dense23-mean",
            false,
            NE,
            gemma_embedding_model(GemmaEmbedOpts {
                fused_qkv: true,
                with_qkv_bias: true,
                with_dense_2: true,
                with_dense_3: true,
                pooling_type: Some(1),
                ..Default::default()
            }),
        ),
        (
            "ge-vk-q8-dense2-cls",
            true,
            48,
            gemma_embedding_model(GemmaEmbedOpts {
                with_dense_2: true,
                with_dense_3: false,
                dense_2_out: 48,
                pooling_type: Some(2),
                quant: true,
                ..Default::default()
            }),
        ),
        (
            "ge2-vk-f32-proj-mean",
            false,
            24,
            gemma_embedding2_model(GemmaEmbed2Opts {
                n_layer: 6,
                n_embd_per_layer: 32,
                ..Default::default()
            }),
        ),
        (
            "ge2-vk-q8-proj-mean",
            true,
            24,
            gemma_embedding2_model(GemmaEmbed2Opts {
                n_layer: 6,
                n_embd_per_layer: 32,
                quant: true,
                ..Default::default()
            }),
        ),
        (
            "le-vk-f32-bidir-mean",
            false,
            NE,
            llama_embed_model(LlamaEmbedOpts {
                causal: Some(false),
                fused_qkv: true,
                with_qkv_bias: true,
                with_out_bias: true,
                with_ffn_bias: true,
                with_rope_freqs: true,
                pooling_type: Some(1),
                ..Default::default()
            }),
        ),
        (
            "le-vk-q8-causal-last",
            true,
            NE,
            llama_embed_model(LlamaEmbedOpts {
                causal: Some(true),
                pooling_type: Some(3),
                quant: true,
                ..Default::default()
            }),
        ),
    ];

    for (tag, quant, want_len, spec) in cases {
        let tmp = TempGguf::write(tag, &spec);
        let mut cfg = infr_testkit::env_device_config();
        cfg.kernels.cpu.reference = !quant;
        let model = SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(cfg)).expect("load");
        let cpu_vec = model.embed_ids(&prompt_ids).expect("cpu embed");
        assert_unit_norm_len(&cpu_vec, want_len, tag);

        let mut sess = model.vulkan_session_default().expect("vulkan session");
        let (vk_vec, _) = model
            .embed_vulkan_session_ids(&mut sess, &prompt_ids, None)
            .expect("vulkan embed");
        assert_unit_norm_len(&vk_vec, want_len, tag);

        let err = max_abs_diff(&cpu_vec, &vk_vec);
        let dot: f64 = cpu_vec
            .iter()
            .zip(&vk_vec)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        println!("{tag}: vk vs cpu max_abs_diff={err:e} cosine={dot:.9}");
        // Default Vulkan Q8_0 runs fused `-DQ8` producers + int8-activation dp4a matmuls
        // (`mmv_mrow`/`mmq`), which carries ~1-2% int8 activation quantization noise vs CPU.
        let (max_err, min_dot) = if quant {
            (2.5e-2, 0.998)
        } else {
            (5e-4, 0.999_99)
        };
        assert!(
            err < max_err && dot > min_dot,
            "{tag}: vulkan diverges from cpu (max_abs_diff={err:e}, cosine={dot})"
        );
    }
}

/// `infr serve` on Vulkan: the parallel engine starts on a causal and on bidirectional
/// embedding-only models, both its slots embed, and the serialised Vulkan chat warms up too.
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn gemma_embed_and_llama_embed_serve_two_parallel_slots() {
    let Some(_vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let llama = |causal, pooling_type| {
        llama_embed_model(LlamaEmbedOpts {
            causal: Some(causal),
            pooling_type: Some(pooling_type),
            ..Default::default()
        })
    };
    let cases = [
        ("le-par-causal-last", false, llama(true, 3)),
        ("le-par-bidir-mean", false, llama(false, 1)),
        (
            "ge-par-q8-cls",
            true,
            gemma_embedding_model(GemmaEmbedOpts {
                with_dense_2: true,
                pooling_type: Some(2),
                quant: true,
                ..Default::default()
            }),
        ),
        (
            "ge2-par-f32-mean",
            false,
            gemma_embedding2_model(GemmaEmbed2Opts {
                n_layer: 6,
                n_embd_per_layer: 32,
                ..Default::default()
            }),
        ),
    ];
    for (tag, quant, spec) in cases {
        parallel_embed::two_slots_embed_like_the_cpu(tag, &spec, quant);
        let tmp = TempGguf::write(tag, &spec);
        let cfg = std::sync::Arc::new(infr_testkit::env_device_config());
        let model = SeamModel::load_with(tmp.path(), None, cfg).expect("load");
        infr_llama::chat::DenseSeamChat::new(model)
            .warmup()
            .expect("serialised Vulkan warmup");
    }
}

/// End-to-end Metal-vs-CPU embedding parity for `llama-embed` across bidirectional Mean (F32
/// with biases and `rope_freqs`) and causal Last (Q8_0) modes.
#[cfg(metal_backend)]
#[test]
fn llama_embed_metal_matches_cpu() {
    if infr_metal::MetalBackend::new().is_err() {
        infr_testkit::note_skip(&"no Metal GPU available");
        return;
    }
    let prompt_ids = [3u32, 7, 11, 19, 23, 5];
    let cases = [
        (
            "le-mtl-f32-bidir-mean",
            false,
            false,
            llama_embed_model(LlamaEmbedOpts {
                causal: Some(false),
                fused_qkv: true,
                with_qkv_bias: true,
                with_out_bias: true,
                with_ffn_bias: true,
                with_rope_freqs: true,
                pooling_type: Some(1),
                ..Default::default()
            }),
        ),
        (
            "le-mtl-q8-causal-last",
            true,
            true,
            llama_embed_model(LlamaEmbedOpts {
                causal: Some(true),
                pooling_type: Some(3),
                quant: true,
                ..Default::default()
            }),
        ),
    ];

    for (tag, quant, is_causal, spec) in cases {
        let tmp = TempGguf::write(tag, &spec);
        let mut cfg = infr_testkit::env_device_config();
        cfg.kernels.cpu.reference = !quant;
        let model = SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(cfg)).expect("load");
        let cpu_vec = model.embed_ids(&prompt_ids).expect("cpu embed");
        assert_unit_norm_len(&cpu_vec, NE, tag);

        let mut sess = model.metal_session(128).expect("metal session");
        sess.observe_dispatches(true);
        let (mtl_vec, _) = model
            .embed_metal_session_ids(&mut sess, &prompt_ids, None)
            .expect("metal embed");
        assert_unit_norm_len(&mtl_vec, NE, tag);
        let kernels = sess.dispatched_kernel_names();
        if is_causal {
            assert!(
                kernels
                    .iter()
                    .any(|k| k.starts_with("attn") || k.starts_with("attention_")),
                "{tag}: expected causal Metal attention kernel, got {kernels:?}"
            );
        } else {
            assert!(
                kernels.iter().any(|k| k.starts_with("attention_canvas")),
                "{tag}: expected bidirectional Metal canvas attention kernel, got {kernels:?}"
            );
        }
        assert!(
            kernels.iter().any(|k| k.starts_with("linear")),
            "{tag}: expected Metal linear kernel, got {kernels:?}"
        );
        assert!(
            kernels.iter().any(|k| k.starts_with("rope_")),
            "{tag}: expected Metal RoPE kernel, got {kernels:?}"
        );

        let err = max_abs_diff(&cpu_vec, &mtl_vec);
        let dot: f64 = cpu_vec
            .iter()
            .zip(&mtl_vec)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        println!("{tag}: mtl vs cpu max_abs_diff={err:e} cosine={dot:.9}");
        let (max_err, min_dot) = if quant {
            (2.5e-2, 0.998)
        } else {
            (5e-4, 0.999_99)
        };
        assert!(
            err < max_err && dot > min_dot,
            "{tag}: metal diverges from cpu (max_abs_diff={err:e}, cosine={dot})"
        );
    }
}

/// `infr serve` warms the Metal chat up before it listens, an embedding-only model's included.
#[cfg(metal_backend)]
#[test]
fn llama_embed_metal_chat_warms_up() {
    if infr_metal::MetalBackend::new().is_err() {
        infr_testkit::note_skip(&"no Metal GPU available");
        return;
    }
    for causal in [false, true] {
        let spec = llama_embed_model(LlamaEmbedOpts {
            causal: Some(causal),
            ..Default::default()
        });
        let tmp = TempGguf::write("le-mtl-warmup", &spec);
        let cfg = std::sync::Arc::new(infr_testkit::env_device_config());
        let model = SeamModel::load_with(tmp.path(), None, cfg).expect("load");
        infr_llama::chat::MetalSeamChat::new(model)
            .warmup()
            .expect("metal warmup");
    }
}
