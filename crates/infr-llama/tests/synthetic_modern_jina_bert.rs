//! Synthetic-GGUF harness for `modern-bert`, `jina-bert-v2`, and `jina-bert-v3`
//! (`llama.cpp/src/models/modern-bert.cpp`, `jina-bert-v2.cpp`, `jina-bert-v3.cpp`, and `bert.cpp`):
//! - `modern-bert`: bidirectional alternating symmetric SWA + global attention, optional layer-0
//!   `attn_norm.weight`, biasless LayerNorm, `rope.freq_base_swa`, fused `2 * n_ff` FFN with
//!   `hidden_activation` (`GeluErf` default, `Gelu`, `Silu`), pooling & L2 normalization.
//! - `jina-bert-v2`: NoPE, bidirectional ALiBi (including non-power-of-2 head counts), optional
//!   full-projection `attn_q_norm`/`attn_k_norm`, optional `attn_norm_2` re-adding layer input,
//!   split/fused/ungated FFN variants, `token_types.weight`, pooling & L2 normalization.
//! - `jina-bert-v3`: NEOX RoPE, ungated GELU FFN, optional `token_types.weight` and biases,
//!   pooling & L2 normalization.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_modern_jina_bert --locked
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
const N_HEAD: usize = 4;
const HD: usize = 8;
const N_FF: usize = 64;
const VOCAB: usize = 64;
const NORM_EPS_BERT: f32 = 1.0e-12;
const NORM_EPS_MODERN: f32 = 1.0e-5;

fn varied_gain(n: usize, phase: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.7 + 0.25 * (((i * 7 + phase) % 11) as f32 - 5.0) / 5.0)
        .collect()
}

fn fill_weight(quant: bool, scale: f32) -> Fill {
    if quant {
        Fill::Quant(DType::Q8_0)
    } else {
        Fill::Rand(scale)
    }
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
        ("tokenizer.ggml.token_type_count".into(), Meta::U32(2)),
    ]
}

#[derive(Clone)]
struct ModernBertOpts {
    n_layer: usize,
    swa_window: Option<u32>,
    swa_pattern: Option<Vec<bool>>,
    swa_rope_theta: Option<f32>,
    hidden_activation: Option<&'static str>,
    with_layer0_attn_norm: bool,
    pooling_type: Option<u32>,
    quant: bool,
}

impl Default for ModernBertOpts {
    fn default() -> Self {
        Self {
            n_layer: 4,
            swa_window: Some(4),
            swa_pattern: None,
            swa_rope_theta: Some(10000.0),
            hidden_activation: None,
            with_layer0_attn_norm: false,
            pooling_type: Some(1),
            quant: false,
        }
    }
}

fn modern_bert_model(opts: &ModernBertOpts) -> SyntheticModel {
    let arch = "modern-bert";
    let k = |key: &str| format!("{arch}.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = vec![
        ("general.architecture".into(), Meta::Str(arch.into())),
        u("block_count", opts.n_layer),
        u("context_length", 64),
        u("embedding_length", NE),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", N_HEAD),
        u("attention.key_length", HD),
        u("attention.value_length", HD),
        u("rope.dimension_count", HD),
        u("feed_forward_length", N_FF),
        (k("rope.freq_base"), Meta::F32(160000.0)),
        (
            k("attention.layer_norm_epsilon"),
            Meta::F32(NORM_EPS_MODERN),
        ),
        (k("attention.causal"), Meta::Bool(false)),
    ];
    if let Some(w) = opts.swa_window {
        meta.push((k("attention.sliding_window"), Meta::U32(w)));
    }
    if let Some(pat) = &opts.swa_pattern {
        meta.push((
            k("attention.sliding_window_pattern"),
            Meta::BoolArr(pat.clone()),
        ));
    }
    if let Some(theta_swa) = opts.swa_rope_theta {
        meta.push((k("rope.freq_base_swa"), Meta::F32(theta_swa)));
    }
    if let Some(act) = opts.hidden_activation {
        meta.push((k("hidden_activation"), Meta::Str(act.into())));
    }
    if let Some(p) = opts.pooling_type {
        meta.push((k("pooling_type"), Meta::U32(p)));
    }
    meta.extend(common_tokenizer_meta());

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.45)),
        TensorSpec::new(
            "token_embd_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, 1)),
        ),
        TensorSpec::new(
            "output_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, 9)),
        ),
    ];

    for l in 0..opts.n_layer {
        let w = |name: &str, shape: Vec<usize>, fill: Fill| {
            TensorSpec::new(format!("blk.{l}.{name}"), shape, fill)
        };
        if l > 0 || opts.with_layer0_attn_norm {
            tensors.push(w(
                "attn_norm.weight",
                vec![NE],
                Fill::Exact(varied_gain(NE, l * 3 + 2)),
            ));
        }
        tensors.push(w(
            "attn_qkv.weight",
            vec![NE, 3 * NE],
            fill_weight(opts.quant, 0.22),
        ));
        tensors.push(w(
            "attn_output.weight",
            vec![NE, NE],
            fill_weight(opts.quant, 0.2),
        ));
        tensors.push(w(
            "ffn_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 5 + 4)),
        ));
        tensors.push(w(
            "ffn_up.weight",
            vec![NE, 2 * N_FF],
            fill_weight(opts.quant, 0.22),
        ));
        tensors.push(w(
            "ffn_down.weight",
            vec![N_FF, NE],
            fill_weight(opts.quant, 0.2),
        ));
    }
    SyntheticModel { meta, tensors }
}

#[derive(Clone, Copy)]
enum JinaV2Ffn {
    Split,
    Fused,
    Ungated,
}

#[derive(Clone, Copy)]
struct JinaOpts {
    v2: bool,
    n_layer: usize,
    ne: usize,
    n_head: usize,
    n_kv: usize,
    fused_qkv: bool,
    with_qkv_bias: bool,
    with_split_qkv_bias: bool,
    with_qk_norm: bool,
    with_qk_norm_bias: bool,
    with_attn_norm_2: bool,
    with_type_embd: bool,
    with_v3_biases: bool,
    v2_ffn: JinaV2Ffn,
    with_ffn_up_bias: bool,
    pooling_type: Option<u32>,
    quant: bool,
}

impl Default for JinaOpts {
    fn default() -> Self {
        Self {
            v2: true,
            n_layer: 2,
            ne: NE,
            n_head: N_HEAD,
            n_kv: N_HEAD,
            fused_qkv: false,
            with_qkv_bias: false,
            with_split_qkv_bias: true,
            with_qk_norm: false,
            with_qk_norm_bias: false,
            with_attn_norm_2: false,
            with_type_embd: true,
            with_v3_biases: false,
            v2_ffn: JinaV2Ffn::Split,
            with_ffn_up_bias: false,
            pooling_type: Some(1),
            quant: false,
        }
    }
}

fn jina_model(opts: JinaOpts) -> SyntheticModel {
    let arch = if opts.v2 {
        "jina-bert-v2"
    } else {
        "jina-bert-v3"
    };
    let k = |key: &str| format!("{arch}.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let ne = opts.ne;
    let hd = ne / opts.n_head;
    assert_eq!(opts.n_head * hd, ne);

    let mut meta = vec![
        ("general.architecture".into(), Meta::Str(arch.into())),
        u("block_count", opts.n_layer),
        u("context_length", 64),
        u("embedding_length", ne),
        u("attention.head_count", opts.n_head),
        u("attention.head_count_kv", opts.n_kv),
        u("attention.key_length", hd),
        u("attention.value_length", hd),
        u("feed_forward_length", N_FF),
        (k("attention.layer_norm_epsilon"), Meta::F32(NORM_EPS_BERT)),
        (k("attention.causal"), Meta::Bool(false)),
    ];
    if !opts.v2 {
        meta.push(u("rope.dimension_count", hd));
        meta.push((k("rope.freq_base"), Meta::F32(10000.0)));
    }
    if let Some(p) = opts.pooling_type {
        meta.push((k("pooling_type"), Meta::U32(p)));
    }
    meta.extend(common_tokenizer_meta());

    let qrow = opts.n_head * hd;
    let kvrow = opts.n_kv * hd;
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![ne, VOCAB], Fill::Rand(0.45)),
        TensorSpec::new(
            "token_embd_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, 1)),
        ),
        TensorSpec::new("token_embd_norm.bias", vec![ne], Fill::Rand(0.05)),
    ];
    if opts.with_type_embd {
        tensors.push(TensorSpec::new(
            "token_types.weight",
            vec![ne, 2],
            Fill::Rand(0.08),
        ));
    }

    for l in 0..opts.n_layer {
        let w = |name: &str, shape: Vec<usize>, fill: Fill| {
            TensorSpec::new(format!("blk.{l}.{name}"), shape, fill)
        };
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
            tensors.push(w("attn_qkv.bias", vec![qrow + 2 * kvrow], Fill::Rand(0.07)));
        }
        if opts.with_split_qkv_bias {
            tensors.push(w("attn_q.bias", vec![qrow], Fill::Rand(0.07)));
            tensors.push(w("attn_k.bias", vec![kvrow], Fill::Rand(0.07)));
            tensors.push(w("attn_v.bias", vec![kvrow], Fill::Rand(0.07)));
        }
        if opts.v2 && opts.with_qk_norm {
            tensors.push(w(
                "attn_q_norm.weight",
                vec![ne],
                Fill::Exact(varied_gain(ne, l * 7 + 1)),
            ));
            tensors.push(w(
                "attn_k_norm.weight",
                vec![kvrow],
                Fill::Exact(varied_gain(kvrow, l * 7 + 2)),
            ));
            if opts.with_qk_norm_bias {
                tensors.push(w("attn_q_norm.bias", vec![ne], Fill::Rand(0.06)));
                tensors.push(w("attn_k_norm.bias", vec![kvrow], Fill::Rand(0.06)));
            }
        }
        tensors.push(w(
            "attn_output.weight",
            vec![qrow, ne],
            fill_weight(opts.quant, 0.2),
        ));
        if opts.v2 || opts.with_v3_biases {
            tensors.push(w("attn_output.bias", vec![ne], Fill::Rand(0.06)));
        }
        tensors.push(w(
            "attn_output_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, l * 3 + 2)),
        ));
        tensors.push(w("attn_output_norm.bias", vec![ne], Fill::Rand(0.04)));
        if opts.v2 && opts.with_attn_norm_2 {
            tensors.push(w(
                "attn_norm_2.weight",
                vec![ne],
                Fill::Exact(varied_gain(ne, l * 3 + 5)),
            ));
            tensors.push(w("attn_norm_2.bias", vec![ne], Fill::Rand(0.05)));
        }

        if opts.v2 {
            match opts.v2_ffn {
                JinaV2Ffn::Split => {
                    tensors.push(w(
                        "ffn_gate.weight",
                        vec![ne, N_FF],
                        fill_weight(opts.quant, 0.22),
                    ));
                    tensors.push(w(
                        "ffn_up.weight",
                        vec![ne, N_FF],
                        fill_weight(opts.quant, 0.22),
                    ));
                    if opts.with_ffn_up_bias {
                        tensors.push(w("ffn_up.bias", vec![N_FF], Fill::Rand(0.05)));
                    }
                }
                JinaV2Ffn::Fused => {
                    tensors.push(w(
                        "ffn_up.weight",
                        vec![ne, 2 * N_FF],
                        fill_weight(opts.quant, 0.22),
                    ));
                    if opts.with_ffn_up_bias {
                        tensors.push(w("ffn_up.bias", vec![2 * N_FF], Fill::Rand(0.05)));
                    }
                }
                JinaV2Ffn::Ungated => {
                    tensors.push(w(
                        "ffn_up.weight",
                        vec![ne, N_FF],
                        fill_weight(opts.quant, 0.22),
                    ));
                    if opts.with_ffn_up_bias {
                        tensors.push(w("ffn_up.bias", vec![N_FF], Fill::Rand(0.05)));
                    }
                }
            }
            tensors.push(w(
                "ffn_down.weight",
                vec![N_FF, ne],
                fill_weight(opts.quant, 0.2),
            ));
            tensors.push(w("ffn_down.bias", vec![ne], Fill::Rand(0.05)));
        } else {
            tensors.push(w(
                "ffn_up.weight",
                vec![ne, N_FF],
                fill_weight(opts.quant, 0.22),
            ));
            tensors.push(w(
                "ffn_down.weight",
                vec![N_FF, ne],
                fill_weight(opts.quant, 0.2),
            ));
            if opts.with_v3_biases {
                tensors.push(w("ffn_up.bias", vec![N_FF], Fill::Rand(0.05)));
                tensors.push(w("ffn_down.bias", vec![ne], Fill::Rand(0.05)));
            }
        }
        tensors.push(w(
            "layer_output_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, l * 5 + 3)),
        ));
        tensors.push(w("layer_output_norm.bias", vec![ne], Fill::Rand(0.04)));
    }
    SyntheticModel { meta, tensors }
}

fn load_cpu(tag: &str, model: &SyntheticModel) -> SeamModel {
    let tmp = TempGguf::write(tag, model);
    let mut cfg = infr_testkit::env_device_config();
    cfg.kernels.cpu.reference = true;
    SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(cfg)).expect("load encoder")
}

fn embed_with(tag: &str, model: &SyntheticModel, tokens: &[u32]) -> Vec<f32> {
    load_cpu(tag, model).embed_ids(tokens).expect("embed_ids")
}

fn assert_unit_norm(v: &[f32], expected_dim: usize, label: &str) {
    assert_eq!(v.len(), expected_dim, "{label}: length");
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
fn modern_and_jina_bert_refuse_ep_backend_and_text_generation() {
    let fixtures = [
        ("mb-refuse", modern_bert_model(&ModernBertOpts::default())),
        ("jv2-refuse", jina_model(JinaOpts::default())),
        (
            "jv3-refuse",
            jina_model(JinaOpts {
                v2: false,
                with_split_qkv_bias: false,
                ..Default::default()
            }),
        ),
    ];
    for (tag, spec) in fixtures {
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
fn modern_and_jina_bert_attention_is_bidirectional_and_pooling_validates() {
    let cls_fixtures = [
        (
            "mb-bidir",
            modern_bert_model(&ModernBertOpts {
                pooling_type: Some(2),
                ..Default::default()
            }),
        ),
        (
            "jv2-bidir",
            jina_model(JinaOpts {
                pooling_type: Some(2),
                with_qk_norm: true,
                with_qk_norm_bias: true,
                with_attn_norm_2: true,
                v2_ffn: JinaV2Ffn::Fused,
                with_ffn_up_bias: true,
                ..Default::default()
            }),
        ),
        (
            "jv3-bidir",
            jina_model(JinaOpts {
                v2: false,
                fused_qkv: true,
                with_qkv_bias: true,
                with_split_qkv_bias: false,
                with_v3_biases: true,
                pooling_type: Some(2),
                ..Default::default()
            }),
        ),
    ];
    for (tag, spec) in cls_fixtures {
        let model = load_cpu(tag, &spec);
        let v_a = model.embed_ids(&[4, 9, 15, 22]).expect("embed A");
        let v_b = model.embed_ids(&[4, 9, 15, 37]).expect("embed B");
        assert_unit_norm(&v_a, NE, tag);
        assert_unit_norm(&v_b, NE, tag);
        let diff = max_abs_diff(&v_a, &v_b);
        assert!(
            diff > 1e-3,
            "{tag}: changing the last token did not move token 0 CLS embedding ({diff:e}); attention is not bidirectional"
        );
    }

    for (tag, raw) in [("mb-pool-none", 0), ("mb-pool-rank", 4)] {
        let model = load_cpu(
            tag,
            &modern_bert_model(&ModernBertOpts {
                pooling_type: Some(raw),
                ..Default::default()
            }),
        );
        let err = model
            .embed_ids(&[3, 4])
            .expect_err("none/rank pooling must be refused");
        assert!(err.downcast_ref::<EmbeddingsUnsupported>().is_some());
    }

    let mb_mean = load_cpu(
        "mb-chat-mean",
        &modern_bert_model(&ModernBertOpts::default()),
    );
    let direct = mb_mean.embed_ids(&[3, 11, 5, 40]).expect("direct embed");
    let mut chat = CpuDenseChat::new(mb_mean);
    let (sess, cached) = chat
        .embed_ids_with_stats(&[3, 11, 5, 40], None)
        .expect("chat embed");
    assert_eq!(cached, 0);
    assert!(max_abs_diff(&direct, &sess) < 1e-6);
}

#[test]
fn modern_bert_symmetric_swa_bounds_activations_norm0_and_swa_rope_ablate() {
    // 1-layer SWA with swa_window = 2 allows each position i to attend [i-1, i+1].
    // With CLS pooling (token 0), changing token 1 moves CLS, whereas changing token 3 must not
    // move CLS when layer 0 is SWA — and MUST move CLS when layer 0 is global.
    let swa1 = load_cpu(
        "mb-swa-radius1",
        &modern_bert_model(&ModernBertOpts {
            n_layer: 1,
            swa_window: Some(2),
            swa_pattern: Some(vec![true]),
            with_layer0_attn_norm: true,
            pooling_type: Some(2),
            ..Default::default()
        }),
    );
    let base = [4, 9, 15, 22, 31];
    let near = [4, 27, 15, 22, 31];
    let far = [4, 9, 15, 37, 31];
    let v_base = swa1.embed_ids(&base).expect("base");
    let v_near = swa1.embed_ids(&near).expect("near");
    let v_far = swa1.embed_ids(&far).expect("far");
    assert!(
        max_abs_diff(&v_base, &v_near) > 1e-3,
        "neighbor inside symmetric window must move token 0"
    );
    assert!(
        max_abs_diff(&v_base, &v_far) < 1e-6,
        "token outside symmetric window moved token 0 in 1-layer SWA ({:e})",
        max_abs_diff(&v_base, &v_far)
    );

    let global1 = load_cpu(
        "mb-global-layer0",
        &modern_bert_model(&ModernBertOpts {
            n_layer: 1,
            swa_window: Some(2),
            swa_pattern: Some(vec![false]),
            with_layer0_attn_norm: true,
            pooling_type: Some(2),
            ..Default::default()
        }),
    );
    let gv_base = global1.embed_ids(&base).expect("g base");
    let gv_far = global1.embed_ids(&far).expect("g far");
    assert!(
        max_abs_diff(&gv_base, &gv_far) > 1e-3,
        "global layer 0 must attend outside SWA window"
    );

    // Ablations: hidden_activation (erf vs tanh vs silu), layer-0 attn_norm, and rope.freq_base_swa.
    let prompt = [3, 11, 5, 40, 27, 8];
    let v_erf = embed_with(
        "mb-act-erf",
        &modern_bert_model(&ModernBertOpts::default()),
        &prompt,
    );
    let v_tanh = embed_with(
        "mb-act-tanh",
        &modern_bert_model(&ModernBertOpts {
            hidden_activation: Some("gelu_pytorch_tanh"),
            ..Default::default()
        }),
        &prompt,
    );
    let v_silu = embed_with(
        "mb-act-silu",
        &modern_bert_model(&ModernBertOpts {
            hidden_activation: Some("silu"),
            ..Default::default()
        }),
        &prompt,
    );
    let v_norm0 = embed_with(
        "mb-with-norm0",
        &modern_bert_model(&ModernBertOpts {
            with_layer0_attn_norm: true,
            ..Default::default()
        }),
        &prompt,
    );
    let v_swa_theta = embed_with(
        "mb-swa-theta",
        &modern_bert_model(&ModernBertOpts {
            swa_rope_theta: Some(20.0),
            ..Default::default()
        }),
        &prompt,
    );
    let erf_tanh_diff = max_abs_diff(&v_erf, &v_tanh);
    println!("modern_bert ablations: erf_vs_tanh={erf_tanh_diff:e}");
    assert!(erf_tanh_diff > 1e-5, "erf vs tanh ({erf_tanh_diff:e})");
    assert!(max_abs_diff(&v_erf, &v_silu) > 1e-3, "erf vs silu");
    assert!(max_abs_diff(&v_erf, &v_norm0) > 1e-3, "layer-0 attn_norm");
    let swa_theta_diff = max_abs_diff(&v_erf, &v_swa_theta);
    println!("modern_bert ablations: swa_theta_diff={swa_theta_diff:e}");
    assert!(
        swa_theta_diff > 1e-3,
        "rope.freq_base_swa ({swa_theta_diff:e})"
    );
}

#[test]
fn jina_bert_v2_alibi_qk_norm_norm2_and_ffn_variants_ablate() {
    let prompt = [3, 11, 5, 40, 27, 8];
    let v_split = embed_with(
        "jv2-ablate-split",
        &jina_model(JinaOpts::default()),
        &prompt,
    );
    let v_qk = embed_with(
        "jv2-ablate-qk",
        &jina_model(JinaOpts {
            with_qk_norm: true,
            with_qk_norm_bias: true,
            ..Default::default()
        }),
        &prompt,
    );
    let v_norm2 = embed_with(
        "jv2-ablate-n2",
        &jina_model(JinaOpts {
            with_attn_norm_2: true,
            ..Default::default()
        }),
        &prompt,
    );
    let v_fused_qkv = embed_with(
        "jv2-ablate-fqkv",
        &jina_model(JinaOpts {
            fused_qkv: true,
            with_qkv_bias: true,
            with_split_qkv_bias: false,
            v2_ffn: JinaV2Ffn::Fused,
            with_ffn_up_bias: true,
            ..Default::default()
        }),
        &prompt,
    );
    let v_ungated = embed_with(
        "jv2-ablate-ungated",
        &jina_model(JinaOpts {
            v2_ffn: JinaV2Ffn::Ungated,
            with_ffn_up_bias: true,
            ..Default::default()
        }),
        &prompt,
    );
    let v_qk_nobias = embed_with(
        "jv2-ablate-qk-nobias",
        &jina_model(JinaOpts {
            with_qk_norm: true,
            with_qk_norm_bias: false,
            ..Default::default()
        }),
        &prompt,
    );
    assert!(max_abs_diff(&v_split, &v_qk) > 1e-3, "attn_q/k_norm");
    assert!(
        max_abs_diff(&v_split, &v_qk_nobias) > 1e-3,
        "biasless attn_q/k_norm"
    );
    assert!(
        max_abs_diff(&v_qk, &v_qk_nobias) > 1e-3,
        "attn_q/k_norm bias"
    );
    assert!(max_abs_diff(&v_split, &v_norm2) > 1e-3, "attn_norm_2");
    assert!(
        max_abs_diff(&v_split, &v_fused_qkv) > 1e-3,
        "fused FFN / QKV"
    );
    assert!(max_abs_diff(&v_split, &v_ungated) > 1e-3, "ungated FFN");

    // Because jina-bert-v2 is NoPE, permuting key positions away from token 0 changes CLS
    // output solely via ALiBi distance bias.
    let v2_1layer = load_cpu(
        "jv2-alibi-perm",
        &jina_model(JinaOpts {
            n_layer: 1,
            pooling_type: Some(2),
            ..Default::default()
        }),
    );
    let cls_orig = v2_1layer.embed_ids(&[4, 9, 15, 22]).expect("cls orig");
    let cls_perm = v2_1layer.embed_ids(&[4, 22, 15, 9]).expect("cls perm");
    assert!(
        max_abs_diff(&cls_orig, &cls_perm) > 1e-3,
        "ALiBi must make CLS sensitive to key positions under NoPE"
    );
}

fn find_llama_embedding() -> Option<std::path::PathBuf> {
    std::env::var_os("PATH").and_then(|path_var| {
        std::env::split_paths(&path_var)
            .map(|d| d.join("llama-embedding"))
            .find(|p| p.is_file())
    })
}

fn run_llama_embedding_case(
    bin: &std::path::Path,
    tag: &str,
    pool_flag: &str,
    model_spec: &SyntheticModel,
    prompt_ids: &[u32],
    quant: bool,
    ne: usize,
) -> f32 {
    let prompt_text: String = prompt_ids.iter().map(|&id| token_text(id)).collect();
    let tmp = TempGguf::write(tag, model_spec);
    let mut stdout = String::new();
    let mut stderr = String::new();
    // Upstream `llama-embedding` uses an asynchronous `common_log` queue whose destructor can
    // occasionally flush empty stdout before process exit; `-t 1 --verbosity 0` minimizes queue
    // pressure and retrying empty-stdout exits keeps the oracle deterministic.
    for _ in 0..3 {
        let output = std::process::Command::new(bin)
            .arg("-m")
            .arg(tmp.path())
            .arg("--no-warmup")
            .arg("-t")
            .arg("1")
            .arg("--verbosity")
            .arg("0")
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
        stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        if !stdout.trim().is_empty() {
            break;
        }
    }
    let arr: Vec<Vec<f32>> = serde_json::from_str(stdout.trim()).unwrap_or_else(|e| {
        panic!("{tag}: parse llama-embedding json: {e}\nstdout={stdout}\nstderr={stderr}")
    });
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
    assert_unit_norm(&infr_vec, ne, tag);

    let err = max_abs_diff(&infr_vec, llama_vec);
    let dot: f64 = infr_vec
        .iter()
        .zip(llama_vec.iter())
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum();
    println!("{tag}: vs llama-embedding max_abs_diff={err:e} cosine={dot:.9}");
    let (max_err, min_dot) = if quant {
        (1.5e-2, 0.999)
    } else {
        (1e-4, 0.999_99)
    };
    assert!(
        err < max_err && dot > min_dot,
        "{tag}: diverges from llama-embedding (max_abs_diff={err:e}, cosine={dot})"
    );
    err
}

#[test]
fn modern_and_jina_bert_match_llama_embedding_when_installed() {
    let Some(bin) = find_llama_embedding() else {
        infr_testkit::note_skip(
            &"NOT RUN modern_and_jina_bert_match_llama_embedding_when_installed: llama-embedding not on PATH",
        );
        return;
    };

    let prompt_ids: Vec<u32> = vec![3, 11, 5, 40, 27, 8, 19, 31];

    let modern_cases = [
        ("mb-llama-erf", "mean", ModernBertOpts::default()),
        (
            "mb-llama-silu-cls",
            "cls",
            ModernBertOpts {
                hidden_activation: Some("silu"),
                with_layer0_attn_norm: true,
                swa_rope_theta: Some(50000.0),
                pooling_type: Some(2),
                ..Default::default()
            },
        ),
        (
            "mb-llama-tanh",
            "mean",
            ModernBertOpts {
                hidden_activation: Some("gelu_pytorch_tanh"),
                ..Default::default()
            },
        ),
        (
            "mb-llama-q8",
            "mean",
            ModernBertOpts {
                quant: true,
                ..Default::default()
            },
        ),
    ];
    for (tag, pool, opts) in modern_cases {
        run_llama_embedding_case(
            &bin,
            tag,
            pool,
            &modern_bert_model(&opts),
            &prompt_ids,
            opts.quant,
            NE,
        );
    }

    let jina_cases = [
        (
            "jv2-llama-6h-qknorm-norm2",
            "mean",
            JinaOpts {
                n_head: 6,
                n_kv: 6,
                ne: 48, // 6 heads => non-power-of-2 ALiBi slopes
                with_qk_norm: true,
                with_qk_norm_bias: true,
                with_attn_norm_2: true,
                v2_ffn: JinaV2Ffn::Split,
                with_ffn_up_bias: true,
                ..Default::default()
            },
        ),
        (
            "jv2-llama-fused-cls",
            "cls",
            JinaOpts {
                fused_qkv: true,
                with_qkv_bias: true,
                with_split_qkv_bias: false,
                with_qk_norm: false,
                v2_ffn: JinaV2Ffn::Fused,
                with_ffn_up_bias: true,
                pooling_type: Some(2),
                ..Default::default()
            },
        ),
        (
            "jv2-llama-ungated",
            "mean",
            JinaOpts {
                v2_ffn: JinaV2Ffn::Ungated,
                with_ffn_up_bias: true,
                ..Default::default()
            },
        ),
        (
            "jv2-llama-q8",
            "mean",
            JinaOpts {
                v2_ffn: JinaV2Ffn::Fused,
                with_attn_norm_2: true,
                quant: true,
                ..Default::default()
            },
        ),
        (
            "jv3-llama-split",
            "cls",
            JinaOpts {
                v2: false,
                with_split_qkv_bias: true,
                with_v3_biases: true,
                pooling_type: Some(2),
                ..Default::default()
            },
        ),
        (
            "jv3-llama-fused-no-tt",
            "mean",
            JinaOpts {
                v2: false,
                fused_qkv: true,
                with_qkv_bias: true,
                with_split_qkv_bias: false,
                with_type_embd: false,
                pooling_type: Some(1),
                ..Default::default()
            },
        ),
        (
            "jv3-llama-q8",
            "mean",
            JinaOpts {
                v2: false,
                with_split_qkv_bias: false,
                quant: true,
                ..Default::default()
            },
        ),
    ];
    for (tag, pool, opts) in jina_cases {
        run_llama_embedding_case(
            &bin,
            tag,
            pool,
            &jina_model(opts),
            &prompt_ids,
            opts.quant,
            opts.ne,
        );
    }
}

/// End-to-end Vulkan-vs-CPU embedding parity for `modern-bert`, `jina-bert-v2`, and
/// `jina-bert-v3` across F32 and Q8_0 weights, bidirectional SWA, non-power-of-two ALiBi,
/// NEOX RoPE, `GeluErf` / `Gelu` / `Silu` activations, and Mean/Cls/Last pooling + L2 norm.
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn modern_bert_and_jina_bert_vulkan_matches_cpu() {
    let Some(_vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let prompt_ids = [3u32, 7, 11, 19, 23, 5];
    let cases = [
        (
            "mb-vk-f32-gelu-erf-mean",
            false,
            NE,
            modern_bert_model(&ModernBertOpts::default()),
        ),
        (
            "mb-vk-q8-gelu-erf-cls",
            true,
            NE,
            modern_bert_model(&ModernBertOpts {
                quant: true,
                pooling_type: Some(2),
                with_layer0_attn_norm: true,
                ..Default::default()
            }),
        ),
        (
            "jv2-vk-f32-6h-qknorm-norm2-mean",
            false,
            48,
            jina_model(JinaOpts {
                n_head: 6,
                n_kv: 6,
                ne: 48,
                with_qk_norm: true,
                with_qk_norm_bias: true,
                with_attn_norm_2: true,
                v2_ffn: JinaV2Ffn::Split,
                with_ffn_up_bias: true,
                ..Default::default()
            }),
        ),
        (
            "jv2-vk-q8-fused-cls",
            true,
            NE,
            jina_model(JinaOpts {
                fused_qkv: true,
                with_qkv_bias: true,
                with_split_qkv_bias: false,
                with_attn_norm_2: true,
                v2_ffn: JinaV2Ffn::Fused,
                quant: true,
                pooling_type: Some(2),
                ..Default::default()
            }),
        ),
        // Separate gate and up weights of one dtype with no bias on either: what the fused
        // gate+up upload is chosen for, which jina-bert-v2 has no fused FFN to read.
        (
            "jv2-vk-f32-split-nobias-mean",
            false,
            NE,
            jina_model(JinaOpts::default()),
        ),
        (
            "jv2-vk-f32-ungated-last",
            false,
            NE,
            jina_model(JinaOpts {
                v2_ffn: JinaV2Ffn::Ungated,
                with_ffn_up_bias: true,
                pooling_type: Some(3),
                ..Default::default()
            }),
        ),
        (
            "jv3-vk-f32-fused-mean",
            false,
            NE,
            jina_model(JinaOpts {
                v2: false,
                fused_qkv: true,
                with_qkv_bias: true,
                with_split_qkv_bias: false,
                with_v3_biases: true,
                pooling_type: Some(1),
                ..Default::default()
            }),
        ),
        (
            "jv3-vk-q8-split-cls",
            true,
            NE,
            jina_model(JinaOpts {
                v2: false,
                with_split_qkv_bias: false,
                quant: true,
                pooling_type: Some(2),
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
        assert_unit_norm(&cpu_vec, want_len, tag);

        let mut sess = model.vulkan_session_default().expect("vulkan session");
        let (vk_vec, _) = model
            .embed_vulkan_session_ids(&mut sess, &prompt_ids, None)
            .expect("vulkan embed");
        assert_unit_norm(&vk_vec, want_len, tag);

        let err = max_abs_diff(&cpu_vec, &vk_vec);
        let dot: f64 = cpu_vec
            .iter()
            .zip(&vk_vec)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        println!("{tag}: vk vs cpu max_abs_diff={err:e} cosine={dot:.9}");
        // Default Vulkan Q8_0 runs fused `-DQ8` producers + int8-activation dp4a matmuls
        // (`mmv_mrow`/`mmq`), which carries ~1% int8 activation quantization noise vs CPU.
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

/// `infr serve` on Vulkan: the parallel engine starts on ModernBERT and Jina v2 and both its slots
/// embed.
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn modern_bert_and_jina_bert_serve_two_parallel_slots() {
    let Some(_vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let cases = [
        (
            "mb-par-f32-mean",
            modern_bert_model(&ModernBertOpts::default()),
        ),
        ("jv2-par-f32-mean", jina_model(JinaOpts::default())),
    ];
    for (tag, spec) in cases {
        parallel_embed::two_slots_embed_like_the_cpu(tag, &spec, false);
    }
}
