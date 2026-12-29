//! Synthetic-GGUF end-to-end tests for specialized speculative drafters (`eagle3`, `dflash`,
//! `gemma4-assistant`), multi-layer residual & shared-KV tap extraction, upfront compatibility
//! checks, and `SpecChat` auto-dispatch across CPU and Vulkan.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_drafter_spec --locked
//! cargo test -p infr-llama --test synthetic_drafter_spec --locked -- --ignored
//! ```

#[path = "support/llama_fixture.rs"]
mod llama_fixture;

use infr_core::tensor::DType;
#[cfg(not(target_os = "macos"))]
use infr_llama::chat::DenseSeamChat;
use infr_llama::chat::{ChatModel, CpuDenseChat, SpecChat};
use infr_llama::sampling::Sampler;
use infr_llama::seam::TargetTapSpec;
use infr_llama::seam::model::{CpuSession, CpuSpecTarget, SpecTarget, validate_specialized_draft};
use infr_llama::{EngineConfig, SeamModel};
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
use llama_fixture::{max_abs_diff, token_text};
use std::collections::HashMap;
use std::sync::Arc;

const NE: usize = 64;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const HD: usize = 32;
const HD_SWA: usize = 16;
const NFF: usize = 96;
const VOCAB: usize = 64;
const PROMPT_TOKENS: &[u32] = &[3, 11, 5, 40, 27, 8, 61, 14];

fn tokenizer_meta(vocab: usize) -> Vec<(String, Meta)> {
    vec![
        ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
        (
            "tokenizer.ggml.tokens".into(),
            Meta::StrArr(
                (0..vocab as u32)
                    .map(|i| token_text(i).to_string())
                    .collect(),
            ),
        ),
        ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
        ("tokenizer.ggml.eos_token_id".into(), Meta::U32(2)),
        ("tokenizer.ggml.add_bos_token".into(), Meta::Bool(false)),
    ]
}

fn i64_tensor(name: &str, vals: &[i64]) -> TensorSpec {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    TensorSpec::new(name, vec![vals.len()], Fill::Encoded(DType::I64, bytes))
}

fn greedy_cfg() -> Arc<EngineConfig> {
    let mut cfg = EngineConfig::default();
    cfg.sampling.temp = 0.0;
    cfg.sampling.ignore_eos = true;
    Arc::new(cfg)
}

fn synthetic_qwen3_target(n_layer: usize) -> SyntheticModel {
    let k = |key: &str| format!("qwen3.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = vec![
        ("general.architecture".into(), Meta::Str("qwen3".into())),
        u("block_count", n_layer),
        u("context_length", 128),
        u("embedding_length", NE),
        u("feed_forward_length", NFF),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", N_KV),
        u("attention.key_length", HD),
        u("attention.value_length", HD),
        u("rope.dimension_count", HD),
        (k("rope.freq_base"), Meta::F32(1.0e4)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-6)),
    ];
    meta.extend(tokenizer_meta(VOCAB));
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
    ];
    let w = |l: usize, name: &str, shape: Vec<usize>, fill: Fill| {
        TensorSpec::new(format!("blk.{l}.{name}.weight"), shape, fill)
    };
    for l in 0..n_layer {
        tensors.extend([
            w(l, "attn_norm", vec![NE], Fill::Gain),
            w(l, "ffn_norm", vec![NE], Fill::Gain),
            w(l, "attn_q_norm", vec![HD], Fill::Gain),
            w(l, "attn_k_norm", vec![HD], Fill::Gain),
            w(l, "attn_q", vec![NE, N_HEAD * HD], Fill::Rand(0.35)),
            w(l, "attn_k", vec![NE, N_KV * HD], Fill::Rand(0.35)),
            w(l, "attn_v", vec![NE, N_KV * HD], Fill::Rand(0.35)),
            w(l, "attn_output", vec![N_HEAD * HD, NE], Fill::Rand(0.2)),
            w(l, "ffn_gate", vec![NE, NFF], Fill::Rand(0.2)),
            w(l, "ffn_up", vec![NE, NFF], Fill::Rand(0.2)),
            w(l, "ffn_down", vec![NFF, NE], Fill::Rand(0.2)),
        ]);
    }
    SyntheticModel { meta, tensors }
}

fn synthetic_eagle3(
    target_layers: &[u32],
    tgt_ne: usize,
    draft_ne: usize,
    with_own_embd: bool,
    with_own_output: bool,
    d2t_vals: Option<&[i64]>,
    norm_before_fc: bool,
) -> SyntheticModel {
    let vocab = VOCAB;
    let (nh, nkv, hd, nff) = (4usize, 2, 16, 64);
    let k = |s: &str| format!("eagle3.{s}");
    let mut meta = vec![
        ("general.architecture".into(), Meta::Str("eagle3".into())),
        (k("block_count"), Meta::U32(1)),
        (k("context_length"), Meta::U32(128)),
        (k("embedding_length"), Meta::U32(draft_ne as u32)),
        (k("feed_forward_length"), Meta::U32(nff as u32)),
        (k("attention.head_count"), Meta::U32(nh as u32)),
        (k("attention.head_count_kv"), Meta::U32(nkv as u32)),
        (k("attention.key_length"), Meta::U32(hd as u32)),
        (k("attention.value_length"), Meta::U32(hd as u32)),
        (k("rope.dimension_count"), Meta::U32(hd as u32)),
        (k("rope.freq_base"), Meta::F32(500000.0)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1e-5)),
        (k("target_hidden_size"), Meta::U32(tgt_ne as u32)),
        (k("target_layers"), Meta::U32Arr(target_layers.to_vec())),
        (k("norm_before_fc"), Meta::Bool(norm_before_fc)),
        (k("norm_before_residual"), Meta::Bool(false)),
    ];
    meta.extend(tokenizer_meta(vocab));
    let out_vocab = d2t_vals.map_or(vocab, |d| d.len());
    let mut tensors = vec![
        TensorSpec::new("fc.weight", vec![3 * tgt_ne, draft_ne], Fill::Rand(0.2)),
        TensorSpec::new("output_norm.weight", vec![draft_ne], Fill::Gain),
        TensorSpec::new("blk.0.attn_norm.weight", vec![draft_ne], Fill::Gain),
        TensorSpec::new("blk.0.attn_norm_2.weight", vec![draft_ne], Fill::Gain),
        TensorSpec::new(
            "blk.0.attn_q.weight",
            vec![2 * draft_ne, nh * hd],
            Fill::Rand(0.2),
        ),
        TensorSpec::new(
            "blk.0.attn_k.weight",
            vec![2 * draft_ne, nkv * hd],
            Fill::Rand(0.2),
        ),
        TensorSpec::new(
            "blk.0.attn_v.weight",
            vec![2 * draft_ne, nkv * hd],
            Fill::Rand(0.2),
        ),
        TensorSpec::new(
            "blk.0.attn_output.weight",
            vec![nh * hd, draft_ne],
            Fill::Rand(0.2),
        ),
        TensorSpec::new("blk.0.ffn_norm.weight", vec![draft_ne], Fill::Gain),
        TensorSpec::new(
            "blk.0.ffn_gate.weight",
            vec![draft_ne, nff],
            Fill::Rand(0.2),
        ),
        TensorSpec::new("blk.0.ffn_up.weight", vec![draft_ne, nff], Fill::Rand(0.2)),
        TensorSpec::new(
            "blk.0.ffn_down.weight",
            vec![nff, draft_ne],
            Fill::Rand(0.2),
        ),
    ];
    if norm_before_fc {
        tensors.push(TensorSpec::new(
            "enc.output_norm.weight",
            vec![3 * tgt_ne],
            Fill::Gain,
        ));
    }
    if with_own_embd {
        tensors.push(TensorSpec::new(
            "token_embd.weight",
            vec![draft_ne, vocab],
            Fill::Rand(0.3),
        ));
    }
    if with_own_output {
        tensors.push(TensorSpec::new(
            "output.weight",
            vec![draft_ne, out_vocab],
            Fill::Rand(0.3),
        ));
    }
    if let Some(d2t) = d2t_vals {
        tensors.push(i64_tensor("d2t", d2t));
    }
    SyntheticModel { meta, tensors }
}

fn synthetic_dflash(
    target_layers: &[u32],
    ne: usize,
    with_own_embd: bool,
    with_own_output: bool,
) -> SyntheticModel {
    let (nl, nh, nkv, hd, nff) = (2usize, 4, 2, 16, 64);
    let k = |s: &str| format!("dflash.{s}");
    let mut meta = vec![
        ("general.architecture".into(), Meta::Str("dflash".into())),
        (k("block_count"), Meta::U32(nl as u32)),
        (k("context_length"), Meta::U32(128)),
        (k("embedding_length"), Meta::U32(ne as u32)),
        (k("feed_forward_length"), Meta::U32(nff as u32)),
        (k("attention.head_count"), Meta::U32(nh as u32)),
        (k("attention.head_count_kv"), Meta::U32(nkv as u32)),
        (k("attention.key_length"), Meta::U32(hd as u32)),
        (k("attention.value_length"), Meta::U32(hd as u32)),
        (k("rope.dimension_count"), Meta::U32(hd as u32)),
        (k("rope.freq_base"), Meta::F32(10000.0)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1e-5)),
        (k("target_layers"), Meta::U32Arr(target_layers.to_vec())),
        (k("attention.causal"), Meta::Bool(false)),
        (k("hidden_act"), Meta::Str("silu".into())),
        (k("block_size"), Meta::U32(5)),
        ("tokenizer.ggml.mask_token_id".into(), Meta::U32(1)),
    ];
    meta.extend(tokenizer_meta(VOCAB));
    let mut tensors = vec![
        TensorSpec::new(
            "fc.weight",
            vec![target_layers.len() * ne, ne],
            Fill::Rand(0.2),
        ),
        TensorSpec::new("enc.output_norm.weight", vec![ne], Fill::Gain),
        TensorSpec::new("output_norm.weight", vec![ne], Fill::Gain),
    ];
    if with_own_embd {
        tensors.push(TensorSpec::new(
            "token_embd.weight",
            vec![ne, VOCAB],
            Fill::Rand(0.3),
        ));
    }
    if with_own_output {
        tensors.push(TensorSpec::new(
            "output.weight",
            vec![ne, VOCAB],
            Fill::Rand(0.3),
        ));
    }
    for l in 0..nl {
        let w = |n: &str, shape: Vec<usize>, fill: Fill| {
            TensorSpec::new(format!("blk.{l}.{n}.weight"), shape, fill)
        };
        tensors.extend([
            w("attn_norm", vec![ne], Fill::Gain),
            w("attn_q", vec![ne, nh * hd], Fill::Rand(0.2)),
            w("attn_k", vec![ne, nkv * hd], Fill::Rand(0.2)),
            w("attn_v", vec![ne, nkv * hd], Fill::Rand(0.2)),
            w("attn_output", vec![nh * hd, ne], Fill::Rand(0.2)),
            w("attn_q_norm", vec![hd], Fill::Gain),
            w("attn_k_norm", vec![hd], Fill::Gain),
            w("ffn_norm", vec![ne], Fill::Gain),
            w("ffn_gate", vec![ne, nff], Fill::Rand(0.2)),
            w("ffn_up", vec![ne, nff], Fill::Rand(0.2)),
            w("ffn_down", vec![nff, ne], Fill::Rand(0.2)),
        ]);
    }
    SyntheticModel { meta, tensors }
}

fn synthetic_gemma4_target() -> SyntheticModel {
    const N_LAYER: usize = 4;
    const SWA: [bool; N_LAYER] = [true, false, true, false];
    let k = |key: &str| format!("gemma4.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = vec![
        ("general.architecture".into(), Meta::Str("gemma4".into())),
        u("block_count", N_LAYER),
        u("context_length", 128),
        u("embedding_length", NE),
        u("feed_forward_length", NFF),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", N_KV),
        u("attention.key_length", HD),
        u("attention.value_length", HD),
        u("attention.key_length_swa", HD_SWA),
        u("attention.value_length_swa", HD_SWA),
        u("rope.dimension_count", HD),
        u("rope.dimension_count_swa", HD_SWA),
        (k("rope.freq_base"), Meta::F32(1.0e6)),
        (k("rope.freq_base_swa"), Meta::F32(1.0e4)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-6)),
        u("attention.sliding_window", 8),
        (
            k("attention.sliding_window_pattern"),
            Meta::BoolArr(SWA.to_vec()),
        ),
        u("attention.shared_kv_layers", 2),
        (k("final_logit_softcapping"), Meta::F32(30.0)),
    ];
    meta.extend(tokenizer_meta(VOCAB));
    let rope_freqs: Vec<f32> = (0..HD / 2)
        .map(|p| if p < HD / 4 { 1.0 } else { 1.0e30 })
        .collect();
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
        TensorSpec::new("rope_freqs.weight", vec![HD / 2], Fill::Exact(rope_freqs)),
    ];
    let w = |l: usize, name: &str, shape: Vec<usize>, fill: Fill| {
        TensorSpec::new(format!("blk.{l}.{name}.weight"), shape, fill)
    };
    for (l, &swa) in SWA.iter().enumerate() {
        let hd = if swa { HD_SWA } else { HD };
        for norm in [
            "attn_norm",
            "ffn_norm",
            "post_attention_norm",
            "post_ffw_norm",
        ] {
            tensors.push(w(l, norm, vec![NE], Fill::Gain));
        }
        tensors.push(w(l, "attn_q", vec![NE, N_HEAD * hd], Fill::Rand(0.3)));
        tensors.push(w(l, "attn_k", vec![NE, N_KV * hd], Fill::Rand(0.3)));
        tensors.push(w(l, "attn_v", vec![NE, N_KV * hd], Fill::Rand(0.3)));
        tensors.push(w(l, "attn_q_norm", vec![hd], Fill::Gain));
        tensors.push(w(l, "attn_k_norm", vec![hd], Fill::Gain));
        tensors.push(w(l, "attn_output", vec![N_HEAD * hd, NE], Fill::Rand(0.2)));
        tensors.push(w(l, "ffn_gate", vec![NE, NFF], Fill::Rand(0.2)));
        tensors.push(w(l, "ffn_up", vec![NE, NFF], Fill::Rand(0.2)));
        tensors.push(w(l, "ffn_down", vec![NFF, NE], Fill::Rand(0.2)));
        tensors.push(w(
            l,
            "layer_output_scale",
            vec![1],
            Fill::Exact(vec![0.7 + 0.05 * l as f32]),
        ));
    }
    SyntheticModel { meta, tensors }
}

fn synthetic_gemma4_assistant(backbone_ne: usize) -> SyntheticModel {
    let (ne, nh, nkv, nff) = (32usize, 4, N_KV, 48);
    let swa = [true, false];
    let k = |s: &str| format!("gemma4-assistant.{s}");
    let mut meta = vec![
        (
            "general.architecture".into(),
            Meta::Str("gemma4-assistant".into()),
        ),
        (k("block_count"), Meta::U32(2)),
        (k("context_length"), Meta::U32(128)),
        (k("embedding_length"), Meta::U32(ne as u32)),
        (k("embedding_length_out"), Meta::U32(backbone_ne as u32)),
        (k("feed_forward_length"), Meta::U32(nff as u32)),
        (k("attention.head_count"), Meta::U32(nh as u32)),
        (k("attention.head_count_kv"), Meta::U32(nkv as u32)),
        (k("attention.key_length"), Meta::U32(HD as u32)),
        (k("attention.value_length"), Meta::U32(HD as u32)),
        (k("attention.key_length_swa"), Meta::U32(HD_SWA as u32)),
        (k("attention.value_length_swa"), Meta::U32(HD_SWA as u32)),
        (k("rope.dimension_count"), Meta::U32(HD as u32)),
        (k("rope.dimension_count_swa"), Meta::U32(HD_SWA as u32)),
        (k("rope.freq_base"), Meta::F32(1.0e6)),
        (k("rope.freq_base_swa"), Meta::F32(1.0e4)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-6)),
        (k("attention.sliding_window"), Meta::U32(8)),
        (
            k("attention.sliding_window_pattern"),
            Meta::BoolArr(swa.to_vec()),
        ),
    ];
    meta.extend(tokenizer_meta(VOCAB));
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![ne, VOCAB], Fill::Rand(0.3)),
        TensorSpec::new("output_norm.weight", vec![ne], Fill::Gain),
        TensorSpec::new(
            "blk.0.nextn.pre_projection.weight",
            vec![2 * backbone_ne, ne],
            Fill::Rand(0.2),
        ),
        TensorSpec::new(
            "nextn.post_projection.weight",
            vec![ne, backbone_ne],
            Fill::Rand(0.2),
        ),
    ];
    for (l, &is_swa) in swa.iter().enumerate() {
        let hd = if is_swa { HD_SWA } else { HD };
        let w = |n: &str, shape: Vec<usize>, fill: Fill| {
            TensorSpec::new(format!("blk.{l}.{n}.weight"), shape, fill)
        };
        tensors.extend([
            w("attn_norm", vec![ne], Fill::Gain),
            w("attn_q", vec![ne, nh * hd], Fill::Rand(0.2)),
            w("attn_output", vec![nh * hd, ne], Fill::Rand(0.2)),
            w("attn_q_norm", vec![hd], Fill::Gain),
            w("post_attention_norm", vec![ne], Fill::Gain),
            w("layer_output_scale", vec![1], Fill::Exact(vec![0.9])),
            w("ffn_norm", vec![ne], Fill::Gain),
            w("ffn_gate", vec![ne, nff], Fill::Rand(0.2)),
            w("ffn_up", vec![ne, nff], Fill::Rand(0.2)),
            w("ffn_down", vec![nff, ne], Fill::Rand(0.2)),
            w("post_ffw_norm", vec![ne], Fill::Gain),
        ]);
        if !is_swa {
            tensors.push(w("rope_freqs", vec![hd / 2], Fill::Gain));
        }
    }
    SyntheticModel { meta, tensors }
}

// ── Host f64 reference helpers for tap verification ──────────────────────────────────────────────

fn tensor_map(model: &SyntheticModel) -> HashMap<String, Vec<f32>> {
    model
        .tensors
        .iter()
        .filter(|t| !matches!(t.fill, Fill::Encoded(DType::I64, _)))
        .map(|t| (t.name.clone(), t.values()))
        .collect()
}

fn rms_norm_rows(x: &[f32], w: Option<&[f32]>, rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let off = r * dim;
        let ss: f64 = x[off..off + dim]
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / dim as f64;
        let s = 1.0 / (ss + f64::from(eps)).sqrt();
        for i in 0..dim {
            let g = w.map_or(1.0, |wv| f64::from(wv[i]));
            out[off + i] = (f64::from(x[off + i]) * s * g) as f32;
        }
    }
    out
}

fn linear(x: &[f32], w_gguf: &[f32], m: usize, in_f: usize, out_f: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * out_f];
    for r in 0..m {
        for c in 0..out_f {
            let mut acc = 0.0f64;
            for k in 0..in_f {
                acc += f64::from(x[r * in_f + k]) * f64::from(w_gguf[c * in_f + k]);
            }
            out[r * out_f + c] = acc as f32;
        }
    }
    out
}

fn rope_neox(x: &[f32], rows: usize, nh: usize, hd: usize, theta: f32) -> Vec<f32> {
    let mut out = x.to_vec();
    let half = hd / 2;
    for r in 0..rows {
        for h in 0..nh {
            let b = (r * nh + h) * hd;
            for p in 0..half {
                let freq = f64::from(theta).powf(-((2 * p) as f64) / hd as f64);
                let ang = r as f64 * freq;
                let (sn, cs) = ang.sin_cos();
                let a = f64::from(out[b + p]);
                let bb = f64::from(out[b + p + half]);
                out[b + p] = (a * cs - bb * sn) as f32;
                out[b + p + half] = (a * sn + bb * cs) as f32;
            }
        }
    }
    out
}

fn causal_attn(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    rows: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
) -> Vec<f32> {
    let group = nh / nkv;
    let scale = 1.0 / (hd as f64).sqrt();
    let mut out = vec![0.0f32; rows * nh * hd];
    for r in 0..rows {
        for h in 0..nh {
            let kvh = h / group;
            let qb = (r * nh + h) * hd;
            let scores: Vec<f64> = (0..=r)
                .map(|j| {
                    let kb = (j * nkv + kvh) * hd;
                    let dot: f64 = (0..hd)
                        .map(|d| f64::from(q[qb + d]) * f64::from(k[kb + d]))
                        .sum();
                    dot * scale
                })
                .collect();
            let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let denom: f64 = scores.iter().map(|&s| (s - m).exp()).sum();
            for (j, &s) in scores.iter().enumerate() {
                let p = (s - m).exp() / denom;
                let vb = (j * nkv + kvh) * hd;
                for d in 0..hd {
                    out[qb + d] += (p * f64::from(v[vb + d])) as f32;
                }
            }
        }
    }
    out
}

// ── Tests ────────────────────────────────────────────────────────────────────────────────────────

#[test]
fn cpu_layer_taps_and_shared_kv_tap_match_direct_layer_outputs() {
    let target_model = synthetic_qwen3_target(4);
    let tmap = tensor_map(&target_model);
    let tmp = TempGguf::write("tap_qwen3_target", &target_model);
    let cfg = greedy_cfg();
    let loaded = SeamModel::load_with(tmp.path(), None, cfg).expect("load target");

    let prompt = &PROMPT_TOKENS[..4];
    let rows = prompt.len();
    let mut sess = CpuSession::default();
    let mut target = CpuSpecTarget::new(&loaded, &mut sess, prompt, 8, None).expect("spec target");
    let tap_spec = TargetTapSpec {
        layer_taps: vec![3, 0, 2],
        want_h: true,
        shared_kv_layers: vec![1],
    };
    let mut rng = 0u64;
    let (_tok, _secs, taps) = target
        .prefill_first_token_with_taps(
            prompt,
            Sampler::from_cfg(&loaded.engine_cfg().sampling),
            &mut rng,
            &tap_spec,
            None,
        )
        .expect("prefill with taps");
    assert_eq!(taps.start_pos, 0);
    assert_eq!(taps.rows, rows);
    assert_eq!(taps.layer_taps.len(), rows * 3 * NE);
    assert_eq!(taps.h_out.len(), rows * NE);
    assert_eq!(taps.shared_kv.len(), 1);
    assert_eq!(taps.shared_kv[0].layer, 1);

    // Compute host f64 reference per-layer residuals and layer 1 post-RoPE K / V.
    let mut hidden: Vec<f32> = prompt
        .iter()
        .flat_map(|&t| {
            let off = t as usize * NE;
            tmap["token_embd.weight"][off..off + NE].iter().copied()
        })
        .collect();
    let mut layer_outs: Vec<Vec<f32>> = Vec::new();
    let mut l1_k = Vec::new();
    let mut l1_v = Vec::new();
    for l in 0..4 {
        let p = |n: &str| format!("blk.{l}.{n}.weight");
        let xn = rms_norm_rows(&hidden, Some(&tmap[&p("attn_norm")]), rows, NE, 1e-6);
        let q = rope_neox(
            &rms_norm_rows(
                &linear(&xn, &tmap[&p("attn_q")], rows, NE, N_HEAD * HD),
                Some(&tmap[&p("attn_q_norm")]),
                rows * N_HEAD,
                HD,
                1e-6,
            ),
            rows,
            N_HEAD,
            HD,
            1.0e4,
        );
        let k = rope_neox(
            &rms_norm_rows(
                &linear(&xn, &tmap[&p("attn_k")], rows, NE, N_KV * HD),
                Some(&tmap[&p("attn_k_norm")]),
                rows * N_KV,
                HD,
                1e-6,
            ),
            rows,
            N_KV,
            HD,
            1.0e4,
        );
        let v = linear(&xn, &tmap[&p("attn_v")], rows, NE, N_KV * HD);
        if l == 1 {
            l1_k = k.clone();
            l1_v = v.clone();
        }
        let attn = causal_attn(&q, &k, &v, rows, N_HEAD, N_KV, HD);
        let attn_out = linear(&attn, &tmap[&p("attn_output")], rows, N_HEAD * HD, NE);
        let mid: Vec<f32> = hidden.iter().zip(&attn_out).map(|(a, b)| a + b).collect();
        let fn_in = rms_norm_rows(&mid, Some(&tmap[&p("ffn_norm")]), rows, NE, 1e-6);
        let gate = linear(&fn_in, &tmap[&p("ffn_gate")], rows, NE, NFF);
        let up = linear(&fn_in, &tmap[&p("ffn_up")], rows, NE, NFF);
        let act: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| {
                let gf = f64::from(g);
                ((gf / (1.0 + (-gf).exp())) * f64::from(u)) as f32
            })
            .collect();
        let ffn_out = linear(&act, &tmap[&p("ffn_down")], rows, NFF, NE);
        hidden = mid.iter().zip(&ffn_out).map(|(a, b)| a + b).collect();
        layer_outs.push(hidden.clone());
    }

    // Verify concatenated layer taps match exact requested order `[3, 0, 2]`.
    for (tap_i, &layer_idx) in [3usize, 0, 2].iter().enumerate() {
        for r in 0..rows {
            let got = &taps.layer_taps[r * 3 * NE + tap_i * NE..r * 3 * NE + (tap_i + 1) * NE];
            let want = &layer_outs[layer_idx][r * NE..(r + 1) * NE];
            let diff = max_abs_diff(got, want);
            assert!(
                diff < 5e-3,
                "layer_taps[{tap_i}] (layer {layer_idx}) row {r} diff {diff}"
            );
        }
    }
    let want_h = rms_norm_rows(&hidden, Some(&tmap["output_norm.weight"]), rows, NE, 1e-6);
    assert!(
        max_abs_diff(&taps.h_out, &want_h) < 5e-3,
        "h_out diff {}",
        max_abs_diff(&taps.h_out, &want_h)
    );
    assert!(
        max_abs_diff(&taps.shared_kv[0].k, &l1_k) < 5e-3,
        "shared_kv K diff {}",
        max_abs_diff(&taps.shared_kv[0].k, &l1_k)
    );
    assert!(
        max_abs_diff(&taps.shared_kv[0].v, &l1_v) < 5e-3,
        "shared_kv V diff {}",
        max_abs_diff(&taps.shared_kv[0].v, &l1_v)
    );
}

#[test]
fn cpu_eagle3_spec_chat_matches_target_only_greedy() {
    let target_file = TempGguf::write("eagle3_spec_target", &synthetic_qwen3_target(4));
    let cfg = greedy_cfg();

    let target_base = SeamModel::load_with(target_file.path(), None, cfg.clone()).unwrap();
    let mut plain_chat = CpuDenseChat::new(target_base);
    let mut plain_out = String::new();
    let plain_stats = plain_chat
        .generate_ids(PROMPT_TOKENS, 20, None, &mut |p| plain_out.push_str(p))
        .expect("generate_ids")
        .expect("target greedy");

    let d2t: Vec<i64> = (0..16).map(|i| i * 3 + 1).collect();
    for (tag, draft_ne, own_embd, own_out, d2t_opt, norm_before_fc) in [
        (
            "eagle3_full_d2t",
            32,
            true,
            true,
            Some(d2t.as_slice()),
            true,
        ),
        ("eagle3_inherited", NE, false, false, None, false),
    ] {
        let draft_file = TempGguf::write(
            tag,
            &synthetic_eagle3(
                &[0, 1, 3],
                NE,
                draft_ne,
                own_embd,
                own_out,
                d2t_opt,
                norm_before_fc,
            ),
        );
        let target = SeamModel::load_with(target_file.path(), None, cfg.clone()).unwrap();
        let draft = SeamModel::load_with(draft_file.path(), None, cfg.clone()).unwrap();
        let mut spec_chat = SpecChat::new_cpu(target, draft, 4);
        let mut spec_out = String::new();
        let spec_stats = spec_chat
            .generate_ids(PROMPT_TOKENS, 20, None, &mut |p| spec_out.push_str(p))
            .expect("generate_ids")
            .expect("eagle3 spec greedy");

        assert_eq!(spec_stats.n_gen, plain_stats.n_gen, "{tag}");
        assert_eq!(
            spec_out, plain_out,
            "{tag}: eagle3 SpecChat greedy diverged from target-only greedy"
        );
        let stats = spec_chat.last_spec_stats().expect("spec stats");
        assert!(stats.rounds > 0 && stats.proposed > 0, "{tag}: {stats:?}");
    }
}

#[test]
fn cpu_dflash_spec_chat_matches_target_only_greedy() {
    let target_file = TempGguf::write("dflash_spec_target", &synthetic_qwen3_target(4));
    let cfg = greedy_cfg();

    let target_base = SeamModel::load_with(target_file.path(), None, cfg.clone()).unwrap();
    let mut plain_chat = CpuDenseChat::new(target_base);
    let mut plain_out = String::new();
    let plain_stats = plain_chat
        .generate_ids(PROMPT_TOKENS, 20, None, &mut |p| plain_out.push_str(p))
        .expect("generate_ids")
        .expect("target greedy");

    for (tag, own_embd, own_out) in [
        ("dflash_own_tables", true, true),
        ("dflash_inherited_tables", false, false),
    ] {
        let draft_file = TempGguf::write(tag, &synthetic_dflash(&[0, 2], NE, own_embd, own_out));
        let target = SeamModel::load_with(target_file.path(), None, cfg.clone()).unwrap();
        let draft = SeamModel::load_with(draft_file.path(), None, cfg.clone()).unwrap();
        let mut spec_chat = SpecChat::new_cpu(target, draft, 4);
        let mut spec_out = String::new();
        let spec_stats = spec_chat
            .generate_ids(PROMPT_TOKENS, 20, None, &mut |p| spec_out.push_str(p))
            .expect("generate_ids")
            .expect("dflash spec greedy");

        assert_eq!(spec_stats.n_gen, plain_stats.n_gen, "{tag}");
        assert_eq!(
            spec_out, plain_out,
            "{tag}: dflash SpecChat greedy diverged from target-only greedy"
        );
        let stats = spec_chat.last_spec_stats().expect("spec stats");
        assert!(stats.rounds > 0 && stats.proposed > 0, "{tag}: {stats:?}");
    }
}

#[test]
fn cpu_gemma4_assistant_spec_chat_matches_target_only_greedy() {
    let target_file = TempGguf::write("g4a_spec_target", &synthetic_gemma4_target());
    let draft_file = TempGguf::write("g4a_spec_draft", &synthetic_gemma4_assistant(NE));
    let cfg = greedy_cfg();

    let target_base = SeamModel::load_with(target_file.path(), None, cfg.clone()).unwrap();
    let mut plain_chat = CpuDenseChat::new(target_base);
    let mut plain_out = String::new();
    let plain_stats = plain_chat
        .generate_ids(PROMPT_TOKENS, 20, None, &mut |p| plain_out.push_str(p))
        .expect("generate_ids")
        .expect("gemma4 target greedy");

    let target = SeamModel::load_with(target_file.path(), None, cfg.clone()).unwrap();
    let draft = SeamModel::load_with(draft_file.path(), None, cfg).unwrap();
    let mut spec_chat = SpecChat::new_cpu(target, draft, 4);
    let mut spec_out = String::new();
    let spec_stats = spec_chat
        .generate_ids(PROMPT_TOKENS, 20, None, &mut |p| spec_out.push_str(p))
        .expect("generate_ids")
        .expect("gemma4-assistant spec greedy");

    assert_eq!(spec_stats.n_gen, plain_stats.n_gen);
    assert_eq!(
        spec_out, plain_out,
        "gemma4-assistant SpecChat greedy diverged from target-only greedy"
    );
    let stats = spec_chat.last_spec_stats().expect("spec stats");
    assert!(stats.rounds > 0 && stats.proposed > 0, "{stats:?}");
}

#[test]
fn specialized_drafter_refuses_incompatible_target_pairs() {
    let target_file = TempGguf::write("compat_target", &synthetic_qwen3_target(4));
    let cfg = greedy_cfg();
    let target = SeamModel::load_with(target_file.path(), None, cfg.clone()).unwrap();

    // EAGLE-3 with wrong target_hidden_size.
    let bad_e3_ne = TempGguf::write(
        "compat_e3_ne",
        &synthetic_eagle3(&[0, 1, 2], NE + 16, 32, true, true, None, false),
    );
    let d = SeamModel::load_with(bad_e3_ne.path(), None, cfg.clone()).unwrap();
    let err = validate_specialized_draft(&target, &d)
        .expect_err("mismatched target_hidden_size must fail")
        .to_string();
    assert!(err.contains("target_hidden_size"), "{err}");

    // EAGLE-3 with out-of-range target_layers.
    let bad_e3_layer = TempGguf::write(
        "compat_e3_layer",
        &synthetic_eagle3(&[0, 1, 9], NE, 32, true, true, None, false),
    );
    let d = SeamModel::load_with(bad_e3_layer.path(), None, cfg.clone()).unwrap();
    let err = validate_specialized_draft(&target, &d)
        .expect_err("oob target_layers must fail")
        .to_string();
    assert!(err.contains("target_layers"), "{err}");

    // DFlash with out-of-range target_layers.
    let bad_df_layer = TempGguf::write(
        "compat_df_layer",
        &synthetic_dflash(&[0, 7], NE, true, true),
    );
    let d = SeamModel::load_with(bad_df_layer.path(), None, cfg.clone()).unwrap();
    let err = validate_specialized_draft(&target, &d)
        .expect_err("oob dflash target_layers must fail")
        .to_string();
    assert!(err.contains("target_layers"), "{err}");

    // Gemma4-assistant paired with a non-SWA target (missing own-KV SWA layer).
    let g4a_draft = TempGguf::write("compat_g4a_noswa", &synthetic_gemma4_assistant(NE));
    let d = SeamModel::load_with(g4a_draft.path(), None, cfg).unwrap();
    let err = validate_specialized_draft(&target, &d)
        .expect_err("target without SWA layer must fail")
        .to_string();
    assert!(err.contains("SWA"), "{err}");
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn vulkan_specialized_drafters_match_target_only_greedy() {
    let Some(_vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let cfg = greedy_cfg();

    // 1. Qwen3 target + EAGLE-3 and DFlash on Vulkan.
    let qwen_target_file = TempGguf::write("vk_spec_qwen3_target", &synthetic_qwen3_target(4));
    let target_base = SeamModel::load_with(qwen_target_file.path(), None, cfg.clone()).unwrap();
    let mut plain_vk = DenseSeamChat::new(target_base);
    let mut plain_qwen_out = String::new();
    let plain_qwen_stats = plain_vk
        .generate_ids(PROMPT_TOKENS, 16, None, &mut |p| plain_qwen_out.push_str(p))
        .expect("generate_ids")
        .expect("vulkan qwen3 target greedy");

    let e3_file = TempGguf::write(
        "vk_spec_eagle3",
        &synthetic_eagle3(&[0, 1, 3], NE, 32, true, true, None, true),
    );
    let target = SeamModel::load_with(qwen_target_file.path(), None, cfg.clone()).unwrap();
    let draft = SeamModel::load_with(e3_file.path(), None, cfg.clone()).unwrap();
    let mut e3_vk = SpecChat::new_vulkan(target, draft, 4);
    let mut e3_out = String::new();
    let e3_stats = e3_vk
        .generate_ids(PROMPT_TOKENS, 16, None, &mut |p| e3_out.push_str(p))
        .expect("generate_ids")
        .expect("vulkan eagle3 spec greedy");
    assert_eq!(e3_stats.n_gen, plain_qwen_stats.n_gen);
    assert_eq!(
        e3_out, plain_qwen_out,
        "Vulkan eagle3 SpecChat greedy diverged from target-only greedy"
    );

    let df_file = TempGguf::write("vk_spec_dflash", &synthetic_dflash(&[0, 2], NE, true, true));
    let target = SeamModel::load_with(qwen_target_file.path(), None, cfg.clone()).unwrap();
    let draft = SeamModel::load_with(df_file.path(), None, cfg.clone()).unwrap();
    let mut df_vk = SpecChat::new_vulkan(target, draft, 4);
    let mut df_out = String::new();
    let df_stats = df_vk
        .generate_ids(PROMPT_TOKENS, 16, None, &mut |p| df_out.push_str(p))
        .expect("generate_ids")
        .expect("vulkan dflash spec greedy");
    assert_eq!(df_stats.n_gen, plain_qwen_stats.n_gen);
    assert_eq!(
        df_out, plain_qwen_out,
        "Vulkan dflash SpecChat greedy diverged from target-only greedy"
    );

    // 2. Gemma 4 target + Gemma 4 Assistant on Vulkan.
    let g4_target_file = TempGguf::write("vk_spec_g4_target", &synthetic_gemma4_target());
    let g4_draft_file = TempGguf::write("vk_spec_g4_draft", &synthetic_gemma4_assistant(NE));
    let g4_base = SeamModel::load_with(g4_target_file.path(), None, cfg.clone()).unwrap();
    let mut g4_plain_vk = DenseSeamChat::new(g4_base);
    let mut g4_plain_out = String::new();
    let g4_plain_stats = g4_plain_vk
        .generate_ids(PROMPT_TOKENS, 16, None, &mut |p| g4_plain_out.push_str(p))
        .expect("generate_ids")
        .expect("vulkan gemma4 target greedy");

    let target = SeamModel::load_with(g4_target_file.path(), None, cfg.clone()).unwrap();
    let draft = SeamModel::load_with(g4_draft_file.path(), None, cfg).unwrap();
    let mut g4_spec_vk = SpecChat::new_vulkan(target, draft, 4);
    let mut g4_spec_out = String::new();
    let g4_spec_stats = g4_spec_vk
        .generate_ids(PROMPT_TOKENS, 16, None, &mut |p| g4_spec_out.push_str(p))
        .expect("generate_ids")
        .expect("vulkan gemma4-assistant spec greedy");
    assert_eq!(g4_spec_stats.n_gen, g4_plain_stats.n_gen);
    assert_eq!(
        g4_spec_out, g4_plain_out,
        "Vulkan gemma4-assistant SpecChat greedy diverged from target-only greedy"
    );
}
