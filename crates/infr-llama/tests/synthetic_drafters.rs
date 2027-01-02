//! Synthetic-GGUF CPU & Vulkan parity, live `llama-debug` parity, and Metal/EP/autoregressive
//! refusal tests for speculative drafter architectures (`eagle3`, `dflash`, `gemma4-assistant`).

#[path = "support/llama_fixture.rs"]
mod llama_fixture;

use infr_core::tensor::DType;
use infr_llama::seam::model::SeamModel;
use infr_llama::seam::refuse_unimplemented_arch_on;
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
use infr_testkit::llama_cpp::llama_debug_logits;
use llama_fixture::{max_abs_diff, token_text};
use std::collections::HashMap;
use std::ffi::OsStr;
use std::path::PathBuf;
use std::sync::Arc;

const VOCAB: usize = 24;

fn common_tokenizer_meta() -> Vec<(String, Meta)> {
    let toks: Vec<String> = (0..VOCAB as u32)
        .map(|i| token_text(i).to_string())
        .collect();
    vec![
        ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
        ("tokenizer.ggml.tokens".into(), Meta::StrArr(toks)),
        ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
        ("tokenizer.ggml.eos_token_id".into(), Meta::U32(2)),
        ("tokenizer.ggml.add_bos_token".into(), Meta::Bool(false)),
    ]
}

fn i64_tensor(name: &str, vals: &[i64]) -> TensorSpec {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    TensorSpec::new(name, vec![vals.len()], Fill::Encoded(DType::I64, bytes))
}

fn load_model(tag: &str, model: &SyntheticModel) -> (TempGguf, SeamModel) {
    let tmp = TempGguf::write(tag, model);
    let mut cfg = infr_testkit::env_device_config();
    cfg.kv.type_k = Some(DType::F32);
    cfg.kv.type_v = Some(DType::F32);
    cfg.kv.type_k_specified = true;
    cfg.kv.type_v_specified = true;
    let loaded = SeamModel::load_with(tmp.path(), None, Arc::new(cfg)).expect("load model");
    (tmp, loaded)
}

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

fn rope_norm_rows(
    x: &[f32],
    positions: &[usize],
    n_head: usize,
    hd: usize,
    rd: usize,
    theta: f32,
    ff: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = x.to_vec();
    for (r, &pos) in positions.iter().enumerate() {
        for h in 0..n_head {
            let b = (r * n_head + h) * hd;
            for p in 0..(rd / 2) {
                let freq = f64::from(theta).powf(-((2 * p) as f64) / rd as f64)
                    / ff.map_or(1.0, |fv| f64::from(fv[p]));
                let ang = pos as f64 * freq;
                let (sn, cs) = ang.sin_cos();
                let a = f64::from(out[b + 2 * p]);
                let bb = f64::from(out[b + 2 * p + 1]);
                out[b + 2 * p] = (a * cs - bb * sn) as f32;
                out[b + 2 * p + 1] = (a * sn + bb * cs) as f32;
            }
        }
    }
    out
}

fn rope_neox_rows(
    x: &[f32],
    positions: &[usize],
    n_head: usize,
    hd: usize,
    rd: usize,
    theta: f32,
    ff: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = x.to_vec();
    let half = rd / 2;
    for (r, &pos) in positions.iter().enumerate() {
        for h in 0..n_head {
            let b = (r * n_head + h) * hd;
            for p in 0..half {
                let freq = f64::from(theta).powf(-((2 * p) as f64) / rd as f64)
                    / ff.map_or(1.0, |fv| f64::from(fv[p]));
                let ang = pos as f64 * freq;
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

#[derive(Clone, Copy)]
enum RefMask {
    Causal,
    SlidingWindow(usize),
    BidirectionalLeftWindow(usize),
}

#[expect(
    clippy::too_many_arguments,
    reason = "host reference takes query, full KV cache, and geometry separately"
)]
fn attention_ref(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    rows: usize,
    start_pos: usize,
    kv_len: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    scale: f32,
    mask: RefMask,
    sinks: Option<&[f32]>,
) -> Vec<f32> {
    let group = nh / nkv;
    let mut out = vec![0.0f32; rows * nh * hd];
    for r in 0..rows {
        let abs = start_pos + r;
        let (lo, hi) = match mask {
            RefMask::Causal => (0, (abs + 1).min(kv_len)),
            RefMask::SlidingWindow(w) => ((abs + 1).saturating_sub(w), (abs + 1).min(kv_len)),
            RefMask::BidirectionalLeftWindow(w) => ((abs + 1).saturating_sub(w), kv_len),
        };
        for h in 0..nh {
            let kvh = h / group;
            let qb = (r * nh + h) * hd;
            let scores: Vec<f64> = (lo..hi)
                .map(|j| {
                    let kb = (j * nkv + kvh) * hd;
                    let dot: f64 = (0..hd)
                        .map(|d| f64::from(q[qb + d]) * f64::from(k_cache[kb + d]))
                        .sum();
                    dot * f64::from(scale)
                })
                .collect();
            let mut m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if let Some(sv) = sinks {
                m = m.max(f64::from(sv[h]));
            }
            let mut l: f64 = scores.iter().map(|&s| (s - m).exp()).sum();
            if let Some(sv) = sinks {
                l += (f64::from(sv[h]) - m).exp();
            }
            for (idx, &s) in scores.iter().enumerate() {
                let j = lo + idx;
                let p = (s - m).exp() / l;
                let vb = (j * nkv + kvh) * hd;
                for d in 0..hd {
                    out[qb + d] += (p * f64::from(v_cache[vb + d])) as f32;
                }
            }
        }
    }
    out
}

fn gated_ffn_silu_or_gelu(
    x: &[f32],
    weights: (&[f32], &[f32], &[f32]),
    dims: (usize, usize, usize),
    gelu: bool,
) -> Vec<f32> {
    let (w_gate, w_up, w_down) = weights;
    let (rows, ne, nff) = dims;
    let g = linear(x, w_gate, rows, ne, nff);
    let u = linear(x, w_up, rows, ne, nff);
    let mut h = vec![0.0f32; rows * nff];
    for i in 0..h.len() {
        let gv = f64::from(g[i]);
        let act = if gelu {
            let inner = (2.0f64 / std::f64::consts::PI).sqrt() * (gv + 0.044715 * gv * gv * gv);
            0.5 * gv * (1.0 + inner.tanh())
        } else {
            gv / (1.0 + (-gv).exp())
        };
        h[i] = (act * f64::from(u[i])) as f32;
    }
    linear(&h, w_down, rows, nff, ne)
}

fn scatter_d2t_ref(draft_logits: &[f32], d2t: &[i64], n_vocab: usize, rows: usize) -> Vec<f32> {
    let nd = d2t.len();
    let mut out = vec![f32::NEG_INFINITY; rows * n_vocab];
    for r in 0..rows {
        for (di, &ti) in d2t.iter().enumerate() {
            out[r * n_vocab + ti as usize] = draft_logits[r * nd + di];
        }
    }
    out
}

// ── EAGLE-3 ──────────────────────────────────────────────────────────────────────────────────────

fn eagle3_model(
    with_tok_embd: bool,
    with_output: bool,
    d2t_vals: Option<&[i64]>,
    norm_before_fc: bool,
    norm_before_residual: bool,
) -> SyntheticModel {
    let (ne, nh, nkv, hd, nff, tgt_ne) = (32usize, 4, 2, 8, 48, 24);
    let k = |s: &str| format!("eagle3.{s}");
    let mut meta = vec![
        ("general.architecture".into(), Meta::Str("eagle3".into())),
        (k("block_count"), Meta::U32(1)),
        (k("context_length"), Meta::U32(64)),
        (k("embedding_length"), Meta::U32(ne as u32)),
        (k("feed_forward_length"), Meta::U32(nff as u32)),
        (k("attention.head_count"), Meta::U32(nh as u32)),
        (k("attention.head_count_kv"), Meta::U32(nkv as u32)),
        (k("attention.key_length"), Meta::U32(hd as u32)),
        (k("attention.value_length"), Meta::U32(hd as u32)),
        (k("rope.dimension_count"), Meta::U32(hd as u32)),
        (k("rope.freq_base"), Meta::F32(500000.0)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1e-5)),
        (k("target_hidden_size"), Meta::U32(tgt_ne as u32)),
        (k("target_layers"), Meta::U32Arr(vec![1, 8, 15])),
        (k("norm_before_fc"), Meta::Bool(norm_before_fc)),
        (k("norm_before_residual"), Meta::Bool(norm_before_residual)),
    ];
    meta.extend(common_tokenizer_meta());

    let out_vocab = d2t_vals.map_or(VOCAB, |d| d.len());
    let mut tensors = vec![
        TensorSpec::new("fc.weight", vec![3 * tgt_ne, ne], Fill::Rand(0.25)),
        TensorSpec::new("output_norm.weight", vec![ne], Fill::Gain),
        TensorSpec::new("blk.0.attn_norm.weight", vec![ne], Fill::Gain),
        TensorSpec::new("blk.0.attn_norm_2.weight", vec![ne], Fill::Gain),
        TensorSpec::new(
            "blk.0.attn_q.weight",
            vec![2 * ne, nh * hd],
            Fill::Rand(0.2),
        ),
        TensorSpec::new(
            "blk.0.attn_k.weight",
            vec![2 * ne, nkv * hd],
            Fill::Rand(0.2),
        ),
        TensorSpec::new(
            "blk.0.attn_v.weight",
            vec![2 * ne, nkv * hd],
            Fill::Rand(0.2),
        ),
        TensorSpec::new(
            "blk.0.attn_output.weight",
            vec![nh * hd, ne],
            Fill::Rand(0.2),
        ),
        TensorSpec::new("blk.0.ffn_norm.weight", vec![ne], Fill::Gain),
        TensorSpec::new("blk.0.ffn_gate.weight", vec![ne, nff], Fill::Rand(0.2)),
        TensorSpec::new("blk.0.ffn_up.weight", vec![ne, nff], Fill::Rand(0.2)),
        TensorSpec::new("blk.0.ffn_down.weight", vec![nff, ne], Fill::Rand(0.2)),
        TensorSpec::new("blk.0.rope_freqs.weight", vec![hd / 2], Fill::Gain),
    ];
    if norm_before_fc {
        tensors.push(TensorSpec::new(
            "enc.output_norm.weight",
            vec![3 * tgt_ne],
            Fill::Gain,
        ));
    }
    if with_tok_embd {
        tensors.push(TensorSpec::new(
            "token_embd.weight",
            vec![ne, VOCAB],
            Fill::Rand(0.3),
        ));
    }
    if with_output {
        tensors.push(TensorSpec::new(
            "output.weight",
            vec![ne, out_vocab],
            Fill::Rand(0.3),
        ));
    }
    if let Some(d2t) = d2t_vals {
        tensors.push(i64_tensor("d2t", d2t));
    }
    SyntheticModel { meta, tensors }
}

#[test]
fn eagle3_cpu_encoder_and_two_step_kv_parity() {
    let d2t = [2i64, 7, 13, 19, 21];
    for (tag, norm_before_fc, norm_before_residual, with_tok_output) in [
        ("eagle3-full", true, true, true),
        ("eagle3-inherited", false, false, false),
    ] {
        let model = eagle3_model(
            with_tok_output,
            with_tok_output,
            with_tok_output.then_some(d2t.as_slice()),
            norm_before_fc,
            norm_before_residual,
        );
        let tmap = tensor_map(&model);
        let (_tmp, loaded) = load_model(tag, &model);
        let mut sess = loaded.eagle3_cpu_session(32).expect("eagle3 session");

        let (ne, nh, nkv, hd, nff, tgt_ne, eps) = (32, 4, 2, 8, 48, 24, 1e-5f32);
        let feats: Vec<f32> = (0..(2 * 3 * tgt_ne))
            .map(|i| ((i as f32 * 0.13).sin()) * 0.4)
            .collect();
        let got_enc = sess.encode_target_features(&feats).expect("encode");

        let enc_in = if norm_before_fc {
            rms_norm_rows(
                &feats,
                Some(&tmap["enc.output_norm.weight"]),
                2,
                3 * tgt_ne,
                eps,
            )
        } else {
            feats.clone()
        };
        let want_enc = linear(&enc_in, &tmap["fc.weight"], 2, 3 * tgt_ne, ne);
        assert!(
            max_abs_diff(&got_enc, &want_enc) < 1e-4,
            "{tag} encoder diff: {}",
            max_abs_diff(&got_enc, &want_enc)
        );

        let mut k_cache = Vec::new();
        let mut v_cache = Vec::new();
        let step_ref = |tok_embd: &[f32],
                        inp_g: &[f32],
                        start_pos: usize,
                        kc: &mut Vec<f32>,
                        vc: &mut Vec<f32>| {
            let rows = tok_embd.len() / ne;
            let en = rms_norm_rows(
                tok_embd,
                Some(&tmap["blk.0.attn_norm.weight"]),
                rows,
                ne,
                eps,
            );
            let gn = rms_norm_rows(
                inp_g,
                Some(&tmap["blk.0.attn_norm_2.weight"]),
                rows,
                ne,
                eps,
            );
            let inp_sa = if norm_before_residual { &gn } else { inp_g };
            let mut cat = vec![0.0f32; rows * 2 * ne];
            for r in 0..rows {
                cat[r * 2 * ne..r * 2 * ne + ne].copy_from_slice(&en[r * ne..(r + 1) * ne]);
                cat[r * 2 * ne + ne..(r + 1) * 2 * ne].copy_from_slice(&gn[r * ne..(r + 1) * ne]);
            }
            let pos: Vec<usize> = (start_pos..start_pos + rows).collect();
            let q = rope_norm_rows(
                &linear(&cat, &tmap["blk.0.attn_q.weight"], rows, 2 * ne, nh * hd),
                &pos,
                nh,
                hd,
                hd,
                500000.0,
                Some(&tmap["blk.0.rope_freqs.weight"]),
            );
            let k = rope_norm_rows(
                &linear(&cat, &tmap["blk.0.attn_k.weight"], rows, 2 * ne, nkv * hd),
                &pos,
                nkv,
                hd,
                hd,
                500000.0,
                Some(&tmap["blk.0.rope_freqs.weight"]),
            );
            let v = linear(&cat, &tmap["blk.0.attn_v.weight"], rows, 2 * ne, nkv * hd);
            kc.extend_from_slice(&k);
            vc.extend_from_slice(&v);
            let attn = attention_ref(
                &q,
                kc,
                vc,
                rows,
                start_pos,
                start_pos + rows,
                nh,
                nkv,
                hd,
                1.0 / (hd as f32).sqrt(),
                RefMask::Causal,
                None,
            );
            let proj = linear(&attn, &tmap["blk.0.attn_output.weight"], rows, nh * hd, ne);
            let ffn_inp: Vec<f32> = proj.iter().zip(inp_sa).map(|(a, b)| a + b).collect();
            let fn_in = rms_norm_rows(
                &ffn_inp,
                Some(&tmap["blk.0.ffn_norm.weight"]),
                rows,
                ne,
                eps,
            );
            let ffn_out = gated_ffn_silu_or_gelu(
                &fn_in,
                (
                    &tmap["blk.0.ffn_gate.weight"],
                    &tmap["blk.0.ffn_up.weight"],
                    &tmap["blk.0.ffn_down.weight"],
                ),
                (rows, ne, nff),
                false,
            );
            let h_next: Vec<f32> = ffn_out.iter().zip(&ffn_inp).map(|(a, b)| a + b).collect();
            let h_norm = rms_norm_rows(&h_next, Some(&tmap["output_norm.weight"]), rows, ne, eps);
            let logits = if with_tok_output {
                let raw = linear(&h_norm, &tmap["output.weight"], rows, ne, d2t.len());
                scatter_d2t_ref(&raw, &d2t, VOCAB, rows)
            } else {
                Vec::new()
            };
            (h_next, h_norm, logits)
        };

        // Step 0: 2 prompt tokens
        let step0_embds: Vec<f32> = if with_tok_output {
            [3usize, 11]
                .iter()
                .flat_map(|&tok| {
                    tmap["token_embd.weight"][tok * ne..(tok + 1) * ne]
                        .iter()
                        .copied()
                })
                .collect()
        } else {
            (0..2 * ne).map(|i| (i as f32 * 0.07).cos() * 0.3).collect()
        };
        let got0 = if with_tok_output {
            sess.forward_step(&[3, 11], &got_enc, 0).expect("step0")
        } else {
            sess.forward_step_with_embds(&step0_embds, &got_enc, 0)
                .expect("step0 embds")
        };
        let (want0_h, want0_hn, want0_l) =
            step_ref(&step0_embds, &want_enc, 0, &mut k_cache, &mut v_cache);
        assert!(max_abs_diff(&got0.h_next, &want0_h) < 5e-3);
        assert!(max_abs_diff(&got0.hidden_normed, &want0_hn) < 5e-3);
        if with_tok_output {
            for (idx, (&g, &w)) in got0.logits.iter().zip(&want0_l).enumerate() {
                if w.is_infinite() {
                    assert_eq!(g, f32::NEG_INFINITY, "{tag} non-draft idx {idx}");
                } else {
                    assert!((g - w).abs() < 5e-3, "{tag} logit {idx}: {g} vs {w}");
                }
            }
        } else {
            assert!(got0.logits.is_empty());
        }

        // Step 1: 1 drafted token reusing step-0 KV + feeding `h_next[1]` as `inp_g`
        let step1_g = &got0.h_next[ne..2 * ne];
        let step1_embd: Vec<f32> = if with_tok_output {
            tmap["token_embd.weight"][7 * ne..8 * ne].to_vec()
        } else {
            (0..ne).map(|i| (i as f32 * 0.19).sin() * 0.25).collect()
        };
        let got1 = if with_tok_output {
            sess.forward_step(&[7], step1_g, 2).expect("step1")
        } else {
            sess.forward_step_with_embds(&step1_embd, step1_g, 2)
                .expect("step1 embds")
        };
        let (want1_h, _, _) = step_ref(&step1_embd, &want0_h[ne..], 2, &mut k_cache, &mut v_cache);
        assert!(
            max_abs_diff(&got1.h_next, &want1_h) < 5e-3,
            "{tag} step1 h_next diff: {}",
            max_abs_diff(&got1.h_next, &want1_h)
        );
    }
}

// ── DFlash ───────────────────────────────────────────────────────────────────────────────────────

fn dflash_model(
    nl: usize,
    shared_kv: bool,
    causal: bool,
    swa_window: Option<usize>,
    with_extras: bool,
    d2t_vals: Option<&[i64]>,
) -> SyntheticModel {
    let (ne, nh, nkv, hd, rope_dim, nff) = (32usize, 4, 2, 8, 4, 48);
    let k = |s: &str| format!("dflash.{s}");
    let mut meta = vec![
        ("general.architecture".into(), Meta::Str("dflash".into())),
        (k("block_count"), Meta::U32(nl as u32)),
        (k("context_length"), Meta::U32(64)),
        (k("embedding_length"), Meta::U32(ne as u32)),
        (k("feed_forward_length"), Meta::U32(nff as u32)),
        (k("attention.head_count"), Meta::U32(nh as u32)),
        (k("attention.head_count_kv"), Meta::U32(nkv as u32)),
        (k("attention.key_length"), Meta::U32(hd as u32)),
        (k("attention.value_length"), Meta::U32(hd as u32)),
        (k("rope.dimension_count"), Meta::U32(rope_dim as u32)),
        (k("rope.freq_base"), Meta::F32(10000.0)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1e-6)),
        (k("target_layers"), Meta::U32Arr(vec![2, 9])),
        (k("attention.causal"), Meta::Bool(causal)),
        (k("embedding_scale"), Meta::F32(0.75)),
        (k("block_size"), Meta::U32(4)),
    ];
    if let Some(w) = swa_window {
        meta.push((k("attention.sliding_window"), Meta::U32(w as u32)));
        meta.push((
            k("attention.sliding_window_pattern"),
            Meta::BoolArr(vec![true; nl]),
        ));
    }
    meta.extend(common_tokenizer_meta());

    let out_vocab = d2t_vals.map_or(VOCAB, |d| d.len());
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![ne, VOCAB], Fill::Rand(0.3)),
        TensorSpec::new("fc.weight", vec![2 * ne, ne], Fill::Rand(0.2)),
        TensorSpec::new("enc.output_norm.weight", vec![ne], Fill::Gain),
        TensorSpec::new("output_norm.weight", vec![ne], Fill::Gain),
        TensorSpec::new("output.weight", vec![ne, out_vocab], Fill::Rand(0.3)),
    ];
    if with_extras {
        tensors.push(TensorSpec::new(
            "token_embd_norm.weight",
            vec![ne],
            Fill::Gain,
        ));
    }
    if let Some(d2t) = d2t_vals {
        tensors.push(i64_tensor("d2t", d2t));
    }
    for l in 0..nl {
        let p = |n: &str| format!("blk.{l}.{n}");
        tensors.extend([
            TensorSpec::new(p("attn_norm.weight"), vec![ne], Fill::Gain),
            TensorSpec::new(p("attn_q.weight"), vec![ne, nh * hd], Fill::Rand(0.2)),
            TensorSpec::new(p("attn_k.weight"), vec![ne, nkv * hd], Fill::Rand(0.2)),
            TensorSpec::new(p("attn_output.weight"), vec![nh * hd, ne], Fill::Rand(0.2)),
            TensorSpec::new(p("attn_q_norm.weight"), vec![hd], Fill::Gain),
            TensorSpec::new(p("attn_k_norm.weight"), vec![hd], Fill::Gain),
            TensorSpec::new(p("ffn_norm.weight"), vec![ne], Fill::Gain),
            TensorSpec::new(p("ffn_gate.weight"), vec![ne, nff], Fill::Rand(0.2)),
            TensorSpec::new(p("ffn_up.weight"), vec![ne, nff], Fill::Rand(0.2)),
            TensorSpec::new(p("ffn_down.weight"), vec![nff, ne], Fill::Rand(0.2)),
        ]);
        if !shared_kv {
            tensors.push(TensorSpec::new(
                p("attn_v.weight"),
                vec![ne, nkv * hd],
                Fill::Rand(0.2),
            ));
        }
        if with_extras {
            tensors.extend([
                TensorSpec::new(p("attn_sinks.weight"), vec![nh], Fill::Rand(0.5)),
                TensorSpec::new(p("post_attention_norm.weight"), vec![ne], Fill::Gain),
                TensorSpec::new(p("post_ffw_norm.weight"), vec![ne], Fill::Gain),
                TensorSpec::new(
                    p("layer_output_scale.weight"),
                    vec![1],
                    Fill::Exact(vec![0.85]),
                ),
            ]);
        }
    }
    SyntheticModel { meta, tensors }
}

#[test]
fn dflash_cpu_inject_and_draft_parity() {
    let d2t = [1i64, 4, 8, 15, 22];
    let model = dflash_model(2, true, false, Some(3), true, Some(&d2t));
    let tmap = tensor_map(&model);
    let (_tmp, loaded) = load_model("dflash-parity", &model);
    let mut sess = loaded.dflash_cpu_session(32).expect("dflash session");

    let (nl, ne, nh, nkv, hd, rope_dim, nff, eps) = (2, 32, 4, 2, 8, 4, 48, 1e-6f32);
    let n_ctx = 2usize;
    let feats: Vec<f32> = (0..(n_ctx * 2 * ne))
        .map(|i| ((i as f32 * 0.11).sin()) * 0.35)
        .collect();
    let got_enc = sess.encode_target_features(&feats).expect("encode");
    let got_inj = sess.inject_target_kv(&feats, 0).expect("inject");
    assert!(max_abs_diff(&got_enc, &got_inj) < 1e-5);

    // Reference KV caches populated by `inject_target_kv`
    let want_g = rms_norm_rows(
        &linear(&feats, &tmap["fc.weight"], n_ctx, 2 * ne, ne),
        Some(&tmap["enc.output_norm.weight"]),
        n_ctx,
        ne,
        eps,
    );
    assert!(max_abs_diff(&got_inj, &want_g) < 1e-4);

    let mut ks = vec![Vec::new(); nl];
    let mut vs = vec![Vec::new(); nl];
    let pos_inj: Vec<usize> = (0..n_ctx).collect();
    for l in 0..nl {
        let k_raw = linear(
            &want_g,
            &tmap[&format!("blk.{l}.attn_k.weight")],
            n_ctx,
            ne,
            nkv * hd,
        );
        let k = rope_neox_rows(
            &rms_norm_rows(
                &k_raw,
                Some(&tmap[&format!("blk.{l}.attn_k_norm.weight")]),
                n_ctx * nkv,
                hd,
                eps,
            ),
            &pos_inj,
            nkv,
            hd,
            rope_dim,
            10000.0,
            None,
        );
        // Shared KV: V = weightless RMSNorm of pre-norm/pre-rope K
        let v = rms_norm_rows(&k_raw, None, n_ctx * nkv, hd, eps);
        ks[l].extend_from_slice(&k);
        vs[l].extend_from_slice(&v);
    }

    let draft_toks = [3u32, 9, 14];
    let got_draft = sess.draft_tokens(&draft_toks, n_ctx).expect("draft_tokens");

    // Reference draft pass
    let mut hidden: Vec<f32> = draft_toks
        .iter()
        .flat_map(|&t| {
            let off = t as usize * ne;
            tmap["token_embd.weight"][off..off + ne].iter().copied()
        })
        .collect();
    hidden = rms_norm_rows(
        &hidden,
        Some(&tmap["token_embd_norm.weight"]),
        draft_toks.len(),
        ne,
        eps,
    );
    for v in &mut hidden {
        *v *= 0.75;
    }
    let rows = draft_toks.len();
    let pos_draft: Vec<usize> = (n_ctx..n_ctx + rows).collect();
    for l in 0..nl {
        let p = |s: &str| format!("blk.{l}.{s}");
        let xn = rms_norm_rows(&hidden, Some(&tmap[&p("attn_norm.weight")]), rows, ne, eps);
        let q_raw = linear(&xn, &tmap[&p("attn_q.weight")], rows, ne, nh * hd);
        let k_raw = linear(&xn, &tmap[&p("attn_k.weight")], rows, ne, nkv * hd);
        let q = rope_neox_rows(
            &rms_norm_rows(
                &q_raw,
                Some(&tmap[&p("attn_q_norm.weight")]),
                rows * nh,
                hd,
                eps,
            ),
            &pos_draft,
            nh,
            hd,
            rope_dim,
            10000.0,
            None,
        );
        let k = rope_neox_rows(
            &rms_norm_rows(
                &k_raw,
                Some(&tmap[&p("attn_k_norm.weight")]),
                rows * nkv,
                hd,
                eps,
            ),
            &pos_draft,
            nkv,
            hd,
            rope_dim,
            10000.0,
            None,
        );
        let v = rms_norm_rows(&k_raw, None, rows * nkv, hd, eps);
        ks[l].extend_from_slice(&k);
        vs[l].extend_from_slice(&v);
        let attn = attention_ref(
            &q,
            &ks[l],
            &vs[l],
            rows,
            n_ctx,
            n_ctx + rows,
            nh,
            nkv,
            hd,
            1.0 / (hd as f32).sqrt(),
            RefMask::BidirectionalLeftWindow(3),
            Some(&tmap[&p("attn_sinks.weight")]),
        );
        let attn_proj = rms_norm_rows(
            &linear(&attn, &tmap[&p("attn_output.weight")], rows, nh * hd, ne),
            Some(&tmap[&p("post_attention_norm.weight")]),
            rows,
            ne,
            eps,
        );
        let ffn_inp: Vec<f32> = attn_proj.iter().zip(&hidden).map(|(a, b)| a + b).collect();
        let ffn_in = rms_norm_rows(&ffn_inp, Some(&tmap[&p("ffn_norm.weight")]), rows, ne, eps);
        let ffn_out = rms_norm_rows(
            &gated_ffn_silu_or_gelu(
                &ffn_in,
                (
                    &tmap[&p("ffn_gate.weight")],
                    &tmap[&p("ffn_up.weight")],
                    &tmap[&p("ffn_down.weight")],
                ),
                (rows, ne, nff),
                false,
            ),
            Some(&tmap[&p("post_ffw_norm.weight")]),
            rows,
            ne,
            eps,
        );
        hidden = ffn_out
            .iter()
            .zip(&ffn_inp)
            .map(|(a, b)| (a + b) * 0.85)
            .collect();
    }
    let want_h = rms_norm_rows(&hidden, Some(&tmap["output_norm.weight"]), rows, ne, eps);
    let want_logits = scatter_d2t_ref(
        &linear(&want_h, &tmap["output.weight"], rows, ne, d2t.len()),
        &d2t,
        VOCAB,
        rows,
    );
    assert!(
        max_abs_diff(&got_draft.hidden, &want_h) < 5e-3,
        "dflash hidden diff: {}",
        max_abs_diff(&got_draft.hidden, &want_h)
    );
    for (idx, (&g, &w)) in got_draft.logits.iter().zip(&want_logits).enumerate() {
        if w.is_infinite() {
            assert_eq!(g, f32::NEG_INFINITY, "dflash non-draft idx {idx}");
        } else {
            assert!((g - w).abs() < 5e-3, "dflash logit {idx}: {g} vs {w}");
        }
    }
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

#[test]
fn dflash_standalone_bidirectional_matches_llama_debug_oracle() {
    let Some(exe) = find_llama_debug() else {
        infr_testkit::note_skip(&"dflash llama-debug oracle: llama-debug binary not found");
        return;
    };
    let model = dflash_model(2, false, false, None, false, None);
    let (tmp, loaded) = load_model("dflash-llama-debug", &model);
    let prompt_ids: Vec<u32> = vec![3, 7, 11, 17, 5, 13];
    let p_str: String = prompt_ids.iter().map(|&id| token_text(id)).collect();
    let extra: [&OsStr; 9] = [
        "--no-warmup".as_ref(),
        "-ngl".as_ref(),
        "0".as_ref(),
        "-fa".as_ref(),
        "off".as_ref(),
        "-ctk".as_ref(),
        "f32".as_ref(),
        "-ctv".as_ref(),
        "f32".as_ref(),
    ];
    let (ref_tokens, want_row0) = llama_debug_logits(
        exe.to_str().expect("UTF-8 path"),
        tmp.path(),
        &p_str,
        &extra,
    );
    assert_eq!(ref_tokens, prompt_ids);
    let all_logits = loaded
        .text_diffusion_logits_cpu(&prompt_ids)
        .expect("dflash bidirectional logits");
    // `dflash.cpp::build_logits` omits `inp_out_ids` gather, so `llama_context` reads slot 0
    // (position 0, which still attends bidirectionally over all 6 prompt tokens).
    let got_row0 = &all_logits[..VOCAB];
    let diff = max_abs_diff(got_row0, &want_row0);
    assert!(
        diff < 1e-4,
        "dflash llama-debug 6-tok row0 max_abs_diff={diff}"
    );

    let p1_str = token_text(prompt_ids[0]).to_string();
    let (tok1, want_1) = llama_debug_logits(
        exe.to_str().expect("UTF-8 path"),
        tmp.path(),
        &p1_str,
        &extra,
    );
    assert_eq!(tok1, &prompt_ids[..1]);
    let got_1 = loaded
        .text_diffusion_logits_cpu(&prompt_ids[..1])
        .expect("dflash 1-tok logits");
    let diff1 = max_abs_diff(&got_1, &want_1);
    assert!(
        diff1 < 1e-4,
        "dflash llama-debug 1-tok max_abs_diff={diff1}"
    );
    // Confirm bidirectional attention shifted position 0's logits when context grew from 1 -> 6.
    assert!(max_abs_diff(got_row0, &got_1) > 1e-2);
}

// ── Gemma 4 Assistant ────────────────────────────────────────────────────────────────────────────

fn gemma4_assistant_model() -> SyntheticModel {
    let (nl, ne, backbone, nh_full, nkv_full, hd_full, nh_swa, nkv_swa, hd_swa, nff) =
        (2usize, 32, 48, 4, 2, 16, 4, 2, 8, 48);
    let k = |s: &str| format!("gemma4-assistant.{s}");
    let swa_pattern = vec![true, false];
    let head_counts = vec![nh_swa as u32, nh_full as u32];
    let kv_counts = vec![nkv_swa as u32, nkv_full as u32];
    let mut meta = vec![
        (
            "general.architecture".into(),
            Meta::Str("gemma4-assistant".into()),
        ),
        (k("block_count"), Meta::U32(nl as u32)),
        (k("context_length"), Meta::U32(64)),
        (k("embedding_length"), Meta::U32(ne as u32)),
        (k("embedding_length_out"), Meta::U32(backbone as u32)),
        (k("feed_forward_length"), Meta::U32(nff as u32)),
        (k("attention.head_count"), Meta::U32Arr(head_counts)),
        (k("attention.head_count_kv"), Meta::U32Arr(kv_counts)),
        (k("attention.key_length"), Meta::U32(hd_full as u32)),
        (k("attention.value_length"), Meta::U32(hd_full as u32)),
        (k("attention.key_length_swa"), Meta::U32(hd_swa as u32)),
        (k("attention.value_length_swa"), Meta::U32(hd_swa as u32)),
        (k("rope.dimension_count"), Meta::U32(hd_full as u32)),
        (k("rope.freq_base"), Meta::F32(1000000.0)),
        (k("rope.freq_base_swa"), Meta::F32(10000.0)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1e-6)),
        (k("attention.sliding_window"), Meta::U32(4)),
        (
            k("attention.sliding_window_pattern"),
            Meta::BoolArr(swa_pattern.clone()),
        ),
        (k("nextn_predict_layers"), Meta::U32(nl as u32)),
    ];
    meta.extend(common_tokenizer_meta());

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![ne, VOCAB], Fill::Rand(0.3)),
        TensorSpec::new("output_norm.weight", vec![ne], Fill::Gain),
        TensorSpec::new(
            "blk.0.nextn.pre_projection.weight",
            vec![2 * backbone, ne],
            Fill::Rand(0.2),
        ),
        TensorSpec::new(
            "nextn.post_projection.weight",
            vec![ne, backbone],
            Fill::Rand(0.2),
        ),
    ];
    for (l, &is_swa) in swa_pattern.iter().enumerate() {
        let p = |n: &str| format!("blk.{l}.{n}");
        let hd = if is_swa { hd_swa } else { hd_full };
        let nh = if is_swa { nh_swa } else { nh_full };
        tensors.extend([
            TensorSpec::new(p("attn_norm.weight"), vec![ne], Fill::Gain),
            TensorSpec::new(p("attn_q.weight"), vec![ne, nh * hd], Fill::Rand(0.2)),
            TensorSpec::new(p("attn_output.weight"), vec![nh * hd, ne], Fill::Rand(0.2)),
            TensorSpec::new(p("attn_q_norm.weight"), vec![hd], Fill::Gain),
            TensorSpec::new(p("post_attention_norm.weight"), vec![ne], Fill::Gain),
            TensorSpec::new(
                p("layer_output_scale.weight"),
                vec![1],
                Fill::Exact(vec![0.9]),
            ),
            TensorSpec::new(p("ffn_norm.weight"), vec![ne], Fill::Gain),
            TensorSpec::new(p("ffn_gate.weight"), vec![ne, nff], Fill::Rand(0.2)),
            TensorSpec::new(p("ffn_up.weight"), vec![ne, nff], Fill::Rand(0.2)),
            TensorSpec::new(p("ffn_down.weight"), vec![nff, ne], Fill::Rand(0.2)),
            TensorSpec::new(p("post_ffw_norm.weight"), vec![ne], Fill::Gain),
        ]);
        if !is_swa {
            tensors.push(TensorSpec::new(
                p("rope_freqs.weight"),
                vec![hd / 2],
                Fill::Gain,
            ));
        }
    }
    SyntheticModel { meta, tensors }
}

#[test]
fn gemma4_assistant_cpu_shared_kv_and_step_parity() {
    let model = gemma4_assistant_model();
    let tmap = tensor_map(&model);
    let (_tmp, loaded) = load_model("gemma4-assistant-parity", &model);
    let mut sess = loaded
        .gemma4_assistant_cpu_session(32)
        .expect("assistant session");

    let (ne, backbone, nh, nkv, hd_swa, hd_full, nff, eps) = (32, 48, 4, 2, 8, 16, 48, 1e-6f32);
    let kv_len = 3usize;
    let start_pos = 1usize;
    let rows = 2usize;

    let k_swa: Vec<f32> = (0..(kv_len * nkv * hd_swa))
        .map(|i| (i as f32 * 0.17).sin() * 0.3)
        .collect();
    let v_swa: Vec<f32> = (0..(kv_len * nkv * hd_swa))
        .map(|i| (i as f32 * 0.23).cos() * 0.3)
        .collect();
    let k_full: Vec<f32> = (0..(kv_len * nkv * hd_full))
        .map(|i| (i as f32 * 0.19).cos() * 0.3)
        .collect();
    let v_full: Vec<f32> = (0..(kv_len * nkv * hd_full))
        .map(|i| (i as f32 * 0.29).sin() * 0.3)
        .collect();
    sess.seed_shared_kv(true, &k_swa, &v_swa, 0)
        .expect("seed swa");
    sess.seed_shared_kv(false, &k_full, &v_full, 0)
        .expect("seed full");

    let target_embds: Vec<f32> = (0..(rows * backbone))
        .map(|i| (i as f32 * 0.09).sin() * 0.25)
        .collect();
    let inp_h: Vec<f32> = (0..(rows * backbone))
        .map(|i| (i as f32 * 0.13).cos() * 0.25)
        .collect();
    let got = sess
        .forward_step(&target_embds, &inp_h, kv_len, start_pos)
        .expect("forward_step");

    // Host f64 reference
    let scale = (backbone as f32).sqrt();
    let mut xh = vec![0.0f32; rows * 2 * backbone];
    for r in 0..rows {
        for c in 0..backbone {
            xh[r * 2 * backbone + c] = target_embds[r * backbone + c] * scale;
            xh[r * 2 * backbone + backbone + c] = inp_h[r * backbone + c];
        }
    }
    let mut hidden = linear(
        &xh,
        &tmap["blk.0.nextn.pre_projection.weight"],
        rows,
        2 * backbone,
        ne,
    );
    let pos: Vec<usize> = (start_pos..start_pos + rows).collect();
    for (l, (is_swa, hd, theta, kc, vc, ff)) in [
        (true, hd_swa, 10000.0f32, &k_swa, &v_swa, None),
        (
            false,
            hd_full,
            1000000.0f32,
            &k_full,
            &v_full,
            Some(tmap["blk.1.rope_freqs.weight"].as_slice()),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let p = |s: &str| format!("blk.{l}.{s}");
        let xn = rms_norm_rows(&hidden, Some(&tmap[&p("attn_norm.weight")]), rows, ne, eps);
        let q = rope_neox_rows(
            &rms_norm_rows(
                &linear(&xn, &tmap[&p("attn_q.weight")], rows, ne, nh * hd),
                Some(&tmap[&p("attn_q_norm.weight")]),
                rows * nh,
                hd,
                eps,
            ),
            &pos,
            nh,
            hd,
            hd,
            theta,
            ff,
        );
        let attn = attention_ref(
            &q,
            kc,
            vc,
            rows,
            start_pos,
            kv_len,
            nh,
            nkv,
            hd,
            1.0,
            if is_swa {
                RefMask::SlidingWindow(4)
            } else {
                RefMask::Causal
            },
            None,
        );
        let attn_post = rms_norm_rows(
            &linear(&attn, &tmap[&p("attn_output.weight")], rows, nh * hd, ne),
            Some(&tmap[&p("post_attention_norm.weight")]),
            rows,
            ne,
            eps,
        );
        let attn_res: Vec<f32> = attn_post.iter().zip(&hidden).map(|(a, b)| a + b).collect();
        let ffn_in = rms_norm_rows(&attn_res, Some(&tmap[&p("ffn_norm.weight")]), rows, ne, eps);
        let ffn_post = rms_norm_rows(
            &gated_ffn_silu_or_gelu(
                &ffn_in,
                (
                    &tmap[&p("ffn_gate.weight")],
                    &tmap[&p("ffn_up.weight")],
                    &tmap[&p("ffn_down.weight")],
                ),
                (rows, ne, nff),
                true,
            ),
            Some(&tmap[&p("post_ffw_norm.weight")]),
            rows,
            ne,
            eps,
        );
        hidden = ffn_post
            .iter()
            .zip(&attn_res)
            .map(|(a, b)| (a + b) * 0.9)
            .collect();
    }
    let normed = rms_norm_rows(&hidden, Some(&tmap["output_norm.weight"]), rows, ne, eps);
    let want_logits = linear(&normed, &tmap["token_embd.weight"], rows, ne, VOCAB);
    let want_h_next = linear(
        &normed,
        &tmap["nextn.post_projection.weight"],
        rows,
        ne,
        backbone,
    );
    assert!(
        max_abs_diff(&got.logits, &want_logits) < 5e-3,
        "gemma4-assistant logits diff: {}",
        max_abs_diff(&got.logits, &want_logits)
    );
    assert!(
        max_abs_diff(&got.h_next, &want_h_next) < 5e-3,
        "gemma4-assistant h_next diff: {}",
        max_abs_diff(&got.h_next, &want_h_next)
    );
}

#[cfg(any(vulkan_backend, metal_backend))]
fn load_model_with_prof(
    tag: &str,
    model: &SyntheticModel,
    prof_ops: bool,
) -> (TempGguf, SeamModel) {
    let tmp = TempGguf::write(tag, model);
    let mut cfg = infr_testkit::env_device_config();
    cfg.prof.ops = prof_ops;
    let loaded = SeamModel::load_with(tmp.path(), None, Arc::new(cfg)).expect("load model");
    (tmp, loaded)
}

#[test]
fn ep_and_autoregressive_decode_refuse_speculative_drafters() {
    for (tag, model) in [
        (
            "refuse-eagle3",
            eagle3_model(true, true, None, false, false),
        ),
        (
            "refuse-dflash",
            dflash_model(1, true, false, None, false, None),
        ),
        ("refuse-gemma4-assistant", gemma4_assistant_model()),
    ] {
        let (_tmp, loaded) = load_model(tag, &model);
        for be in ["cpu", "vulkan", "metal"] {
            assert!(
                refuse_unimplemented_arch_on(loaded.config(), be).is_ok(),
                "{tag} should allow {be}"
            );
        }
        let err = refuse_unimplemented_arch_on(loaded.config(), "expert_parallel")
            .expect_err("EP backend must refuse drafter")
            .to_string();
        assert!(
            err.contains("CPU, Vulkan, and Metal only") && err.contains("expert_parallel"),
            "{tag}: {err}"
        );

        let cpu_err = loaded
            .generate_cpu(" !", 2, None, |_| {})
            .expect_err("autoregressive generate_cpu must refuse drafter")
            .to_string();
        assert!(
            cpu_err.contains("ctx_other") || cpu_err.contains("autoregressive"),
            "{tag}: {cpu_err}"
        );
    }
}

#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn eagle3_vulkan_matches_cpu() {
    let Some(_) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let prof_ops = infr_testkit::env_config().prof.ops;
    if prof_ops {
        infr_prof_rt::arm_device_report();
    }

    let d2t = [2i64, 7, 13, 19, 21];
    let (ne, tgt_ne) = (32usize, 24usize);
    let feats: Vec<f32> = (0..(2 * 3 * tgt_ne))
        .map(|i| ((i as f32 * 0.13).sin()) * 0.4)
        .collect();

    for (tag, norm_before_fc, norm_before_residual, with_tok_output) in [
        ("eagle3-full-vk", true, true, true),
        ("eagle3-inherited-vk", false, false, false),
    ] {
        let model = eagle3_model(
            with_tok_output,
            with_tok_output,
            with_tok_output.then_some(d2t.as_slice()),
            norm_before_fc,
            norm_before_residual,
        );
        let (_tmp, loaded) = load_model_with_prof(tag, &model, prof_ops);
        let mut cpu = loaded.eagle3_cpu_session(32).expect("eagle3 cpu session");
        let mut vk = loaded
            .eagle3_vulkan_session(32)
            .expect("eagle3 vulkan session");

        let enc_cpu = cpu.encode_target_features(&feats).expect("cpu encode");
        let enc_vk = vk.encode_target_features(&feats).expect("vk encode");
        let enc_diff = max_abs_diff(&enc_cpu, &enc_vk);
        assert!(enc_diff < 5e-3, "{tag} encoder diff: {enc_diff}");

        let step0_embds: Vec<f32> = (0..2 * ne).map(|i| (i as f32 * 0.07).cos() * 0.3).collect();
        let (out0_cpu, out0_vk) = if with_tok_output {
            (
                cpu.forward_step(&[3, 11], &enc_cpu, 0).expect("cpu step0"),
                vk.forward_step(&[3, 11], &enc_vk, 0).expect("vk step0"),
            )
        } else {
            (
                cpu.forward_step_with_embds(&step0_embds, &enc_cpu, 0)
                    .expect("cpu step0 embds"),
                vk.forward_step_with_embds(&step0_embds, &enc_vk, 0)
                    .expect("vk step0 embds"),
            )
        };
        let h0_diff = max_abs_diff(&out0_cpu.h_next, &out0_vk.h_next);
        let hn0_diff = max_abs_diff(&out0_cpu.hidden_normed, &out0_vk.hidden_normed);
        assert!(h0_diff < 5e-3, "{tag} step0 h_next diff: {h0_diff}");
        assert!(
            hn0_diff < 5e-3,
            "{tag} step0 hidden_normed diff: {hn0_diff}"
        );

        let mut max_logit_diff = 0.0f32;
        if with_tok_output {
            for (idx, (&c, &v)) in out0_cpu.logits.iter().zip(&out0_vk.logits).enumerate() {
                if c.is_infinite() {
                    assert_eq!(v, f32::NEG_INFINITY, "{tag} non-draft idx {idx}");
                } else {
                    max_logit_diff = max_logit_diff.max((c - v).abs());
                }
            }
            assert!(
                max_logit_diff < 5e-3,
                "{tag} step0 logits diff: {max_logit_diff}"
            );
        } else {
            assert!(out0_vk.logits.is_empty());
        }

        let step1_embd: Vec<f32> = (0..ne).map(|i| (i as f32 * 0.19).sin() * 0.25).collect();
        let (out1_cpu, out1_vk) = if with_tok_output {
            (
                cpu.forward_step(&[7], &out0_cpu.h_next[ne..2 * ne], 2)
                    .expect("cpu step1"),
                vk.forward_step(&[7], &out0_vk.h_next[ne..2 * ne], 2)
                    .expect("vk step1"),
            )
        } else {
            (
                cpu.forward_step_with_embds(&step1_embd, &out0_cpu.h_next[ne..2 * ne], 2)
                    .expect("cpu step1 embds"),
                vk.forward_step_with_embds(&step1_embd, &out0_vk.h_next[ne..2 * ne], 2)
                    .expect("vk step1 embds"),
            )
        };
        let h1_diff = max_abs_diff(&out1_cpu.h_next, &out1_vk.h_next);
        assert!(h1_diff < 5e-3, "{tag} step1 h_next diff: {h1_diff}");
        println!(
            "{tag}: enc_diff={enc_diff:e}, step0_h={h0_diff:e}, step0_hn={hn0_diff:e}, step0_logits={max_logit_diff:e}, step1_h={h1_diff:e}"
        );
    }
}

#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn dflash_vulkan_matches_cpu() {
    let Some(_) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let prof_ops = infr_testkit::env_config().prof.ops;
    if prof_ops {
        infr_prof_rt::arm_device_report();
    }

    let d2t = [1i64, 4, 8, 15, 22];
    let (ne, n_ctx) = (32usize, 2usize);
    let feats: Vec<f32> = (0..(n_ctx * 2 * ne))
        .map(|i| ((i as f32 * 0.11).sin()) * 0.35)
        .collect();
    let draft_toks = [3u32, 9, 14];
    let draft_embds: Vec<f32> = (0..(draft_toks.len() * ne))
        .map(|i| ((i as f32 * 0.17).cos()) * 0.25)
        .collect();

    for (tag, shared_kv) in [
        ("dflash-shared-kv-bidir-swa-vk", true),
        ("dflash-separate-kv-bidir-swa-vk", false),
    ] {
        // BidirectionalLeftWindow(3) SWA without attn_sinks (Vulkan -DBIDIR refuses sinks).
        let model = dflash_model(2, shared_kv, false, Some(3), false, Some(&d2t));
        let (_tmp, loaded) = load_model_with_prof(tag, &model, prof_ops);
        let mut cpu = loaded.dflash_cpu_session(32).expect("dflash cpu session");
        let mut vk = loaded
            .dflash_vulkan_session(32)
            .expect("dflash vulkan session");

        let inj_cpu = cpu.inject_target_kv(&feats, 0).expect("cpu inject");
        let inj_vk = vk.inject_target_kv(&feats, 0).expect("vk inject");
        let inj_diff = max_abs_diff(&inj_cpu, &inj_vk);
        assert!(inj_diff < 5e-3, "{tag} inject diff: {inj_diff}");

        let tok_cpu = cpu
            .draft_tokens(&draft_toks, n_ctx)
            .expect("cpu draft_tokens");
        let tok_vk = vk
            .draft_tokens(&draft_toks, n_ctx)
            .expect("vk draft_tokens");
        let h_tok_diff = max_abs_diff(&tok_cpu.hidden, &tok_vk.hidden);
        let mut l_tok_diff = 0.0f32;
        for (idx, (&c, &v)) in tok_cpu.logits.iter().zip(&tok_vk.logits).enumerate() {
            if c.is_infinite() {
                assert_eq!(v, f32::NEG_INFINITY, "{tag} non-draft idx {idx}");
            } else {
                l_tok_diff = l_tok_diff.max((c - v).abs());
            }
        }
        assert!(
            h_tok_diff < 5e-3,
            "{tag} draft_tokens hidden diff: {h_tok_diff}"
        );
        assert!(
            l_tok_diff < 5e-3,
            "{tag} draft_tokens logits diff: {l_tok_diff}"
        );

        let emb_cpu = cpu
            .draft_embds(&draft_embds, n_ctx)
            .expect("cpu draft_embds");
        let emb_vk = vk.draft_embds(&draft_embds, n_ctx).expect("vk draft_embds");
        let h_emb_diff = max_abs_diff(&emb_cpu.hidden, &emb_vk.hidden);
        assert!(
            h_emb_diff < 5e-3,
            "{tag} draft_embds hidden diff: {h_emb_diff}"
        );
        println!(
            "{tag}: inject={inj_diff:e}, draft_tokens_h={h_tok_diff:e}, draft_tokens_logits={l_tok_diff:e}, draft_embds_h={h_emb_diff:e}"
        );
    }

    // Standalone bidirectional `dflash` logits on Vulkan via `text_diffusion_logits_vulkan`.
    let standalone_model = dflash_model(2, false, false, None, false, None);
    let (_tmp, loaded) = load_model_with_prof("dflash-standalone-vk", &standalone_model, prof_ops);
    let prompt_ids: Vec<u32> = vec![3, 7, 11, 17, 5, 13];
    let want = loaded
        .text_diffusion_logits_cpu(&prompt_ids)
        .expect("cpu standalone dflash logits");
    let got = loaded
        .text_diffusion_logits_vulkan(&prompt_ids)
        .expect("vk standalone dflash logits");
    let diff = max_abs_diff(&want, &got);
    assert!(
        diff < 5e-3,
        "dflash standalone bidirectional logits diff: {diff}"
    );
    let got_1 = loaded
        .text_diffusion_logits_vulkan(&prompt_ids[..1])
        .expect("vk standalone 1-tok dflash logits");
    assert!(
        max_abs_diff(&got[..VOCAB], &got_1) > 1e-2,
        "dflash standalone Vulkan row 0 must react to bidirectional context"
    );
    println!("dflash-standalone-vk (6 tok): max_abs_diff={diff:e}");
}

#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn gemma4_assistant_vulkan_matches_cpu() {
    let Some(_) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let prof_ops = infr_testkit::env_config().prof.ops;
    if prof_ops {
        infr_prof_rt::arm_device_report();
    }

    let model = gemma4_assistant_model();
    let (_tmp, loaded) = load_model_with_prof("gemma4-assistant-vk", &model, prof_ops);
    let mut cpu = loaded
        .gemma4_assistant_cpu_session(32)
        .expect("assistant cpu session");
    let mut vk = loaded
        .gemma4_assistant_vulkan_session(32)
        .expect("assistant vulkan session");

    let (backbone, nkv, hd_swa, hd_full) = (48usize, 2, 8, 16);
    let kv_len = 3usize;
    let start_pos = 1usize;
    let rows = 2usize;

    let k_swa: Vec<f32> = (0..(kv_len * nkv * hd_swa))
        .map(|i| (i as f32 * 0.17).sin() * 0.3)
        .collect();
    let v_swa: Vec<f32> = (0..(kv_len * nkv * hd_swa))
        .map(|i| (i as f32 * 0.23).cos() * 0.3)
        .collect();
    let k_full: Vec<f32> = (0..(kv_len * nkv * hd_full))
        .map(|i| (i as f32 * 0.19).cos() * 0.3)
        .collect();
    let v_full: Vec<f32> = (0..(kv_len * nkv * hd_full))
        .map(|i| (i as f32 * 0.29).sin() * 0.3)
        .collect();

    for sess in [&mut cpu, &mut vk] {
        sess.seed_shared_kv(true, &k_swa, &v_swa, 0)
            .expect("seed swa");
        sess.seed_shared_kv(false, &k_full, &v_full, 0)
            .expect("seed full");
    }

    let target_embds: Vec<f32> = (0..(rows * backbone))
        .map(|i| (i as f32 * 0.09).sin() * 0.25)
        .collect();
    let inp_h: Vec<f32> = (0..(rows * backbone))
        .map(|i| (i as f32 * 0.13).cos() * 0.25)
        .collect();

    let got_cpu = cpu
        .forward_step(&target_embds, &inp_h, kv_len, start_pos)
        .expect("cpu forward_step");
    let got_vk = vk
        .forward_step(&target_embds, &inp_h, kv_len, start_pos)
        .expect("vk forward_step");
    let logits_diff = max_abs_diff(&got_cpu.logits, &got_vk.logits);
    let h_next_diff = max_abs_diff(&got_cpu.h_next, &got_vk.h_next);
    println!("gemma4-assistant-vk: logits_diff={logits_diff:e}, h_next_diff={h_next_diff:e}");
    assert!(
        logits_diff < 5e-3,
        "gemma4-assistant Vulkan logits diff: {logits_diff}"
    );
    assert!(
        h_next_diff < 5e-3,
        "gemma4-assistant Vulkan h_next diff: {h_next_diff}"
    );
}

#[cfg(metal_backend)]
#[test]
fn eagle3_metal_matches_cpu() {
    if infr_metal::MetalBackend::new().is_err() {
        infr_testkit::note_skip(&"no Metal GPU available");
        return;
    }
    let prof_ops = infr_testkit::env_config().prof.ops;
    let d2t = [2i64, 7, 13, 19, 21];
    let (ne, tgt_ne) = (32usize, 24usize);
    let feats: Vec<f32> = (0..(2 * 3 * tgt_ne))
        .map(|i| ((i as f32 * 0.13).sin()) * 0.4)
        .collect();

    for (tag, norm_before_fc, norm_before_residual, with_tok_output) in [
        ("eagle3-full-mtl", true, true, true),
        ("eagle3-inherited-mtl", false, false, false),
    ] {
        let model = eagle3_model(
            with_tok_output,
            with_tok_output,
            with_tok_output.then_some(d2t.as_slice()),
            norm_before_fc,
            norm_before_residual,
        );
        let (_tmp, loaded) = load_model_with_prof(tag, &model, prof_ops);
        let mut cpu = loaded.eagle3_cpu_session(32).expect("eagle3 cpu session");
        let mut mtl = loaded
            .eagle3_metal_session(32)
            .expect("eagle3 metal session");
        mtl.observe_dispatches(true);

        let enc_cpu = cpu.encode_target_features(&feats).expect("cpu encode");
        let enc_mtl = mtl.encode_target_features(&feats).expect("mtl encode");
        let enc_diff = max_abs_diff(&enc_cpu, &enc_mtl);
        assert!(enc_diff < 5e-3, "{tag} encoder diff: {enc_diff}");

        let step0_embds: Vec<f32> = (0..2 * ne).map(|i| (i as f32 * 0.07).cos() * 0.3).collect();
        let (out0_cpu, out0_mtl) = if with_tok_output {
            (
                cpu.forward_step(&[3, 11], &enc_cpu, 0).expect("cpu step0"),
                mtl.forward_step(&[3, 11], &enc_mtl, 0).expect("mtl step0"),
            )
        } else {
            (
                cpu.forward_step_with_embds(&step0_embds, &enc_cpu, 0)
                    .expect("cpu step0 embds"),
                mtl.forward_step_with_embds(&step0_embds, &enc_mtl, 0)
                    .expect("mtl step0 embds"),
            )
        };
        let h0_diff = max_abs_diff(&out0_cpu.h_next, &out0_mtl.h_next);
        let hn0_diff = max_abs_diff(&out0_cpu.hidden_normed, &out0_mtl.hidden_normed);
        assert!(h0_diff < 5e-3, "{tag} step0 h_next diff: {h0_diff}");
        assert!(
            hn0_diff < 5e-3,
            "{tag} step0 hidden_normed diff: {hn0_diff}"
        );

        let mut max_logit_diff = 0.0f32;
        if with_tok_output {
            for (idx, (&c, &m)) in out0_cpu.logits.iter().zip(&out0_mtl.logits).enumerate() {
                if c.is_infinite() {
                    assert_eq!(m, f32::NEG_INFINITY, "{tag} non-draft idx {idx}");
                } else {
                    max_logit_diff = max_logit_diff.max((c - m).abs());
                }
            }
            assert!(
                max_logit_diff < 5e-3,
                "{tag} step0 logits diff: {max_logit_diff}"
            );
        } else {
            assert!(out0_mtl.logits.is_empty());
        }

        let step1_embd: Vec<f32> = (0..ne).map(|i| (i as f32 * 0.19).sin() * 0.25).collect();
        let (out1_cpu, out1_mtl) = if with_tok_output {
            (
                cpu.forward_step(&[7], &out0_cpu.h_next[ne..2 * ne], 2)
                    .expect("cpu step1"),
                mtl.forward_step(&[7], &out0_mtl.h_next[ne..2 * ne], 2)
                    .expect("mtl step1"),
            )
        } else {
            (
                cpu.forward_step_with_embds(&step1_embd, &out0_cpu.h_next[ne..2 * ne], 2)
                    .expect("cpu step1 embds"),
                mtl.forward_step_with_embds(&step1_embd, &out0_mtl.h_next[ne..2 * ne], 2)
                    .expect("mtl step1 embds"),
            )
        };
        let h1_diff = max_abs_diff(&out1_cpu.h_next, &out1_mtl.h_next);
        assert!(h1_diff < 5e-3, "{tag} step1 h_next diff: {h1_diff}");

        let kernels = mtl.dispatched_kernel_names();
        assert!(
            kernels.iter().any(|k| k.starts_with("linear")),
            "{tag}: expected Metal linear kernel, got {kernels:?}"
        );
        assert!(
            kernels
                .iter()
                .any(|k| k.starts_with("attn") || k.starts_with("attention_")),
            "{tag}: expected Metal attention kernel, got {kernels:?}"
        );
        assert!(
            kernels.iter().any(|k| k.starts_with("rope_")),
            "{tag}: expected Metal RoPE kernel, got {kernels:?}"
        );
        println!(
            "{tag}: enc_diff={enc_diff:e}, step0_h={h0_diff:e}, step0_hn={hn0_diff:e}, step0_logits={max_logit_diff:e}, step1_h={h1_diff:e}"
        );
    }
}

#[cfg(metal_backend)]
#[test]
fn gemma4_assistant_metal_matches_cpu() {
    if infr_metal::MetalBackend::new().is_err() {
        infr_testkit::note_skip(&"no Metal GPU available");
        return;
    }
    let prof_ops = infr_testkit::env_config().prof.ops;
    let model = gemma4_assistant_model();
    let (_tmp, loaded) = load_model_with_prof("gemma4-assistant-mtl", &model, prof_ops);
    let mut cpu = loaded
        .gemma4_assistant_cpu_session(32)
        .expect("assistant cpu session");
    let mut mtl = loaded
        .gemma4_assistant_metal_session(32)
        .expect("assistant metal session");
    mtl.observe_dispatches(true);

    let (backbone, nkv, hd_swa, hd_full) = (48usize, 2, 8, 16);
    let kv_len = 3usize;
    let start_pos = 1usize;
    let rows = 2usize;

    let k_swa: Vec<f32> = (0..(kv_len * nkv * hd_swa))
        .map(|i| (i as f32 * 0.17).sin() * 0.3)
        .collect();
    let v_swa: Vec<f32> = (0..(kv_len * nkv * hd_swa))
        .map(|i| (i as f32 * 0.23).cos() * 0.3)
        .collect();
    let k_full: Vec<f32> = (0..(kv_len * nkv * hd_full))
        .map(|i| (i as f32 * 0.19).cos() * 0.3)
        .collect();
    let v_full: Vec<f32> = (0..(kv_len * nkv * hd_full))
        .map(|i| (i as f32 * 0.29).sin() * 0.3)
        .collect();

    for sess in [&mut cpu, &mut mtl] {
        sess.seed_shared_kv(true, &k_swa, &v_swa, 0)
            .expect("seed swa");
        sess.seed_shared_kv(false, &k_full, &v_full, 0)
            .expect("seed full");
    }

    let target_embds: Vec<f32> = (0..(rows * backbone))
        .map(|i| (i as f32 * 0.09).sin() * 0.25)
        .collect();
    let inp_h: Vec<f32> = (0..(rows * backbone))
        .map(|i| (i as f32 * 0.13).cos() * 0.25)
        .collect();

    let got_cpu = cpu
        .forward_step(&target_embds, &inp_h, kv_len, start_pos)
        .expect("cpu forward_step");
    let got_mtl = mtl
        .forward_step(&target_embds, &inp_h, kv_len, start_pos)
        .expect("mtl forward_step");

    let kernels = mtl.dispatched_kernel_names();
    assert!(
        kernels.iter().any(|k| k.starts_with("linear")),
        "gemma4-assistant: expected Metal linear kernel, got {kernels:?}"
    );
    assert!(
        kernels
            .iter()
            .any(|k| k.starts_with("attn") || k.starts_with("attention_")),
        "gemma4-assistant: expected Metal attention kernel, got {kernels:?}"
    );
    assert!(
        kernels.iter().any(|k| k.starts_with("qknormrope")),
        "gemma4-assistant: expected Metal QkNormRope kernel, got {kernels:?}"
    );

    let logits_diff = max_abs_diff(&got_cpu.logits, &got_mtl.logits);
    let h_next_diff = max_abs_diff(&got_cpu.h_next, &got_mtl.h_next);
    println!("gemma4-assistant-mtl: logits_diff={logits_diff:e}, h_next_diff={h_next_diff:e}");
    assert!(
        logits_diff < 5e-3,
        "gemma4-assistant Metal logits diff: {logits_diff}"
    );
    assert!(
        h_next_diff < 5e-3,
        "gemma4-assistant Metal h_next diff: {h_next_diff}"
    );
}
