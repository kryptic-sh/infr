//! One-layer `hc_mult = 1` DeepSeek V4 synthetic fixtures (ratio-0, CSA, and HCA) checked
//! end-to-end against a host computation written from the mathematical definition, over both
//! batched prefill and token-by-token decode.
//!
//! llama.cpp asserts `hyper_connection.count == 4` and forces a Hadamard rotation on the CSA
//! indexer cache (`docs/models/deepseek-v4-oracle.md`), so no external oracle can run an
//! `hc_mult = 1` file. With one residual stream (`hc_mult = 1`), the entire forward pass —
//! Sinkhorn hyper-connections, Q-LoRA + weightless Q norm, MQA `[nope | rope]` tail RoPE with
//! compressed-tier YaRN scaling, sliding-window attention with sinks, HCA / overlapping CSA
//! compressors, CSA lightning indexer + top-k bias, backward attention de-rope, grouped output
//! projection, sqrt-softplus MoE (both bias-routed and hash-routed) with per-layer SwiGLU clamps,
//! shared expert, and hyper-connection head — is tractable to evaluate directly from the GGUF
//! weights on the host.

use super::*;
use infr_core::DType;
use infr_llama::seam::{ForcedLogits, ForcedOn, PrefillHead};

const HCA_RATIO: usize = 128;
const CSA_RATIO: usize = 4;

/// Build a one-layer `hc_mult = 1` DeepSeek V4 fixture at `compress_ratio`, with YaRN rope
/// scaling attached whenever the layer is compressed so compressed-tier RoPE divisors are
/// exercised across the `[nope | rope]` tail too.
fn dsv4_hc1_model(
    compress_ratio: usize,
    swa_window: usize,
    hash_routed: bool,
) -> (Dsv4Dims, SyntheticModel) {
    let base = dsv4_dims();
    let dims = Dsv4Dims {
        compress_ratios: vec![compress_ratio],
        hash_layer_count: usize::from(hash_routed),
        hc_mult: 1,
        hc_sinkhorn_iters: 2,
        hc_eps: 1e-6,
        swa_window,
        // Small distinct clamps so pre-SiLU clamping on both routed and shared experts actually
        // engages on random weights instead of remaining an unreached bound.
        swiglu_clamp_exp: vec![0.35],
        swiglu_clamp_shexp: Some(vec![0.25]),
        indexer: IndexerDims {
            n_head: 8,
            head_size: 24,
            top_k: 3,
        },
        ..base
    };
    let mut m = dsv4_model(&dims);
    for (k, v) in m.meta.iter_mut() {
        if k == "deepseek4.context_length" {
            *v = Meta::U32(384);
        }
    }
    if compress_ratio != 0 {
        // Same parameters tested in `synthetic_deepseek4_rope_scaling_keys_are_read`: pairs 0..=4
        // unscaled (1.0), pairs 5..=7 ramped (16/11, 8/3, 16.0).
        m.meta.extend([
            (
                "deepseek4.rope.scaling.type".to_string(),
                Meta::Str("yarn".into()),
            ),
            ("deepseek4.rope.scaling.factor".to_string(), Meta::F32(16.0)),
            (
                "deepseek4.rope.scaling.original_context_length".to_string(),
                Meta::U32(65536),
            ),
        ]);
        m.meta.sort_by(|a, b| a.0.cmp(&b.0));
    }
    (dims, m)
}

/// Deterministic prompt ids across `0..vocab` (avoiding BOS/EOS conventions, though none apply
/// here), longer than `PROMPT` so tests span sliding windows and multiple compressed blocks.
fn hc1_prompt(len: usize, vocab: usize, salt: u64) -> Vec<u32> {
    (0..len as u64)
        .map(|i| (infr_testkit::gguf::splitmix64(i ^ (salt << 32)) % vocab as u64) as u32)
        .collect()
}

/// Look up a tensor's host f32 values from a [`SyntheticModel`] by exact name.
fn tensor_f64(m: &SyntheticModel, name: &str) -> Vec<f64> {
    m.tensors
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("missing tensor {name} in synthetic model"))
        .values()
        .into_iter()
        .map(f64::from)
        .collect()
}

fn opt_tensor_f64(m: &SyntheticModel, name: &str) -> Option<Vec<f64>> {
    m.tensors
        .iter()
        .find(|t| t.name == name)
        .map(|t| t.values().into_iter().map(f64::from).collect())
}

fn meta_f64(m: &SyntheticModel, key: &str) -> Option<f64> {
    m.meta.iter().find(|(k, _)| k == key).map(|(_, v)| match v {
        Meta::F32(x) => f64::from(*x),
        Meta::U32(x) => f64::from(*x),
        other => panic!("unexpected meta type for {key}: {other:?}"),
    })
}

fn meta_str<'a>(m: &'a SyntheticModel, key: &str) -> Option<&'a str> {
    m.meta.iter().find(|(k, _)| k == key).map(|(_, v)| match v {
        Meta::Str(s) => s.as_str(),
        other => panic!("unexpected meta type for {key}: {other:?}"),
    })
}

fn matvec(w: &[f64], x: &[f64], out: usize) -> Vec<f64> {
    let inn = x.len();
    assert_eq!(w.len(), out * inn, "matvec shape mismatch");
    (0..out)
        .map(|o| {
            w[o * inn..(o + 1) * inn]
                .iter()
                .zip(x)
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn rmsnorm(x: &[f64], w: Option<&[f64]>, eps: f64) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let s = 1.0 / (ms + eps).sqrt();
    match w {
        Some(w) => x.iter().zip(w).map(|(v, g)| v * s * g).collect(),
        None => x.iter().map(|v| v * s).collect(),
    }
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// NORM-paired tail RoPE over the last `rope_dim` elements of `row`, in place.
fn rope_tail(
    row: &mut [f64],
    pos: usize,
    rope_dim: usize,
    theta: f64,
    divisors: &[f64],
    backward: bool,
) {
    if rope_dim == 0 {
        return;
    }
    let nope = row.len() - rope_dim;
    let sign = if backward { -1.0 } else { 1.0 };
    for (p, &div) in divisors.iter().enumerate() {
        let ang = pos as f64 * theta.powf(-2.0 * p as f64 / rope_dim as f64) / div;
        let (s, c) = ang.sin_cos();
        let s = s * sign;
        let (a, b) = (row[nope + 2 * p], row[nope + 2 * p + 1]);
        row[nope + 2 * p] = a * c - b * s;
        row[nope + 2 * p + 1] = a * s + b * c;
    }
}

/// YaRN per-pair frequency divisors from definition (`rope_yarn` in ggml), matching
/// `deepseek4`'s compressed-layer RoPE when `rope.scaling.type == "yarn"`.
fn yarn_divisors(m: &SyntheticModel, rope_dim: usize, theta: f64) -> Vec<f64> {
    let pairs = rope_dim / 2;
    if meta_str(m, "deepseek4.rope.scaling.type") != Some("yarn") {
        return vec![1.0; pairs];
    }
    let factor = meta_f64(m, "deepseek4.rope.scaling.factor").unwrap_or(1.0);
    let orig_ctx = meta_f64(m, "deepseek4.rope.scaling.original_context_length")
        .unwrap_or_else(|| meta_f64(m, "deepseek4.context_length").expect("context_length"));
    let freq_scale = 1.0 / factor;
    let corr = |nr: f64| {
        rope_dim as f64 * (orig_ctx / (nr * std::f64::consts::TAU)).ln() / (2.0 * theta.ln())
    };
    let hi = (rope_dim - 1) as i64;
    let start = (corr(32.0).floor() as i64).clamp(0, hi);
    let end = (corr(1.0).ceil() as i64).clamp(0, hi);
    let span = ((end - start) as f64).max(0.001);
    (0..pairs)
        .map(|p| {
            let ramp = 1.0 - ((p as f64 - start as f64) / span).clamp(0.0, 1.0);
            let s = freq_scale + (1.0 - freq_scale) * ramp;
            1.0 / s
        })
        .collect()
}

/// Single-stream Sinkhorn normalisation at `hc = 1`: 1x1 softmax (`1 + eps`), then one
/// normalisation over `src` and `n_iter - 1` `(dst, src)` rounds.
fn sinkhorn_1x1(logit: f64, hc_eps: f64, n_iter: usize) -> f64 {
    let _ = logit; // exp(logit - logit) = 1 for any finite 1x1 matrix
    let mut v = 1.0 + hc_eps;
    v /= v + hc_eps;
    for _ in 1..n_iter {
        v /= v + hc_eps;
        v /= v + hc_eps;
    }
    v
}

struct HostCompressor {
    width: usize,
    ratio: usize,
    overlap: bool,
    rope_dim: usize,
    rope_theta: f64,
    rope_divisors: Vec<f64>,
    eps: f64,
    f16_kv: bool,
    kv_w: Vec<f64>,
    gate_w: Vec<f64>,
    ape_w: Vec<f64>,
    norm_w: Vec<f64>,
    state_kv: Vec<Vec<f64>>,
    state_score: Vec<Vec<f64>>,
    cache: Vec<Vec<f64>>,
}

impl HostCompressor {
    fn load(
        m: &SyntheticModel,
        d: &Dsv4Dims,
        is_lid: bool,
        eps: f64,
        rope_divisors: Vec<f64>,
        f16_kv: bool,
    ) -> Self {
        let (prefix, width, ratio) = if is_lid {
            ("indexer_compressor", d.indexer.head_size, CSA_RATIO)
        } else {
            ("attn_compressor", d.head_dim, d.compress_ratios[0])
        };
        Self {
            width,
            ratio,
            overlap: ratio == CSA_RATIO,
            rope_dim: d.rope_dim,
            rope_theta: f64::from(d.compress_rope_theta),
            rope_divisors,
            eps,
            f16_kv,
            kv_w: tensor_f64(m, &format!("blk.0.{prefix}_kv.weight")),
            gate_w: tensor_f64(m, &format!("blk.0.{prefix}_gate.weight")),
            ape_w: tensor_f64(m, &format!("blk.0.{prefix}_ape.weight")),
            norm_w: tensor_f64(m, &format!("blk.0.{prefix}_norm.weight")),
            state_kv: Vec::new(),
            state_score: Vec::new(),
            cache: Vec::new(),
        }
    }

    fn pool_block(&self, pos: usize) -> Vec<f64> {
        let (width, ratio, overlap) = (self.width, self.ratio, self.overlap);
        let blk = (pos + 1) / ratio - 1;
        let mut slots: Vec<(&[f64], Vec<f64>)> = Vec::new();
        let zero = vec![0.0; width];
        let neg_inf = vec![f64::NEG_INFINITY; width];
        if overlap {
            for i in 0..ratio {
                match (blk * ratio + i).checked_sub(ratio) {
                    Some(p) => slots.push((
                        &self.state_kv[p][..width],
                        self.state_score[p][..width].to_vec(),
                    )),
                    None => slots.push((&zero[..], neg_inf.clone())),
                }
            }
        }
        let off = if overlap { width } else { 0 };
        for i in 0..ratio {
            let p = blk * ratio + i;
            slots.push((
                &self.state_kv[p][off..off + width],
                self.state_score[p][off..off + width].to_vec(),
            ));
        }
        let mut pooled: Vec<f64> = (0..width)
            .map(|ch| {
                let m = slots
                    .iter()
                    .map(|s| s.1[ch])
                    .fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = slots.iter().map(|s| (s.1[ch] - m).exp()).collect();
                let den: f64 = exps.iter().sum();
                exps.iter()
                    .zip(&slots)
                    .map(|(e, s)| e * s.0[ch])
                    .sum::<f64>()
                    / den
            })
            .collect();
        pooled = rmsnorm(&pooled, Some(&self.norm_w), self.eps);
        rope_tail(
            &mut pooled,
            blk * ratio,
            self.rope_dim,
            self.rope_theta,
            &self.rope_divisors,
            false,
        );
        pooled
    }

    fn push(&mut self, pos: usize, hn: &[f64]) {
        let sw = if self.overlap {
            2 * self.width
        } else {
            self.width
        };
        let kv = matvec(&self.kv_w, hn, sw);
        let mut sc = matvec(&self.gate_w, hn, sw);
        let ape_row = &self.ape_w[(pos % self.ratio) * sw..(pos % self.ratio + 1) * sw];
        for (s, &a) in sc.iter_mut().zip(ape_row) {
            *s += a;
        }
        self.state_kv.push(kv);
        self.state_score.push(sc);
        if (pos + 1).is_multiple_of(self.ratio) {
            let row = self.pool_block(pos);
            self.cache.push(quantize_kv(row, self.f16_kv));
        }
    }
}

fn quantize_kv(row: Vec<f64>, f16_kv: bool) -> Vec<f64> {
    if f16_kv {
        row.into_iter()
            .map(|v| f64::from(half::f16::from_f32(v as f32).to_f32()))
            .collect()
    } else {
        row
    }
}

/// Host weights and state for a one-layer `hc_mult = 1` DeepSeek V4 model, extracted straight
/// from [`SyntheticModel`] without calling into `infr_llama`.
struct HostDsv4 {
    d: Dsv4Dims,
    f16_kv: bool,
    eps: f64,
    rope_theta: f64,
    rope_divisors: Vec<f64>,
    exp_weights_scale: f64,
    // Model-level weights
    token_embd: Vec<f64>,
    output_norm: Vec<f64>,
    output_w: Vec<f64>,
    out_hc_fn: Vec<f64>,
    out_hc_base: Vec<f64>,
    out_hc_scale: Vec<f64>,
    // Layer 0 HC + norms
    hc_attn_fn: Vec<f64>,
    hc_attn_base: Vec<f64>,
    hc_attn_scale: Vec<f64>,
    attn_norm: Vec<f64>,
    hc_ffn_fn: Vec<f64>,
    hc_ffn_base: Vec<f64>,
    hc_ffn_scale: Vec<f64>,
    ffn_norm: Vec<f64>,
    // Attention
    attn_sinks: Vec<f64>,
    attn_q_a: Vec<f64>,
    attn_q_a_norm: Vec<f64>,
    attn_q_b: Vec<f64>,
    attn_kv: Vec<f64>,
    attn_kv_a_norm: Vec<f64>,
    attn_output_a: Vec<f64>,
    attn_output_b: Vec<f64>,
    // Compressors and CSA indexer
    attn_comp: Option<HostCompressor>,
    lid_comp: Option<HostCompressor>,
    ix_proj: Option<Vec<f64>>,
    ix_q_b: Option<Vec<f64>>,
    // MoE + shared expert
    router: Vec<f64>,
    exp_probs_b: Option<Vec<f64>>,
    tid2eid: Option<Vec<usize>>,
    gate_exps: Vec<f64>,
    up_exps: Vec<f64>,
    down_exps: Vec<f64>,
    gate_shexp: Vec<f64>,
    up_shexp: Vec<f64>,
    down_shexp: Vec<f64>,
    // Sequential raw KV cache built token-by-token
    raw_kv: Vec<Vec<f64>>,
    // Track minimum margin at top-k / router boundaries + whether compressed keys moved logits
    min_indexer_margin: f64,
    min_router_margin: f64,
    max_comp_effect: f64,
    max_topk_drop_effect: f64,
    clamped_exp: usize,
    clamped_shexp: usize,
}

impl HostDsv4 {
    fn from_model(d: Dsv4Dims, m: &SyntheticModel, f16_kv: bool) -> Self {
        assert_eq!(d.n_layer(), 1, "expected a one-layer fixture");
        assert_eq!(d.hc_mult, 1, "expected hc_mult = 1");
        let ratio = d.compress_ratios[0];
        let eps = meta_f64(m, "deepseek4.attention.layer_norm_rms_epsilon").expect("rms eps");
        let rope_theta = if ratio == 0 {
            meta_f64(m, "deepseek4.rope.freq_base").expect("rope_theta")
        } else {
            f64::from(d.compress_rope_theta)
        };
        let rope_divisors = if ratio == 0 {
            vec![1.0; d.rope_dim / 2]
        } else {
            yarn_divisors(m, d.rope_dim, rope_theta)
        };
        let exp_weights_scale = meta_f64(m, "deepseek4.expert_weights_scale").expect("exp scale");
        let tid2eid = opt_tensor_f64(m, "blk.0.ffn_gate_tid2eid.weight")
            .map(|v| v.into_iter().map(|x| x as usize).collect());
        let attn_comp = (ratio != 0)
            .then(|| HostCompressor::load(m, &d, false, eps, rope_divisors.clone(), f16_kv));
        let lid_comp = (ratio == CSA_RATIO)
            .then(|| HostCompressor::load(m, &d, true, eps, rope_divisors.clone(), f16_kv));
        Self {
            d,
            f16_kv,
            eps,
            rope_theta,
            rope_divisors,
            exp_weights_scale,
            token_embd: tensor_f64(m, "token_embd.weight"),
            output_norm: tensor_f64(m, "output_norm.weight"),
            output_w: tensor_f64(m, "output.weight"),
            out_hc_fn: tensor_f64(m, "output_hc_fn.weight"),
            out_hc_base: tensor_f64(m, "output_hc_base.weight"),
            out_hc_scale: tensor_f64(m, "output_hc_scale.weight"),
            hc_attn_fn: tensor_f64(m, "blk.0.hc_attn_fn.weight"),
            hc_attn_base: tensor_f64(m, "blk.0.hc_attn_base.weight"),
            hc_attn_scale: tensor_f64(m, "blk.0.hc_attn_scale.weight"),
            attn_norm: tensor_f64(m, "blk.0.attn_norm.weight"),
            hc_ffn_fn: tensor_f64(m, "blk.0.hc_ffn_fn.weight"),
            hc_ffn_base: tensor_f64(m, "blk.0.hc_ffn_base.weight"),
            hc_ffn_scale: tensor_f64(m, "blk.0.hc_ffn_scale.weight"),
            ffn_norm: tensor_f64(m, "blk.0.ffn_norm.weight"),
            attn_sinks: tensor_f64(m, "blk.0.attn_sinks.weight"),
            attn_q_a: tensor_f64(m, "blk.0.attn_q_a.weight"),
            attn_q_a_norm: tensor_f64(m, "blk.0.attn_q_a_norm.weight"),
            attn_q_b: tensor_f64(m, "blk.0.attn_q_b.weight"),
            attn_kv: tensor_f64(m, "blk.0.attn_kv.weight"),
            attn_kv_a_norm: tensor_f64(m, "blk.0.attn_kv_a_norm.weight"),
            attn_output_a: tensor_f64(m, "blk.0.attn_output_a.weight"),
            attn_output_b: tensor_f64(m, "blk.0.attn_output_b.weight"),
            attn_comp,
            lid_comp,
            ix_proj: opt_tensor_f64(m, "blk.0.indexer.proj.weight"),
            ix_q_b: opt_tensor_f64(m, "blk.0.indexer.attn_q_b.weight"),
            router: tensor_f64(m, "blk.0.ffn_gate_inp.weight"),
            exp_probs_b: opt_tensor_f64(m, "blk.0.exp_probs_b.bias"),
            tid2eid,
            gate_exps: tensor_f64(m, "blk.0.ffn_gate_exps.weight"),
            up_exps: tensor_f64(m, "blk.0.ffn_up_exps.weight"),
            down_exps: tensor_f64(m, "blk.0.ffn_down_exps.weight"),
            gate_shexp: tensor_f64(m, "blk.0.ffn_gate_shexp.weight"),
            up_shexp: tensor_f64(m, "blk.0.ffn_up_shexp.weight"),
            down_shexp: tensor_f64(m, "blk.0.ffn_down_shexp.weight"),
            raw_kv: Vec::new(),
            min_indexer_margin: f64::INFINITY,
            min_router_margin: f64::INFINITY,
            max_comp_effect: 0.0,
            max_topk_drop_effect: 0.0,
            clamped_exp: 0,
            clamped_shexp: 0,
        }
    }

    fn hc_mix_layer(
        &self,
        res: &[f64],
        fn_w: &[f64],
        base: &[f64],
        scale: &[f64],
    ) -> (f64, f64, f64) {
        let normed = rmsnorm(res, None, self.eps);
        let mixes = matvec(fn_w, &normed, 3);
        let hc_eps = f64::from(self.d.hc_eps);
        let pre = sigmoid(mixes[0] * scale[0] + base[0]) + hc_eps;
        let post = 2.0 * sigmoid(mixes[1] * scale[1] + base[1]);
        let comb = sinkhorn_1x1(
            mixes[2] * scale[2] + base[2],
            hc_eps,
            self.d.hc_sinkhorn_iters,
        );
        (pre, post, comb)
    }

    fn attend(&self, pos: usize, q: &[f64], raw_lo: usize, comp_indices: &[usize]) -> Vec<f64> {
        let (nh, hd) = (self.d.n_head, self.d.head_dim);
        let scale = 1.0 / (hd as f64).sqrt();
        let comp_cache = self.attn_comp.as_ref().map_or(&[][..], |c| &c.cache[..]);
        let mut out = vec![0.0; nh * hd];
        for h in 0..nh {
            let qh = &q[h * hd..(h + 1) * hd];
            let mut scores = Vec::with_capacity((pos + 1 - raw_lo) + comp_indices.len());
            for kv in &self.raw_kv[raw_lo..=pos] {
                scores.push(scale * dot(qh, kv));
            }
            for &cj in comp_indices {
                scores.push(scale * dot(qh, &comp_cache[cj]));
            }
            let sink = self.attn_sinks[h];
            let mx = scores.iter().copied().fold(sink, f64::max);
            let exps: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
            let denom = exps.iter().sum::<f64>() + (sink - mx).exp();
            let oh = &mut out[h * hd..(h + 1) * hd];
            let raw_cnt = pos + 1 - raw_lo;
            for (jj, kv) in self.raw_kv[raw_lo..=pos].iter().enumerate() {
                let w = exps[jj] / denom;
                for (o, &v) in oh.iter_mut().zip(kv) {
                    *o += w * v;
                }
            }
            for (t, &cj) in comp_indices.iter().enumerate() {
                let w = exps[raw_cnt + t] / denom;
                for (o, &v) in oh.iter_mut().zip(&comp_cache[cj]) {
                    *o += w * v;
                }
            }
        }
        out
    }

    fn select_csa_blocks(&mut self, pos: usize, hn: &[f64], qr: &[f64]) -> Vec<usize> {
        let visible = (pos + 1) / CSA_RATIO;
        if visible == 0 {
            return Vec::new();
        }
        let ix_nh = self.d.indexer.n_head;
        let ix_hd = self.d.indexer.head_size;
        let mut iq = matvec(self.ix_q_b.as_ref().expect("ix_q_b"), qr, ix_nh * ix_hd);
        for head in iq.chunks_mut(ix_hd) {
            rope_tail(
                head,
                pos,
                self.d.rope_dim,
                self.rope_theta,
                &self.rope_divisors,
                false,
            );
        }
        let iw = matvec(self.ix_proj.as_ref().expect("ix_proj"), hn, ix_nh);
        let scale = 1.0 / ((ix_hd * ix_nh) as f64).sqrt();
        let lid_cache = &self.lid_comp.as_ref().expect("lid_comp").cache;
        let mut scored: Vec<(f64, usize)> = (0..visible)
            .map(|j| {
                let k = &lid_cache[j];
                let s: f64 = (0..ix_nh)
                    .map(|h| iw[h] * scale * dot(&iq[h * ix_hd..(h + 1) * ix_hd], k).max(0.0))
                    .sum();
                (s, j)
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let top_k = visible.min(self.d.indexer.top_k);
        if visible > top_k {
            let margin = scored[top_k - 1].0 - scored[top_k].0;
            self.min_indexer_margin = self.min_indexer_margin.min(margin);
        }
        let mut sel: Vec<usize> = scored.into_iter().take(top_k).map(|(_, j)| j).collect();
        sel.sort_unstable();
        sel
    }

    fn eval_step(&mut self, pos: usize, tok: u32) -> Vec<f64> {
        let ne = self.d.n_embd;
        let nh = self.d.n_head;
        let hd = self.d.head_dim;
        let ratio = self.d.compress_ratios[0];

        // 1. Token embedding + hc_widen (identity at hc_mult = 1)
        let res0 = self.token_embd[tok as usize * ne..(tok as usize + 1) * ne].to_vec();

        // 2. Attention hyper-connection wrap-pre + attn_norm
        let (pre_attn, post_attn, comb_attn) = self.hc_mix_layer(
            &res0,
            &self.hc_attn_fn,
            &self.hc_attn_base,
            &self.hc_attn_scale,
        );
        let hn_attn_in: Vec<f64> = res0.iter().map(|&v| v * pre_attn).collect();
        let hn_attn = rmsnorm(&hn_attn_in, Some(&self.attn_norm), self.eps);

        // 3. Q-LoRA + weightless per-head Q norm + tail RoPE
        let qa = matvec(&self.attn_q_a, &hn_attn, self.d.q_lora_rank);
        let qr = rmsnorm(&qa, Some(&self.attn_q_a_norm), self.eps);
        let mut q = matvec(&self.attn_q_b, &qr, nh * hd);
        for head in q.chunks_mut(hd) {
            let normed = rmsnorm(head, None, self.eps);
            head.copy_from_slice(&normed);
            rope_tail(
                head,
                pos,
                self.d.rope_dim,
                self.rope_theta,
                &self.rope_divisors,
                false,
            );
        }

        // 4. Raw MQA KV + norm + tail RoPE
        let mut kv = matvec(&self.attn_kv, &hn_attn, hd);
        kv = rmsnorm(&kv, Some(&self.attn_kv_a_norm), self.eps);
        rope_tail(
            &mut kv,
            pos,
            self.d.rope_dim,
            self.rope_theta,
            &self.rope_divisors,
            false,
        );
        self.raw_kv.push(quantize_kv(kv, self.f16_kv));

        // 5. Compressed tier commit + selection
        let comp_indices: Vec<usize> = match ratio {
            0 => Vec::new(),
            HCA_RATIO => {
                self.attn_comp
                    .as_mut()
                    .expect("attn_comp")
                    .push(pos, &hn_attn);
                (0..(pos + 1) / HCA_RATIO).collect()
            }
            CSA_RATIO => {
                self.attn_comp
                    .as_mut()
                    .expect("attn_comp")
                    .push(pos, &hn_attn);
                self.lid_comp
                    .as_mut()
                    .expect("lid_comp")
                    .push(pos, &hn_attn);
                self.select_csa_blocks(pos, &hn_attn, &qr)
            }
            other => panic!("unexpected ratio {other}"),
        };

        // 6. Sliding-window + compressed-segment attention + backward de-rope + grouped Wo
        let raw_lo = if self.d.swa_window > 0 && pos + 1 > self.d.swa_window {
            pos + 1 - self.d.swa_window
        } else {
            0
        };
        let mut attn = self.attend(pos, &q, raw_lo, &comp_indices);
        if !comp_indices.is_empty() {
            let attn_no_comp = self.attend(pos, &q, raw_lo, &[]);
            let diff = attn
                .iter()
                .zip(&attn_no_comp)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            self.max_comp_effect = self.max_comp_effect.max(diff);
            if ratio == CSA_RATIO && comp_indices.len() < (pos + 1) / CSA_RATIO {
                let all_comp: Vec<usize> = (0..(pos + 1) / CSA_RATIO).collect();
                let attn_all = self.attend(pos, &q, raw_lo, &all_comp);
                let drop_diff = attn
                    .iter()
                    .zip(&attn_all)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f64, f64::max);
                self.max_topk_drop_effect = self.max_topk_drop_effect.max(drop_diff);
            }
        }
        for head in attn.chunks_mut(hd) {
            rope_tail(
                head,
                pos,
                self.d.rope_dim,
                self.rope_theta,
                &self.rope_divisors,
                true,
            );
        }
        let ogc = self.d.o_group_count;
        let olr = self.d.o_lora_rank;
        let hdg = (nh * hd) / ogc;
        let mut oa = Vec::with_capacity(ogc * olr);
        for grp in 0..ogc {
            let xg = &attn[grp * hdg..(grp + 1) * hdg];
            let wg = &self.attn_output_a[grp * olr * hdg..(grp + 1) * olr * hdg];
            oa.extend(matvec(wg, xg, olr));
        }
        let attn_sub = matvec(&self.attn_output_b, &oa, ne);

        // 7. Attention hyper-connection wrap-post
        let res_mid: Vec<f64> = attn_sub
            .iter()
            .zip(&res0)
            .map(|(&s, &r)| s * post_attn + r * comb_attn)
            .collect();

        // 8. FFN hyper-connection wrap-pre + ffn_norm
        let (pre_ffn, post_ffn, comb_ffn) = self.hc_mix_layer(
            &res_mid,
            &self.hc_ffn_fn,
            &self.hc_ffn_base,
            &self.hc_ffn_scale,
        );
        let hn_ffn_in: Vec<f64> = res_mid.iter().map(|&v| v * pre_ffn).collect();
        let hn_ffn = rmsnorm(&hn_ffn_in, Some(&self.ffn_norm), self.eps);

        // 9. Routed MoE (sqrt-softplus + hash or bias) + clamped SwiGLU + shared expert
        let r_logits = matvec(&self.router, &hn_ffn, self.d.n_expert);
        let probs: Vec<f64> = r_logits
            .iter()
            .map(|&v| {
                let sp = if v > 20.0 { v } else { (1.0 + v.exp()).ln() };
                sp.sqrt()
            })
            .collect();
        let selected: Vec<usize> = match (&self.tid2eid, &self.exp_probs_b) {
            (Some(table), None) => {
                let off = tok as usize * self.d.n_used;
                table[off..off + self.d.n_used].to_vec()
            }
            (None, Some(bias)) => {
                let mut scored: Vec<(f64, usize)> = probs
                    .iter()
                    .zip(bias)
                    .enumerate()
                    .map(|(e, (&p, &b))| (p + b, e))
                    .collect();
                scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                if scored.len() > self.d.n_used {
                    let margin = scored[self.d.n_used - 1].0 - scored[self.d.n_used].0;
                    self.min_router_margin = self.min_router_margin.min(margin);
                }
                scored
                    .into_iter()
                    .take(self.d.n_used)
                    .map(|(_, e)| e)
                    .collect()
            }
            _ => panic!("expected exactly one of tid2eid or exp_probs_b"),
        };
        let wsum: f64 = selected.iter().map(|&e| probs[e]).sum::<f64>().max(1e-20);
        let weights: Vec<f64> = selected
            .iter()
            .map(|&e| probs[e] / wsum * self.exp_weights_scale)
            .collect();

        let nff_e = self.d.n_ff_exp;
        let clamp_e = f64::from(self.d.swiglu_clamp_exp[0]);
        let mut ffn_sub = vec![0.0; ne];
        for (&e, &w) in selected.iter().zip(&weights) {
            let g_w = &self.gate_exps[e * nff_e * ne..(e + 1) * nff_e * ne];
            let u_w = &self.up_exps[e * nff_e * ne..(e + 1) * nff_e * ne];
            let d_w = &self.down_exps[e * ne * nff_e..(e + 1) * ne * nff_e];
            let g_v = matvec(g_w, &hn_ffn, nff_e);
            let u_v = matvec(u_w, &hn_ffn, nff_e);
            let act: Vec<f64> = g_v
                .iter()
                .zip(&u_v)
                .map(|(&g, &u)| {
                    if g > clamp_e || u.abs() > clamp_e {
                        self.clamped_exp += 1;
                    }
                    silu(g.min(clamp_e)) * u.clamp(-clamp_e, clamp_e)
                })
                .collect();
            let e_out = matvec(d_w, &act, ne);
            for (dst, &v) in ffn_sub.iter_mut().zip(&e_out) {
                *dst += w * v;
            }
        }

        let sff = self.d.shexp_ff();
        let clamp_s = f64::from(
            self.d
                .swiglu_clamp_shexp
                .as_ref()
                .map_or(self.d.swiglu_clamp_exp[0], |v| v[0]),
        );
        let sg = matvec(&self.gate_shexp, &hn_ffn, sff);
        let su = matvec(&self.up_shexp, &hn_ffn, sff);
        let sact: Vec<f64> = sg
            .iter()
            .zip(&su)
            .map(|(&g, &u)| {
                if g > clamp_s || u.abs() > clamp_s {
                    self.clamped_shexp += 1;
                }
                silu(g.min(clamp_s)) * u.clamp(-clamp_s, clamp_s)
            })
            .collect();
        let shexp_out = matvec(&self.down_shexp, &sact, ne);
        for (dst, &v) in ffn_sub.iter_mut().zip(&shexp_out) {
            *dst += v;
        }

        // 10. FFN hyper-connection wrap-post
        let res_out: Vec<f64> = ffn_sub
            .iter()
            .zip(&res_mid)
            .map(|(&s, &r)| s * post_ffn + r * comb_ffn)
            .collect();

        // 11. Model head: hyper-connection collapse + output_norm + output.weight
        let head_normed = rmsnorm(&res_out, None, self.eps);
        let hmix = matvec(&self.out_hc_fn, &head_normed, 1);
        let pre_head = sigmoid(hmix[0] * self.out_hc_scale[0] + self.out_hc_base[0])
            + f64::from(self.d.hc_eps);
        let hidden_out: Vec<f64> = res_out.iter().map(|&v| v * pre_head).collect();
        let final_normed = rmsnorm(&hidden_out, Some(&self.output_norm), self.eps);
        matvec(&self.output_w, &final_normed, self.d.vocab)
    }
}

/// Run [`SeamModel::forced_logits`] on `ForcedOn::Cpu` (prefill + decode) at `ubatch` on both
/// F32 (`1e-5` rel tol) and default F16 (`5e-4` rel tol) KV caches, and verify EVERY prefill row
/// and EVERY decode row matches [`HostDsv4`].
fn verify_hc1_tier(
    tag: &str,
    d: Dsv4Dims,
    m: &SyntheticModel,
    prompt: &[u32],
    n_decode: usize,
    ubatch: usize,
) {
    let tmp = TempGguf::write(tag, m);
    let model = infr_llama::SeamModel::load_with(
        tmp.path(),
        None,
        std::sync::Arc::new(infr_llama::EngineConfig::default()),
    )
    .expect("load hc1 synthetic deepseek4");
    assert_eq!(model.config().hc_mult, 1);
    assert_eq!(model.config().n_layer, 1);

    for (kv_dtype, rel_tol) in [(Some(DType::F32), 1e-5), (None, 5e-4)] {
        let forced: ForcedLogits = model
            .forced_logits(
                ForcedOn::Cpu,
                |ec| {
                    ec.device.ubatch = Some(ubatch);
                    ec.device.ubatch_specified = true;
                    if let Some(dt) = kv_dtype {
                        ec.kv.type_k = Some(dt);
                        ec.kv.type_k_specified = true;
                    }
                },
                prompt,
                n_decode,
                PrefillHead::All,
                None,
                |_, row| argmax(row) as u32,
            )
            .expect("forced CPU run");

        assert_eq!(forced.prefill_rows, prompt.len() - 1);
        assert_eq!(forced.decode_rows(), n_decode);
        let total_rows = forced.positions.len();
        assert_eq!(total_rows, prompt.len() - 1 + n_decode);
        assert_eq!(forced.seq.len(), total_rows + 1);

        let f16_kv = kv_dtype.is_none();
        let mut host = HostDsv4::from_model(d.clone(), m, f16_kv);
        let mut worst_rel = 0.0f64;
        for (row_idx, (&pos, &tok)) in forced
            .positions
            .iter()
            .zip(&forced.seq[..total_rows])
            .enumerate()
        {
            assert_eq!(pos, row_idx, "expected dense sequential positions");
            let want_f64 = host.eval_step(pos, tok);
            let want: Vec<f32> = want_f64.iter().map(|&x| x as f32).collect();
            let got = &forced.logits[row_idx * forced.vocab..(row_idx + 1) * forced.vocab];
            let dv = f64::from(max_abs_diff(got, &want));
            let scale = f64::from(rms(&want));
            assert!(scale > 1e-3, "pos {pos}: degenerate logits (rms {scale:e})");
            let rel = dv / scale;
            worst_rel = worst_rel.max(rel);
            let phase = if row_idx < forced.prefill_rows {
                "prefill"
            } else {
                "decode"
            };
            assert!(
                rel <= rel_tol,
                "{tag} {phase} pos {pos} (kv={kv_dtype:?}): max|Δ|={dv:e}, rms={scale:e}, \
                 rel={rel:e} > {rel_tol:e}"
            );
        }

        if d.compress_ratios[0] != 0 {
            assert!(
                host.rope_divisors
                    .iter()
                    .any(|&div| (div - 1.0).abs() > 0.1),
                "{tag}: expected non-trivial YaRN compressed-tier rope divisors, got {:?}",
                host.rope_divisors
            );
            assert!(
                host.max_comp_effect > 1e-3,
                "{tag}: compressed cache had negligible effect ({:e}) on attention output",
                host.max_comp_effect
            );
        }
        if d.compress_ratios[0] == CSA_RATIO {
            assert!(
                host.min_indexer_margin > 1e-3,
                "{tag}: CSA indexer top-k margin ({:e}) too close to a tie",
                host.min_indexer_margin
            );
            assert!(
                host.max_topk_drop_effect > 1e-3,
                "{tag}: CSA indexer top-k block dropping had negligible effect ({:e})",
                host.max_topk_drop_effect
            );
        }
        assert!(
            host.clamped_exp > 0 && host.clamped_shexp > 0,
            "{tag}: SwiGLU clamps never engaged (exp={}, shexp={})",
            host.clamped_exp,
            host.clamped_shexp
        );
        if d.hash_layer_count == 0 {
            assert!(
                host.min_router_margin > 1e-3,
                "{tag}: MoE router top-k margin ({:e}) too close to a tie",
                host.min_router_margin
            );
        }
        println!(
            "{tag} (kv={kv_dtype:?}): {total_rows} positions ({} prefill + {n_decode} decode), \
             worst rel = {worst_rel:e}, max comp Δ = {:e}",
            forced.prefill_rows, host.max_comp_effect
        );
    }
}

/// **One-layer `hc_mult = 1` ratio-0 baseline**: prefill across sliding-window boundary plus
/// decode, checking every row's logits against the host definition on both F32 and default F16 KV.
#[test]
fn synthetic_deepseek4_hc1_ratio0_matches_definition() {
    let (d, m) = dsv4_hc1_model(0, 16, false);
    let prompt = hc1_prompt(24, d.vocab, 11);
    verify_hc1_tier("ds4-hc1-r0", d, &m, &prompt, 5, 7);
}

/// **One-layer `hc_mult = 1` CSA tier**: overlapping 4:1 attention and LID compressors, YaRN
/// compressed-tier RoPE, lightning indexer (`top_k = 3` biting from pos 15), sliding window 16,
/// batched prefill ending mid-block (`ubatch = 10`) and decode completing blocks 7 & 8 — every
/// position verified against the host definition on both F32 and default F16 caches.
#[test]
fn synthetic_deepseek4_hc1_csa_matches_definition() {
    let (d, m) = dsv4_hc1_model(CSA_RATIO, 16, false);
    // 31 prompt tokens -> prefill rows 0..30 (chunks 10, 10, 10), then 6 decode steps (30..=35)
    // completing block 7 at 31 and block 8 at 35 while SWA=16 masks early raw keys.
    let prompt = hc1_prompt(31, d.vocab, 22);
    verify_hc1_tier("ds4-hc1-csa", d, &m, &prompt, 6, 10);
}

/// **One-layer `hc_mult = 1` HCA tier**: non-overlapping 128:1 compressor, YaRN compressed-tier
/// RoPE, sliding window 64, hash-routed MoE (`ffn_gate_tid2eid`), batched prefill ending
/// mid-block (`ubatch = 100`) and decode completing block 1 at position 255 — every position
/// verified against the host definition on both F32 and default F16 caches.
#[test]
fn synthetic_deepseek4_hc1_hca_matches_definition() {
    let (d, m) = dsv4_hc1_model(HCA_RATIO, 64, true);
    // 255 prompt tokens -> prefill rows 0..254 (chunks 100, 100, 54; block 0 at 127), then 6
    // decode steps (254..=259) completing block 1 at position 255 during decode.
    let prompt = hc1_prompt(255, d.vocab, 33);
    verify_hc1_tier("ds4-hc1-hca", d, &m, &prompt, 6, 100);
}
