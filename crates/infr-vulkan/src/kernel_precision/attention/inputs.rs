//! The seeded operands of the attention and latent attention cases.

use super::*;

/// A value uniform in `[-a, a)` from `rng`, rounded as `round` says.
fn uniform(rng: &mut Lcg, a: f32, round: Round) -> f32 {
    let u = (rng.bits() & 0xFF_FFFF) as f32 / (1u64 << 24) as f32;
    emulate::round(round, (2.0 * u - 1.0) * a)
}

/// A value uniform in `[-a, a)` from `rng`, rounded to f16.
fn uniform_f16(rng: &mut Lcg, a: f32) -> f32 {
    uniform(rng, a, Round::F16)
}

/// The spread of Q's and K's elements: uniform in `[-QK_SPREAD, QK_SPREAD)`, so the scaled
/// scores have a standard deviation near 2 whatever the head dim, and a row's weights run from
/// near one down past `exp(-8)`, as a model's do.
const QK_SPREAD: f32 = 2.5;

/// The decades the values span, with random signs.
const V_DECADES: f32 = 2.0;

/// One attention op's operands, as the GPU reads them: Q `[rows, nh, hd]` (f16 values, uploaded
/// as f32 and cast in the graph), K and V `[cap, nkv, hd]` in f16.
pub(super) struct AttnInputs {
    pub(super) q: Vec<f32>,
    pub(super) k: Vec<f32>,
    pub(super) v: Vec<f32>,
    /// The cache's rows: `kv` rounded up to the 256-row tile every kernel may over-read.
    pub(super) cap: usize,
}

/// The cache rows a case allocates.
fn cache_rows(kv: usize) -> usize {
    kv.div_ceil(256) * 256
}

/// Seeded operands for `case`, f16 values. Rows past `kv` in the cache are zero.
pub(super) fn attn_inputs(case: &AttnCase, seed: u64) -> AttnInputs {
    inputs_rounded(case, seed, Round::F16)
}

/// Seeded operands for `case` whose values are f32's own, most of them not f16 values: for
/// `attn.comp`, which reads Q, K and V in f32 (`ATTN_F32_Q`), so a kernel that rounded any of
/// them narrower would move its output.
pub(super) fn f32_inputs(case: &AttnCase, seed: u64) -> AttnInputs {
    inputs_rounded(case, seed, Round::None)
}

fn inputs_rounded(case: &AttnCase, seed: u64, round: Round) -> AttnInputs {
    let hd_k = case.hd_k();
    let hd_v = case.hd;
    let mut rng = Lcg::new(seed ^ (case.rows * 7919 + case.kv * 31 + hd_k) as u64);
    let cap = cache_rows(case.kv);
    let q = (0..case.rows * case.nh * hd_k)
        .map(|_| uniform(&mut rng, QK_SPREAD, round))
        .collect();
    let live_k = case.kv * case.nkv * hd_k;
    let mut k = vec![0.0f32; cap * case.nkv * hd_k];
    for x in &mut k[..live_k] {
        *x = uniform(&mut rng, QK_SPREAD, round);
    }
    let v = if case.kind == Kind::MlaFlash {
        // In latent attention V is the first `hd_v` (512) columns of each `hd_k` (576)-wide key
        // row. Keep `v` packed at width `hd_v` for the reference/floor while the GPU binds `k`
        // for both K and V at stride `hd_k`.
        let mut v = vec![0.0f32; cap * case.nkv * hd_v];
        for j in 0..case.kv {
            v[j * hd_v..][..hd_v].copy_from_slice(&k[j * hd_k..][..hd_v]);
        }
        v
    } else {
        let mut v = vec![0.0f32; cap * case.nkv * hd_v];
        for x in &mut v[..case.kv * case.nkv * hd_v] {
            *x = emulate::round(round, rng.value(false, V_DECADES));
        }
        v
    };
    AttnInputs { q, k, v, cap }
}

/// Operands whose scores climb along the keys: every Q element near one and every key a ramp
/// that raises the scaled score by `RAMP_SCORES` over the cache, plus noise on each score. Across
/// a 32-key half block the rise is `32·RAMP_SCORES / kv`: at a few hundred keys that is far
/// above the noise, so a row's running max moves inside every half block; at thousands it is
/// near the noise, and the max moves inside many half blocks, not all. A kernel that blocks keys
/// by another width than it declares then rounds much of its P against another max. The rise is
/// gentle enough that a row's weight spreads over a few dozen keys.
const RAMP_SCORES: f32 = 8.0;

/// The noise on the ramp's Q and K elements.
const RAMP_NOISE: f32 = 0.05;

pub(super) fn ramp_inputs(case: &AttnCase, seed: u64) -> AttnInputs {
    let mut inp = attn_inputs(case, seed);
    let mut rng = Lcg::new(seed ^ 0x7a3d);
    let hd_k = case.hd_k();
    let hd_v = case.hd;
    for x in &mut inp.q {
        *x = emulate::round(Round::F16, 1.0 + uniform_f16(&mut rng, RAMP_NOISE));
    }
    let step = RAMP_SCORES / (case.kv as f32 * (hd_k as f32).sqrt());
    let row = case.nkv * hd_k;
    for (j, krow) in inp.k[..case.kv * row].chunks_mut(row).enumerate() {
        for x in &mut *krow {
            *x = emulate::round(
                Round::F16,
                step * j as f32 + uniform_f16(&mut rng, RAMP_NOISE),
            );
        }
        if case.kind == Kind::MlaFlash {
            inp.v[j * hd_v..][..hd_v].copy_from_slice(&krow[..hd_v]);
        }
    }
    inp
}

/// The latent attention operands: Q `[rows, nh, nope + rope]` (f32, its rope half zero unless
/// `freq_factors` is exercised), the latent cache `[cap, lora + rope]` in f16, the f32 absorption
/// and output weights, and optional `freq_factors` / `key_bias`.
pub(super) struct MlaInputs {
    pub(super) q: Vec<f32>,
    pub(super) cache: Vec<f32>,
    pub(super) wk: Vec<f32>,
    pub(super) wv: Vec<f32>,
    pub(super) freq_factors: Option<Vec<f32>>,
    pub(super) key_bias: Option<Vec<f32>>,
    pub(super) cap: usize,
}

/// Seeded latent attention operands. When `ff` is false the rope half of Q is zero, so the
/// rotation leaves it zero and the scores are the absorbed query's dot with the latent half alone;
/// when `ff` is true `q_pe` is populated and `freq_factors` carries YaRN divisors so the rotation
/// path runs end to end. When `bias` is true `key_bias` carries finite score biases and `-inf`
/// masks on a subset of earlier keys. The weights are scaled so the absorbed query is about Q's
/// size.
pub(super) fn mla_inputs(case: &AttnCase, seed: u64) -> MlaInputs {
    let (ff, bias) = match case.kind {
        Kind::Mla { ff, bias, .. } => (ff, bias),
        _ => (false, false),
    };
    let mut rng = Lcg::new(seed ^ (case.rows * 7919 + case.kv) as u64);
    let qd = MLA_NOPE + MLA_ROPE;
    let mut q = vec![0.0f32; case.rows * case.nh * qd];
    let q_fill = if ff { qd } else { MLA_NOPE };
    for head in q.chunks_mut(qd) {
        for x in &mut head[..q_fill] {
            *x = uniform_f16(&mut rng, QK_SPREAD);
        }
    }
    let key_len = MLA_LORA + MLA_ROPE;
    let cap = cache_rows(case.kv);
    let mut cache = vec![0.0f32; cap * key_len];
    for x in &mut cache[..case.kv * key_len] {
        *x = uniform_f16(&mut rng, QK_SPREAD);
    }
    let wscale = 1.0 / (MLA_NOPE as f32).sqrt();
    let wk = (0..case.nh * MLA_LORA * MLA_NOPE)
        .map(|_| rng.value(false, 1.0) * wscale)
        .collect();
    let wv = (0..case.nh * MLA_LORA * MLA_VHD)
        .map(|_| rng.value(false, 1.0) / (MLA_LORA as f32).sqrt())
        .collect();
    let freq_factors = ff.then(|| {
        (0..MLA_ROPE / 2)
            .map(|p| 1.0 + (p % 8) as f32 * 5.0)
            .collect()
    });
    let key_bias = bias.then(|| {
        let mut kb = Vec::with_capacity(case.rows * case.kv);
        for row in 0..case.rows {
            let own = case.pos() + row;
            for j in 0..case.kv {
                let v = uniform(&mut rng, 2.0, Round::None);
                // Mask a fraction of earlier keys with `-inf` while keeping each row's own key
                // live, exercising both finite additive bias and `-inf` score masking.
                kb.push(if (j + row) % 13 == 5 && j < own {
                    f32::NEG_INFINITY
                } else {
                    v
                });
            }
        }
        kb
    });
    MlaInputs {
        q,
        cache,
        wk,
        wv,
        freq_factors,
        key_bias,
        cap,
    }
}
