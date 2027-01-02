//! The f64 reference of an attention case under its descriptor, and the bound it is held to.

use super::*;

/// `x` rounded to the narrow type `r` names, from f64 directly.
fn narrow(r: Round, x: f64) -> f64 {
    match r {
        Round::None => x,
        Round::F16 => f16::from_f64(x).to_f64(),
        Round::Bf16 => bf16::from_f64(x).to_f64(),
        Round::F16Exp15 => f16::from_f64(x * 32768.0).to_f64() / 32768.0,
    }
}

/// How far the rounding of `x` to `r` can move when `x` moves by up to `rel` of itself: zero
/// where no rounding boundary lies within `x(1 ± rel)`, else the distance between the two
/// values the rounding reaches. Rounding is monotone, so the two ends tell.
pub(super) fn narrow_step(r: Round, x: f64, rel: f64) -> f64 {
    narrow(r, x * (1.0 + rel)) - narrow(r, x * (1.0 - rel))
}

/// What the descriptor says the kernel rounds, as the reference applies it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Roundings {
    pub(super) q: Round,
    pub(super) k: Round,
    pub(super) v: Round,
    pub(super) p: Round,
    pub(super) tile: Option<usize>,
}

/// The roundings `prec` declares, or why the reference cannot follow it: the three-pass
/// attention's scaled Q has no case here (docs/backlog/per-kernel-attention-cases.md).
pub(super) fn roundings(prec: &Precision) -> Result<Roundings, String> {
    let Precision::Attention {
        q,
        k,
        v,
        s,
        p,
        q_scaled,
        kv_tile,
        ..
    } = *prec
    else {
        return Err(format!("{prec:?} is not an attention precision"));
    };
    if s != Round::None || q_scaled {
        return Err(format!(
            "{prec:?} stores its scores or scales Q: the three-pass attention, which this harness has no case for (docs/backlog/per-kernel-attention-cases.md)"
        ));
    }
    // A case's cache is f16 (or f32 for `attn.comp`), so a value read as stored is exact and one
    // decoded inline is rounded to f16.
    let read = |r: KvRead| match r {
        KvRead::Stored => Round::None,
        KvRead::F16Inline => Round::F16,
    };
    Ok(Roundings {
        q,
        k: read(k),
        v: read(v),
        p,
        tile: kv_tile.map(|t| t as usize),
    })
}

/// How the reference forms one row's softmax and how wide its bound is.
#[derive(Clone, Copy, Debug)]
pub(super) struct RowSpec {
    pub(super) scale: f64,
    /// What P is rounded to before P·V.
    pub(super) p: Round,
    /// Keys per online-softmax block, `None` for the row at once.
    pub(super) tile: Option<usize>,
    /// Keys per split-K partial, each restarting its running max (flash's `ksplit`).
    pub(super) split: Option<usize>,
    /// The length of the Q·K dot.
    pub(super) dot_len: usize,
    /// The most rescale `exp`s a weight passes through after its own.
    pub(super) chain: usize,
    /// Roundings on an output's accumulate path besides the adds across keys.
    pub(super) ops: usize,
}

/// One row's reference: per output, the value, the magnitude `Σ c_j P_j |v_j| / D` the RMS
/// unit is taken in, and the bound.
#[derive(Clone, Debug, Default)]
pub(super) struct RowRef {
    pub(super) want: Vec<f64>,
    mag: Vec<f64>,
    bound: Vec<f64>,
}

impl RowRef {
    fn extend(&mut self, other: Self) {
        self.want.extend(other.want);
        self.mag.extend(other.mag);
        self.bound.extend(other.bound);
    }

    /// `got` against the reference. Nothing is taken off the error before the RMS: no attention
    /// kernel here stores its output narrow, and P's flips stay in (the attention module doc).
    pub(super) fn score(&self, got: &[f32]) -> Score {
        let none = vec![0.0; got.len()];
        bound::score_each(got, &self.want, &self.mag, &self.bound, &none)
    }
}

/// The f64 softmax of `q` over the attended `keys` and `vals`, and its bound (the attention
/// module doc).
/// `extra_ds[j]` is any score error besides the dot's own (latent attention's absorbed/roped
/// query). `key_bias`, when present, adds `key_bias[j]` to key `j`'s scaled score.
pub(super) fn reference_row(
    spec: &RowSpec,
    q: &[f64],
    keys: &[&[f64]],
    vals: &[&[f64]],
    extra_ds: &[f64],
    key_bias: Option<&[f32]>,
) -> RowRef {
    let n = keys.len();
    assert!(n > 0 && vals.len() == n && extra_ds.len() == n);
    if let Some(kb) = key_bias {
        assert!(kb.len() >= n);
    }
    let width = vals[0].len();
    let gamma_dot = bound::BOUND_FACTOR * bound::gamma(spec.dot_len);
    let (mut s, mut ds) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for (j, (k, &extra)) in keys.iter().zip(extra_ds).enumerate() {
        let (mut dot, mut abs) = (0.0f64, 0.0f64);
        for (a, b) in q.iter().zip(k.iter()) {
            dot += a * b;
            abs += (a * b).abs();
        }
        let sj_raw = spec.scale * dot;
        let (sj, dsj) = match key_bias.map(|kb| f64::from(kb[j])) {
            Some(b) if b == f64::NEG_INFINITY => (f64::NEG_INFINITY, 0.0),
            Some(b) => {
                let sj = sj_raw + b;
                (
                    sj,
                    gamma_dot * spec.scale * abs
                        + SCALE_ULPS * ULP * sj_raw.abs()
                        + ULP * sj.abs()
                        + extra,
                )
            }
            None => (
                sj_raw,
                gamma_dot * spec.scale * abs + SCALE_ULPS * ULP * sj_raw.abs() + extra,
            ),
        };
        s.push(sj);
        ds.push(dsj);
    }
    let delta = ds.iter().copied().fold(0.0, f64::max);
    let row_max = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let rounds = spec.p != Round::None;
    // Each key's running max: its block's, within its split. Without a rounded P the blocks only
    // regroup the same `exp(s_j - M)`, so every key takes the row's.
    let mut m = vec![row_max; n];
    if rounds {
        let seg = spec.split.unwrap_or(n);
        let tile = spec.tile.unwrap_or(n);
        for s0 in (0..n).step_by(seg) {
            let s1 = (s0 + seg).min(n);
            let mut run = f64::NEG_INFINITY;
            for b0 in (s0..s1).step_by(tile) {
                let b1 = (b0 + tile).min(s1);
                run = s[b0..b1].iter().copied().fold(run, f64::max);
                m[b0..b1].fill(run);
            }
        }
    }
    let c: Vec<f64> = m.iter().map(|&mj| (mj - row_max).exp()).collect();
    let e: Vec<f64> = (0..n).map(|j| (s[j] - m[j]).exp()).collect();
    let p: Vec<f64> = e.iter().map(|&x| narrow(spec.p, x)).collect();
    let d: f64 = (0..n).map(|j| c[j] * e[j]).sum();
    let exp_rel = |x: f64, count: f64| (EXP_ULPS_BASE * count + EXP_ULPS_PER_ARG * x) * ULP;
    let (mut rho, mut kappa, mut flip) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for j in 0..n {
        if s[j] == f64::NEG_INFINITY {
            continue;
        }
        if rounds {
            let x = m[j] - s[j];
            rho[j] = (ds[j] + delta + ULP * x).exp() * (1.0 + exp_rel(x, 1.0)) - 1.0;
            let y = row_max - m[j];
            kappa[j] = (delta + ULP * y).exp() * (1.0 + exp_rel(y, spec.chain as f64)) - 1.0;
            flip[j] = narrow_step(spec.p, e[j], rho[j]);
        } else {
            let z = row_max - s[j];
            rho[j] = (ds[j] + ULP * z).exp() * (1.0 + exp_rel(z, (spec.chain + 1) as f64)) - 1.0;
        }
    }
    let kmax = kappa.iter().copied().fold(0.0, f64::max);
    let rmax = rho.iter().copied().fold(0.0, f64::max);
    let g_acc = bound::BOUND_FACTOR * bound::gamma(n + spec.ops);
    let shrink = 1.0 / (1.0 - (rmax + kmax + g_acc));
    let mut out = RowRef::default();
    for dim in 0..width {
        let (mut num, mut mag) = (0.0f64, 0.0f64);
        for j in 0..n {
            num += c[j] * p[j] * vals[j][dim];
            mag += (c[j] * p[j] * vals[j][dim]).abs();
        }
        let (o, mag) = (num / d, mag / d);
        let (mut soft, mut flips, mut blocks) = (0.0f64, 0.0f64, 0.0f64);
        for j in 0..n {
            let v = vals[j][dim];
            if rounds {
                soft += c[j] * e[j] * rho[j] * o.abs();
                flips += c[j] * flip[j] * v.abs();
                blocks += c[j] * kappa[j] * (p[j] * v - o * e[j]).abs();
            } else {
                soft += c[j] * e[j] * rho[j] * (v - o).abs();
            }
        }
        let flips = flips * (1.0 + kmax) / d * shrink;
        let soft = soft * (1.0 + kmax) / d;
        let accumulate = g_acc * (mag + o.abs());
        out.want.push(o);
        out.mag.push(mag);
        out.bound
            .push((accumulate + soft + blocks / d) * shrink + flips + NORM_ULPS * ULP * o.abs());
    }
    out
}

/// The reference spec of a kernel's row: its descriptor's roundings, and how many rescales and
/// combine steps its shape puts on a weight and an output (from [`attn_order_of`]).
fn row_spec(order: &AttnOrder, r: &Roundings, scale: f64, dot_len: usize, n: usize) -> RowSpec {
    let tile = order.tile.min(n.max(1));
    let blocks = n.div_ceil(tile).max(1);
    let splits = order.split.map_or(1, |s| n.div_ceil(s).max(1));
    RowSpec {
        scale,
        p: r.p,
        tile: r.tile,
        split: order.split.filter(|_| r.p != Round::None),
        dot_len,
        // The blocks after a weight's own, and the combine's.
        chain: blocks + 1,
        // A rescale multiply per block and a multiply-add per split in the combine, and the
        // combine's own multiply.
        ops: blocks + 2 * splits + 1,
    }
}

/// The f64 copy of `xs` rounded as `r` says.
fn rounded(r: Round, xs: &[f32]) -> Vec<f64> {
    xs.iter()
        .map(|&x| f64::from(emulate::round(r, x)))
        .collect()
}

/// The reference of an `Op::Attention` case run under `prec` with shape `order`: every query row
/// and head, in the output's order. `scale` is the scale the op was given.
pub(super) fn attention_reference(
    case: &AttnCase,
    inp: &AttnInputs,
    prec: &Precision,
    order: &AttnOrder,
    scale: f64,
) -> Result<RowRef, String> {
    let rows: Vec<usize> = (0..case.rows).collect();
    attention_reference_rows(case, inp, prec, order, scale, &rows)
}

/// [`attention_reference`] of the query rows `rows` alone, in their order.
pub(super) fn attention_reference_rows(
    case: &AttnCase,
    inp: &AttnInputs,
    prec: &Precision,
    order: &AttnOrder,
    scale: f64,
    rows: &[usize],
) -> Result<RowRef, String> {
    reference_rows(case, inp, prec, order, scale, rows, None)
}

/// [`attention_reference`] with an attention sink a head: head `h` also attends a key of score
/// `sinks[h]` whose value is zero, which is what the sink adds to its softmax.
pub(super) fn attention_reference_sinks(
    case: &AttnCase,
    inp: &AttnInputs,
    prec: &Precision,
    order: &AttnOrder,
    scale: f64,
    sinks: &[f32],
) -> Result<RowRef, String> {
    let rows: Vec<usize> = (0..case.rows).collect();
    reference_rows(case, inp, prec, order, scale, &rows, Some(sinks))
}

fn reference_rows(
    case: &AttnCase,
    inp: &AttnInputs,
    prec: &Precision,
    order: &AttnOrder,
    scale: f64,
    rows: &[usize],
    sinks: Option<&[f32]>,
) -> Result<RowRef, String> {
    let r = roundings(prec)?;
    let (q, k, v) = (
        rounded(r.q, &inp.q),
        rounded(r.k, &inp.k),
        rounded(r.v, &inp.v),
    );
    let hd_k = case.hd_k();
    let hd_v = case.hd;
    let mut out = RowRef::default();
    for &row in rows {
        let n = case.pos() + row + 1;
        for h in 0..case.nh {
            let kvh = h / (case.nh / case.nkv);
            let at_k = |j: usize| (j * case.nkv + kvh) * hd_k;
            let at_v = |j: usize| (j * case.nkv + kvh) * hd_v;
            let mut keys: Vec<&[f64]> = (0..n).map(|j| &k[at_k(j)..at_k(j) + hd_k]).collect();
            let mut vals: Vec<&[f64]> = (0..n).map(|j| &v[at_v(j)..at_v(j) + hd_v]).collect();
            let qh = &q[(row * case.nh + h) * hd_k..][..hd_k];
            // The key along Q whose scaled score is the sink.
            let sink = sinks.map(|sinks| {
                let along = f64::from(sinks[h]) / (scale * qh.iter().map(|x| x * x).sum::<f64>());
                let key: Vec<f64> = qh.iter().map(|x| x * along).collect();
                (key, vec![0.0; hd_v])
            });
            if let Some((key, val)) = &sink {
                keys.push(key);
                vals.push(val);
            }
            let n = keys.len();
            let spec = row_spec(order, &r, scale, hd_k, n);
            out.extend(reference_row(&spec, qh, &keys, &vals, &vec![0.0; n], None));
        }
    }
    Ok(out)
}

/// The reference of a latent attention case: the absorbed query `wk_bᵀ·q_nope` and rotated `q_pe`
/// exact, their error bounds carried into each score, the softmax over the latent cache (with
/// optional `key_bias`), and the `wv_b` projection with the latent output's bound carried through
/// it.
pub(super) fn mla_reference(
    case: &AttnCase,
    inp: &MlaInputs,
    prec: &Precision,
    order: &AttnOrder,
    rows: &[usize],
) -> Result<RowRef, String> {
    let r = roundings(prec)?;
    let key_len = MLA_LORA + MLA_ROPE;
    let qd = MLA_NOPE + MLA_ROPE;
    let q = rounded(r.q, &inp.q);
    let cache = rounded(r.k, &inp.cache);
    let scale = mla_scale();
    let freqs = infr_core::math::rope_freqs(10_000.0, MLA_ROPE);
    let gamma_absorb = bound::BOUND_FACTOR * bound::gamma(MLA_NOPE);
    let gamma_rot = bound::BOUND_FACTOR * bound::gamma(2);
    let gamma_proj = bound::BOUND_FACTOR * bound::gamma(MLA_LORA + 2);
    let mut out = RowRef::default();
    for &row in rows {
        let abs_pos = case.pos() + row;
        let n = abs_pos + 1;
        let keys: Vec<&[f64]> = (0..n).map(|j| &cache[j * key_len..][..key_len]).collect();
        let vals: Vec<&[f64]> = (0..n).map(|j| &cache[j * key_len..][..MLA_LORA]).collect();
        let row_bias = inp.key_bias.as_deref().map(|kb| &kb[row * case.kv..][..n]);
        for h in 0..case.nh {
            let qhead = &q[(row * case.nh + h) * qd..][..qd];
            let qn = &qhead[..MLA_NOPE];
            let q_pe = &qhead[MLA_NOPE..];
            let mut qf = vec![0.0f64; key_len];
            let mut dq = vec![0.0f64; key_len];
            for (lat, (qf, dq)) in qf.iter_mut().zip(&mut dq).take(MLA_LORA).enumerate() {
                let w = &inp.wk[(h * MLA_LORA + lat) * MLA_NOPE..][..MLA_NOPE];
                let (mut sum, mut abs) = (0.0, 0.0);
                for (&a, &b) in w.iter().zip(qn) {
                    sum += f64::from(a) * b;
                    abs += (f64::from(a) * b).abs();
                }
                *qf = sum;
                *dq = gamma_absorb * abs;
            }
            for p in 0..MLA_ROPE / 2 {
                let mut ang = abs_pos as f32 * freqs[p];
                if let Some(ff) = &inp.freq_factors {
                    ang /= ff[p];
                }
                let (s, c) = f64::from(ang).sin_cos();
                let (i0, i1) = (2 * p, 2 * p + 1);
                let (a, b) = (q_pe[i0], q_pe[i1]);
                qf[MLA_LORA + i0] = a * c - b * s;
                qf[MLA_LORA + i1] = a * s + b * c;
                let rot_err = (a.abs() + b.abs()) * (crate::ops::ROPE_SINCOS_ABS + gamma_rot);
                dq[MLA_LORA + i0] = rot_err;
                dq[MLA_LORA + i1] = rot_err;
            }
            let extra: Vec<f64> = keys
                .iter()
                .map(|k| {
                    scale
                        * dq.iter()
                            .zip(k.iter())
                            .map(|(a, b)| a * b.abs())
                            .sum::<f64>()
                })
                .collect();
            let spec = row_spec(order, &r, scale, key_len, n);
            let lat = reference_row(&spec, &qf, &keys, &vals, &extra, row_bias);
            for d in 0..MLA_VHD {
                let w = |i: usize| f64::from(inp.wv[h * MLA_LORA * MLA_VHD + i + d * MLA_LORA]);
                let (mut want, mut mag, mut bnd, mut terms) = (0.0, 0.0, 0.0, 0.0);
                for i in 0..MLA_LORA {
                    let wi = w(i);
                    want += lat.want[i] * wi;
                    terms += (lat.want[i] * wi).abs();
                    mag += lat.mag[i] * wi.abs();
                    bnd += lat.bound[i] * wi.abs();
                }
                out.want.push(want);
                out.mag.push(mag + terms);
                out.bound.push(bnd + gamma_proj * terms);
            }
        }
    }
    Ok(out)
}

/// Latent attention's score scale: `1/√(nope + rope)`, as DeepSeek V2/V3 set it.
pub(super) fn mla_scale() -> f64 {
    1.0 / ((MLA_NOPE + MLA_ROPE) as f64).sqrt()
}
