//! DeltaNet and the short and causal convolutions.

use super::*;

/// A causal conv's sizes: `rr` input rows of `cc` channels, and `kk` taps per channel.
#[derive(Clone, Copy)]
struct ConvShape {
    rr: usize,
    cc: usize,
    kk: usize,
}

/// `Op::Conv1dSilu`: [`causal_conv`] over the `[rows, channels]` input `xs`, optional per-channel
/// `bias`, then SiLU. Leaves `st` holding the trailing `kk-1` rows of `xs`.
fn conv1d_silu(
    pool: &pool::SpinPool,
    xs: &[f32],
    ws: &[f32],
    bias: Option<&[f32]>,
    st: &mut [f32],
    out: &mut [f32],
    shape: ConvShape,
) {
    causal_conv(
        pool,
        &PlainRows { xs, cc: shape.cc },
        ws,
        st,
        out,
        shape,
        &|_, orow| {
            if let Some(bs) = bias {
                for (o, &b) in orow.iter_mut().zip(bs) {
                    *o += b;
                }
            }
            math::silu_slice(orow);
        },
    );
}

/// LFM's gated short convolution (`Op::ShortConv`): for each row `t` of `bcx = [B | C | X]`
/// (`[rows, 3·channels]`), `out[t] = C[t] ⊙ conv(B ⊙ X)[t]`, the conv being [`causal_conv`] with
/// no activation. `st` holds the trailing `kk-1` rows of `B ⊙ X` and is advanced in place.
///
/// `B ⊙ X` is formed as each tap reads it rather than stored: a multiply per tap is cheaper than
/// a separate pass writing a `[rows, channels]` intermediate, and the products are the same f32
/// values either way, so the result is bit-identical to building `B ⊙ X` first.
fn short_conv(
    pool: &pool::SpinPool,
    bcx: &[f32],
    ws: &[f32],
    st: &mut [f32],
    out: &mut [f32],
    shape: ConvShape,
) {
    let cc = shape.cc;
    causal_conv(
        pool,
        &GatedRows { bcx, cc },
        ws,
        st,
        out,
        shape,
        &|t, orow| {
            let c = &bcx[t * 3 * cc + cc..t * 3 * cc + 2 * cc];
            for (o, &cv) in orow.iter_mut().zip(c) {
                *o *= cv;
            }
        },
    );
}

/// The input sequence of a [`causal_conv`], read a row at a time.
trait ConvRows: Sync {
    /// `acc[ch] += row_r[ch] * w[ch]` for every channel.
    fn madd(&self, r: usize, w: &[f32], acc: &mut [f32]);
    /// `dst[ch] = row_r[ch]` for every channel.
    fn copy_row(&self, r: usize, dst: &mut [f32]);
}

/// A `[rows, channels]` input read as is.
struct PlainRows<'a> {
    xs: &'a [f32],
    cc: usize,
}

impl ConvRows for PlainRows<'_> {
    fn madd(&self, r: usize, w: &[f32], acc: &mut [f32]) {
        let x = &self.xs[r * self.cc..(r + 1) * self.cc];
        for ((a, &xv), &wv) in acc.iter_mut().zip(x).zip(w) {
            *a += xv * wv;
        }
    }

    fn copy_row(&self, r: usize, dst: &mut [f32]) {
        dst.copy_from_slice(&self.xs[r * self.cc..(r + 1) * self.cc]);
    }
}

/// `B ⊙ X` of `[B | C | X]` rows, multiplied as it is read.
struct GatedRows<'a> {
    bcx: &'a [f32],
    cc: usize,
}

impl GatedRows<'_> {
    fn bx(&self, r: usize) -> (&[f32], &[f32]) {
        let row = &self.bcx[r * 3 * self.cc..(r + 1) * 3 * self.cc];
        (&row[..self.cc], &row[2 * self.cc..])
    }
}

impl ConvRows for GatedRows<'_> {
    fn madd(&self, r: usize, w: &[f32], acc: &mut [f32]) {
        let (b, x) = self.bx(r);
        for (((a, &bv), &xv), &wv) in acc.iter_mut().zip(b).zip(x).zip(w) {
            *a += (bv * xv) * wv;
        }
    }

    fn copy_row(&self, r: usize, dst: &mut [f32]) {
        let (b, x) = self.bx(r);
        for ((d, &bv), &xv) in dst.iter_mut().zip(b).zip(x) {
            *d = bv * xv;
        }
    }
}

/// Depthwise causal conv with a fixed per-channel kernel `ws` (`[channels, kk]`) over the virtual
/// sequence `[st ‖ input]`, where `st` is the rolling history of the last `kk-1` input rows carried
/// across token batches: `out[t][ch] = Σ_{j<kk} virt[t+j][ch] · ws[ch·kk + j]`, then `post(t, row)`.
/// Leaves `st` holding the trailing `kk-1` rows of the virtual sequence.
///
/// Every output row reads only the virtual sequence, so rows are independent and run across the
/// pool. Each channel sums its taps from zero in ascending `j`, the order of a serial loop that
/// shifts the history per token, so the two are bit-identical (the tests hold this against such a
/// loop). The taps run as whole rows against a transposed kernel so the channel loop vectorizes.
fn causal_conv<R: ConvRows>(
    pool: &pool::SpinPool,
    input: &R,
    ws: &[f32],
    st: &mut [f32],
    out: &mut [f32],
    shape: ConvShape,
    post: &(dyn Fn(usize, &mut [f32]) + Sync),
) {
    let ConvShape { rr, cc, kk } = shape;
    let km1 = kk - 1;
    // `wt[j*cc + ch] = ws[ch*kk + j]`: tap `j` of every channel as one contiguous row.
    let mut wt = vec![0f32; kk * cc];
    for ch in 0..cc {
        for j in 0..kk {
            wt[j * cc + ch] = ws[ch * kk + j];
        }
    }
    {
        let hist: &[f32] = st;
        // Chunk `out` by row (chunk == cc, so the chunk index is the row); grain of 4 matches the
        // sibling row-parallel ops.
        pool.for_chunks_mut(out, cc, 4, &|t, orow| {
            orow.fill(0.0);
            for (j, wj) in wt.chunks_exact(cc).enumerate() {
                let i = t + j;
                if i < km1 {
                    let h = &hist[i * cc..(i + 1) * cc];
                    for ((o, &hv), &w) in orow.iter_mut().zip(h).zip(wj) {
                        *o += hv * w;
                    }
                } else {
                    input.madd(i - km1, wj, orow);
                }
            }
            post(t, orow);
        });
    }
    // New history = the trailing `km1` virtual rows. Ascending `j` reads old rows at `j + rr > j`,
    // which are not yet overwritten, so the shift runs in place.
    for j in 0..km1 {
        let i = rr + j;
        if i < km1 {
            st.copy_within(i * cc..(i + 1) * cc, j * cc);
        } else {
            input.copy_row(i - km1, &mut st[j * cc..(j + 1) * cc]);
        }
    }
}

/// Decay parameterization for [`delta_rule_scan`]: scalar per head (gated-DeltaNet) or
/// per-key-dim (Kimi Delta Attention).
#[derive(Clone, Copy)]
enum DecayMode<'a> {
    Scalar {
        af: &'a [f32],
        dtb: &'a [f32],
    },
    PerKeyDim {
        af: &'a [f32],
        dtb: &'a [f32],
        gate_lower_bound: Option<f32>,
    },
}

/// Parallel gated-delta-rule / KDA scan: ONE pool task per value head. The outer token scan is
/// inherently sequential (state S carries across tokens), but heads are fully independent — head
/// `h` touches only its own state slice `st[h*kd*vd..]`, writes only its own output columns, and
/// otherwise READS shared inputs (`kh_idx = h / (nv / nk)` when `grouped_heads`, else `h % nk`) —
/// so the whole per-head t-scan runs as one task. Returns `out` [rows, nv*vd]; mutates `st`
/// [nv, kd, vd] in place.
///
/// Each task scans its head's state slice where it lies: a copy, gathered back afterwards, would
/// move the whole state twice a call and dominate a one-row decode call.
#[expect(
    clippy::too_many_arguments,
    reason = "the pool, the q, k, v, b rows, decay parameterization, coefficient vector, state, shape counts, eps and head-broadcast mode"
)]
fn delta_rule_scan(
    pool: &pool::SpinPool,
    qf: &[f32], // [rows, nk*kd]
    kf: &[f32], // [rows, nk*kd]
    vf: &[f32], // [rows, nv*vd]
    bf: &[f32], // [rows, nv]
    decay_mode: DecayMode<'_>,
    acoef: &[f32],
    st: &mut [f32], // [nv, kd, vd]
    rr: usize,
    nv: usize,
    nk: usize,
    kd: usize,
    vd: usize,
    eps: f32,
    grouped_heads: bool,
) -> Vec<f32> {
    let qscale = 1.0 / (kd as f32).sqrt();
    let l2 = |slice: &[f32]| -> f32 { (slice.iter().map(|x| x * x).sum::<f32>() + eps).sqrt() };
    let group_size = nv / nk;
    let is_kda = matches!(decay_mode, DecayMode::PerKeyDim { .. });
    // Per-head outputs, [nv, rows, vd]: each head's rows contiguous, so a task owns one run.
    let mut out_h = vec![0f32; nv * rr * vd];
    // One work item per value head: its state slice [kd, vd] and its output run [rows, vd],
    // disjoint from every other head's, so the pool hands each task exactly one.
    let mut work: Vec<(&mut [f32], &mut [f32])> = st[..nv * kd * vd]
        .chunks_mut(kd * vd)
        .zip(out_h.chunks_mut(rr * vd))
        .collect();
    pool.for_chunks_mut(&mut work, 1, 1, &|h, item| {
        let (sh, oh_all) = &mut item[0];
        let kh_idx = if grouped_heads {
            h / group_size
        } else {
            h % nk
        };
        // Sequential scan over the rows, carrying this head's state S across tokens.
        for t in 0..rr {
            let (qb, vb, bb) = (t * nk * kd, t * nv * vd, t * nv);
            let mut qh = qf[qb + kh_idx * kd..qb + kh_idx * kd + kd].to_vec();
            let mut kh = kf[qb + kh_idx * kd..qb + kh_idx * kd + kd].to_vec();
            let vh = &vf[vb + h * vd..vb + h * vd + vd];
            let qn = l2(&qh);
            let kn = l2(&kh);
            for x in qh.iter_mut() {
                *x = if is_kda { *x / qn } else { *x / qn * qscale };
            }
            for x in kh.iter_mut() {
                *x /= kn;
            }
            let beta = math::sigmoid(bf[bb + h]);
            match decay_mode {
                DecayMode::Scalar { af, dtb } => {
                    // softplus(a + dt_bias), then g = a_coef * softplus (<= 0); decay = exp(g).
                    let sp = math::softplus(af[bb + h] + dtb[h]);
                    let decay = math::exp(acoef[h] * sp);
                    for x in sh.iter_mut() {
                        *x *= decay;
                    }
                }
                DecayMode::PerKeyDim {
                    af,
                    dtb,
                    gate_lower_bound,
                } => {
                    let a_row = &af[t * nv * kd + h * kd..t * nv * kd + (h + 1) * kd];
                    let dt_row = &dtb[h * kd..(h + 1) * kd];
                    for kk in 0..kd {
                        let z = a_row[kk] + dt_row[kk];
                        let g = match gate_lower_bound {
                            Some(lb) => lb * math::sigmoid((-acoef[h]) * z),
                            None => acoef[h] * math::softplus(z),
                        };
                        let decay = math::exp(g);
                        let row = &mut sh[kk * vd..kk * vd + vd];
                        for x in row.iter_mut() {
                            *x *= decay;
                        }
                    }
                }
            }
            // kv = kᵀS  [vd]
            let mut kv = vec![0f32; vd];
            for kk in 0..kd {
                let kkv = kh[kk];
                let row = &sh[kk * vd..kk * vd + vd];
                for d in 0..vd {
                    kv[d] += kkv * row[d];
                }
            }
            // delta = (v - kv)*beta ; S += k ⊗ delta
            let delta: Vec<f32> = (0..vd).map(|d| (vh[d] - kv[d]) * beta).collect();
            for kk in 0..kd {
                let kkv = kh[kk];
                let row = &mut sh[kk * vd..kk * vd + vd];
                for d in 0..vd {
                    row[d] += kkv * delta[d];
                }
            }
            // out = qᵀS  [vd]
            let oh = &mut oh_all[t * vd..t * vd + vd];
            for kk in 0..kd {
                let qv = qh[kk];
                let row = &sh[kk * vd..kk * vd + vd];
                for d in 0..vd {
                    oh[d] += qv * row[d];
                }
            }
            if is_kda {
                for v in oh.iter_mut() {
                    *v *= qscale;
                }
            }
        }
    });
    drop(work);
    if rr == 1 {
        // [nv, 1, vd] is already [1, nv*vd].
        return out_h;
    }
    // Scatter each head's rows into the [rows, nv*vd] layout.
    let mut out = vec![0f32; rr * nv * vd];
    for h in 0..nv {
        for t in 0..rr {
            let dst = t * nv * vd + h * vd;
            let src = (h * rr + t) * vd;
            out[dst..dst + vd].copy_from_slice(&out_h[src..src + vd]);
        }
    }
    out
}

/// Parallel Mamba-2 scalar-decay selective state-space scan: ONE pool task per head `h` in
/// `0..nh`. Heads are independent and share read-only inputs (`x`, `b`, `c`, `dt`, `a`, `d`,
/// `dt_bias`), while each head owns its disjoint state slice `st[h*hd*ds..]` and per-head output
/// run. Returns `out` `[rows, nh*hd]`; mutates `st` `[nh, hd, ds]` in place.
#[expect(
    clippy::too_many_arguments,
    reason = "the pool, x/b/c/dt activations, a/d/dt_bias weights, state, and shape counts"
)]
fn mamba2_scan(
    pool: &pool::SpinPool,
    xf: &[f32],
    bf: &[f32],
    cf: &[f32],
    dtf: &[f32],
    af: &[f32],
    df: &[f32],
    dtb: &[f32],
    st: &mut [f32],
    rr: usize,
    nh: usize,
    hd: usize,
    ds: usize,
    ng: usize,
) -> Vec<f32> {
    let group_size = nh / ng;
    let mut out_h = vec![0f32; nh * rr * hd];
    let mut work: Vec<(&mut [f32], &mut [f32])> = st[..nh * hd * ds]
        .chunks_mut(hd * ds)
        .zip(out_h.chunks_mut(rr * hd))
        .collect();
    pool.for_chunks_mut(&mut work, 1, 1, &|h, item| {
        let (sh, oh_all) = &mut item[0];
        let g = h / group_size;
        let a_h = af[h];
        let d_h = df[h];
        let dtb_h = dtb[h];
        for t in 0..rr {
            let dt_sp = math::softplus(dtf[t * nh + h] + dtb_h);
            let da = math::exp(dt_sp * a_h);
            let b_g = &bf[(t * ng + g) * ds..][..ds];
            let c_g = &cf[(t * ng + g) * ds..][..ds];
            let x_h = &xf[t * nh * hd + h * hd..][..hd];
            let y_h = &mut oh_all[t * hd..][..hd];
            for i1 in 0..hd {
                let x_val = x_h[i1];
                let x_dt = x_val * dt_sp;
                let s_row = &mut sh[i1 * ds..][..ds];
                let mut sum = 0.0f32;
                for i0 in 0..ds {
                    let s = s_row[i0] * da + b_g[i0] * x_dt;
                    sum += s * c_g[i0];
                    s_row[i0] = s;
                }
                y_h[i1] = sum + x_val * d_h;
            }
        }
    });
    drop(work);
    if rr == 1 {
        return out_h;
    }
    let mut out = vec![0f32; rr * nh * hd];
    for h in 0..nh {
        for t in 0..rr {
            let dst = t * nh * hd + h * hd;
            let src = (h * rr + t) * hd;
            out[dst..dst + hd].copy_from_slice(&out_h[src..src + hd]);
        }
    }
    out
}

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "matches the unit-test signature across DeltaNet cases"
)]
fn deltanet_scan(
    pool: &pool::SpinPool,
    qf: &[f32],
    kf: &[f32],
    vf: &[f32],
    bf: &[f32],
    af: &[f32],
    acoef: &[f32],
    dtb: &[f32],
    st: &mut [f32],
    rr: usize,
    nv: usize,
    nk: usize,
    kd: usize,
    vd: usize,
    eps: f32,
    grouped_heads: bool,
) -> Vec<f32> {
    delta_rule_scan(
        pool,
        qf,
        kf,
        vf,
        bf,
        DecayMode::Scalar { af, dtb },
        acoef,
        st,
        rr,
        nv,
        nk,
        kd,
        vd,
        eps,
        grouped_heads,
    )
}

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "matches the unit-test signature across KDA cases"
)]
fn kda_scan(
    pool: &pool::SpinPool,
    qf: &[f32],
    kf: &[f32],
    vf: &[f32],
    bf: &[f32],
    af: &[f32],
    acoef: &[f32],
    dtb: &[f32],
    st: &mut [f32],
    rr: usize,
    nv: usize,
    nk: usize,
    kd: usize,
    vd: usize,
    eps: f32,
    gate_lower_bound: Option<f32>,
) -> Vec<f32> {
    delta_rule_scan(
        pool,
        qf,
        kf,
        vf,
        bf,
        DecayMode::PerKeyDim {
            af,
            dtb,
            gate_lower_bound,
        },
        acoef,
        st,
        rr,
        nv,
        nk,
        kd,
        vd,
        eps,
        false,
    )
}

impl CpuBackend {
    pub(super) fn op_conv1d_silu(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::Conv1dSilu {
            x,
            weight: w,
            bias,
            state,
            dst,
            rows,
            channels,
            kernel,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::Conv1dSilu` here")
        };
        let (rr, cc, kk) = (rows as usize, channels as usize, kernel as usize);
        ensure!(kk >= 1, "cpu Op::Conv1dSilu: a kernel of no taps");
        let ws = weight(w)?; // [channels, kernel] row-major (per-channel kernel)
        let bs = bias.map(weight).transpose()?;
        if let Some(bs) = &bs {
            ensure!(
                bs.len() >= cc,
                "cpu Op::Conv1dSilu: bias holds {} elements, short of {cc}",
                bs.len()
            );
        }
        debug_assert_ne!(x, state, "Conv1dSilu reads its own history as input");
        // Taken out for the call so the history can be written while `x` is read.
        let mut st = std::mem::take(&mut vals[state.0 as usize]);
        let mut out = rc.for_overwrite(rr * cc);
        let xs = &vals[x.0 as usize]; // [rows, channels]
        conv1d_silu(
            self.pool(),
            xs,
            &ws,
            bs.as_deref().map(Vec::as_slice),
            &mut st,
            &mut out,
            ConvShape { rr, cc, kk },
        );
        vals[state.0 as usize] = st;
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_short_conv(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::ShortConv {
            bcx,
            weight: w,
            state,
            dst,
            rows,
            channels,
            kernel,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::ShortConv` here")
        };
        let (rr, cc, kk) = (rows as usize, channels as usize, kernel as usize);
        ensure!(kk >= 1, "cpu Op::ShortConv: a kernel of no taps");
        let ws = weight(w)?; // [channels, kernel]
        debug_assert_ne!(bcx, state, "ShortConv reads its own history as input");
        // Taken out for the call so the history can be written while `bcx` is read.
        let mut st = std::mem::take(&mut vals[state.0 as usize]);
        let mut out = rc.for_overwrite(rr * cc);
        short_conv(
            self.pool(),
            &vals[bcx.0 as usize],
            &ws,
            &mut st,
            &mut out,
            ConvShape { rr, cc, kk },
        );
        vals[state.0 as usize] = st;
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_delta_net(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let Op::DeltaNet {
            q,
            k,
            v,
            b,
            a,
            a_coef,
            dt_bias,
            state,
            dst,
            rows,
            n_vhead,
            n_khead,
            head_k,
            head_v,
            eps,
            grouped_heads,
            src_stride,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::DeltaNet` here")
        };
        self.run_delta_rule(
            cx,
            "Op::DeltaNet",
            q,
            k,
            v,
            b,
            a,
            a_coef,
            dt_bias,
            state,
            dst,
            rows,
            n_vhead,
            n_khead,
            head_k,
            head_v,
            eps,
            grouped_heads,
            src_stride,
            false,
            None,
        )
    }

    pub(super) fn op_kda(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let Op::Kda {
            q,
            k,
            v,
            b,
            a,
            a_coef,
            dt_bias,
            state,
            dst,
            rows,
            n_vhead,
            n_khead,
            head_k,
            head_v,
            eps,
            gate_lower_bound,
            src_stride,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::Kda` here")
        };
        self.run_delta_rule(
            cx,
            "Op::Kda",
            q,
            k,
            v,
            b,
            a,
            a_coef,
            dt_bias,
            state,
            dst,
            rows,
            n_vhead,
            n_khead,
            head_k,
            head_v,
            eps,
            false,
            src_stride,
            true,
            gate_lower_bound,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared execution helper for Op::DeltaNet and Op::Kda"
    )]
    fn run_delta_rule(
        &self,
        cx: ExecCtx<'_>,
        op_name: &str,
        q: TensorId,
        k: TensorId,
        v: TensorId,
        b: TensorId,
        a: TensorId,
        a_coef: TensorId,
        dt_bias: TensorId,
        state: TensorId,
        dst: TensorId,
        rows: u32,
        n_vhead: u32,
        n_khead: u32,
        head_k: u32,
        head_v: u32,
        eps: f32,
        grouped_heads: bool,
        src_stride: u32,
        per_key_decay: bool,
        gate_lower_bound: Option<f32>,
    ) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let (rr, nv, nk, kd, vd) = (
            rows as usize,
            n_vhead as usize,
            n_khead as usize,
            head_k as usize,
            head_v as usize,
        );
        ensure!(
            kd > 0 && vd > 0,
            "cpu {op_name}: head_k ({kd}) and head_v ({vd}) must be positive"
        );
        ensure!(
            nk > 0 && nv > 0 && nv.is_multiple_of(nk),
            "cpu {op_name}: n_vhead ({nv}) must be a positive multiple of n_khead ({nk})"
        );
        let qf_raw = vals[q.0 as usize].clone();
        let src_stride = src_stride as usize;
        // For strided DeltaNet / KDA, q/k/v share one buffer; extract packed arrays. Only
        // `qf_raw` is read on that path — defer the k/v clones to the non-strided branch
        // that actually consumes them.
        let (qf, kf, vf) = if src_stride > 0 {
            let need_row = 2 * nk * kd + nv * vd;
            ensure!(
                src_stride >= need_row && qf_raw.len() >= rr * src_stride,
                "cpu {op_name}: strided q/k/v buffer too small (len {}, need {} with stride {src_stride})",
                qf_raw.len(),
                rr * src_stride
            );
            let mut qv = vec![0f32; rr * nk * kd];
            let mut kv = vec![0f32; rr * nk * kd];
            let mut vv = vec![0f32; rr * nv * vd];
            for t in 0..rr {
                let row = t * src_stride;
                qv[t * nk * kd..(t + 1) * nk * kd].copy_from_slice(&qf_raw[row..row + nk * kd]);
                kv[t * nk * kd..(t + 1) * nk * kd]
                    .copy_from_slice(&qf_raw[row + nk * kd..row + 2 * nk * kd]);
                vv[t * nv * vd..(t + 1) * nv * vd]
                    .copy_from_slice(&qf_raw[row + 2 * nk * kd..row + 2 * nk * kd + nv * vd]);
            }
            (qv, kv, vv)
        } else {
            let kf_raw = vals[k.0 as usize].clone();
            let vf_raw = vals[v.0 as usize].clone();
            ensure!(
                qf_raw.len() >= rr * nk * kd && kf_raw.len() >= rr * nk * kd,
                "cpu {op_name}: q/k too small for rows {rr}, n_khead {nk}, head_k {kd}"
            );
            ensure!(
                vf_raw.len() >= rr * nv * vd,
                "cpu {op_name}: v too small for rows {rr}, n_vhead {nv}, head_v {vd}"
            );
            (qf_raw, kf_raw, vf_raw)
        };
        let bf = vals[b.0 as usize].clone(); // [rows, nv]
        let af = vals[a.0 as usize].clone();
        ensure!(
            bf.len() >= rr * nv,
            "cpu {op_name}: beta too small (len {}, need {})",
            bf.len(),
            rr * nv
        );
        let need_a = if per_key_decay { rr * nv * kd } else { rr * nv };
        ensure!(
            af.len() >= need_a,
            "cpu {op_name}: alpha too small (len {}, need {need_a})",
            af.len()
        );
        let acoef = weight(a_coef)?;
        let dtb = weight(dt_bias)?;
        ensure!(
            acoef.len() >= nv,
            "cpu {op_name}: a_coef too small (len {}, need {nv})",
            acoef.len()
        );
        let need_dt = if per_key_decay { nv * kd } else { nv };
        ensure!(
            dtb.len() >= need_dt,
            "cpu {op_name}: dt_bias too small (len {}, need {need_dt})",
            dtb.len()
        );
        let st = &mut vals[state.0 as usize];
        ensure!(
            st.len() >= nv * kd * vd,
            "cpu {op_name}: state too small (len {}, need {})",
            st.len(),
            nv * kd * vd
        );
        let decay_mode = if per_key_decay {
            DecayMode::PerKeyDim {
                af: &af,
                dtb: &dtb,
                gate_lower_bound,
            }
        } else {
            DecayMode::Scalar { af: &af, dtb: &dtb }
        };
        let out = delta_rule_scan(
            self.pool(),
            &qf,
            &kf,
            &vf,
            &bf,
            decay_mode,
            &acoef,
            st,
            rr,
            nv,
            nk,
            kd,
            vd,
            eps,
            grouped_heads,
        );
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_mamba2(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::Mamba2 {
            x,
            b,
            c,
            dt,
            a,
            d,
            dt_bias,
            state,
            dst,
            rows,
            n_head,
            head_dim,
            d_state,
            n_group,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::Mamba2` here")
        };
        let (rr, nh, hd, ds, ng) = (
            rows as usize,
            n_head as usize,
            head_dim as usize,
            d_state as usize,
            n_group as usize,
        );
        ensure!(
            ng > 0 && nh > 0 && hd > 0 && ds > 0 && nh.is_multiple_of(ng),
            "cpu Op::Mamba2: invalid shape (n_head={nh}, head_dim={hd}, d_state={ds}, n_group={ng})"
        );
        let af = weight(a)?;
        let df = weight(d)?;
        let dtb = weight(dt_bias)?;
        ensure!(
            af.len() >= nh && df.len() >= nh && dtb.len() >= nh,
            "cpu Op::Mamba2: weight lengths ({}, {}, {}) short of n_head={nh}",
            af.len(),
            df.len(),
            dtb.len()
        );
        debug_assert!(
            state != x && state != b && state != c && state != dt,
            "Mamba2 state must not alias an input"
        );
        let mut st = std::mem::take(&mut vals[state.0 as usize]);
        let res = (|| -> Result<Vec<f32>> {
            let xf = &vals[x.0 as usize];
            let bf = &vals[b.0 as usize];
            let cf = &vals[c.0 as usize];
            let dtf = &vals[dt.0 as usize];
            ensure!(
                xf.len() >= rr * nh * hd
                    && bf.len() >= rr * ng * ds
                    && cf.len() >= rr * ng * ds
                    && dtf.len() >= rr * nh
                    && st.len() >= nh * hd * ds,
                "cpu Op::Mamba2: operand too short for rows={rr} n_head={nh} head_dim={hd} d_state={ds} n_group={ng}"
            );
            Ok(mamba2_scan(
                self.pool(),
                xf,
                bf,
                cf,
                dtf,
                &af,
                &df,
                &dtb,
                &mut st,
                rr,
                nh,
                hd,
                ds,
                ng,
            ))
        })();
        vals[state.0 as usize] = st;
        let out = res?;
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }
}

#[cfg(test)]
#[path = "recurrent_tests.rs"]
mod tests;
