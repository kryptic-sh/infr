//! `run_op`'s arms for DeltaNet and the short convolutions.

use super::*;

pub(super) fn prefer_deltanet_gate_prep(rows: usize) -> bool {
    rows >= 8
}

pub(super) fn prefer_deltanet_norm_prep(rows: usize) -> bool {
    rows >= 8
}

pub(super) fn prefer_conv1d_parallel(rows: usize, kernel: usize) -> bool {
    rows >= kernel.saturating_sub(1).max(2)
}

/// The host fallback of the causal depthwise convs (`Op::Conv1dSilu` with `silu`, `Op::ShortConv`
/// without): `rr` tokens in order over the `[(kk-1), cc]` history `st`, oldest row first, which it
/// leaves holding the trailing inputs. Mirrors the CPU reference's serial loop.
#[expect(
    clippy::too_many_arguments,
    reason = "input, weight, optional bias, state, shape counts, and activation switch"
)]
fn host_causal_conv(
    xs: &[f32],
    ws: &[f32],
    bias: Option<&[f32]>,
    st: &mut [f32],
    rr: usize,
    cc: usize,
    kk: usize,
    silu: bool,
) -> Vec<f32> {
    let mut out = vec![0f32; rr * cc];
    for t in 0..rr {
        let xt = &xs[t * cc..t * cc + cc];
        for ch in 0..cc {
            let mut acc = 0f32;
            for j in 0..kk - 1 {
                acc += st[j * cc + ch] * ws[ch * kk + j];
            }
            acc += xt[ch] * ws[ch * kk + (kk - 1)];
            if let Some(bs) = bias {
                acc += bs[ch];
            }
            out[t * cc + ch] = if silu { math::silu(acc) } else { acc };
        }
        for j in 0..kk.saturating_sub(2) {
            for ch in 0..cc {
                st[j * cc + ch] = st[(j + 1) * cc + ch];
            }
        }
        if kk >= 2 {
            st[(kk - 2) * cc..(kk - 1) * cc].copy_from_slice(xt);
        }
    }
    out
}

/// Packed parameters for `conv1d_silu_f32` / `conv1d_silu_par_f32` / `conv1d_shift_f32`,
/// matching `Conv1dSiluParams` in `shaders/deltanet.metal` 1:1.
#[repr(C)]
#[derive(Clone, Copy)]
struct Conv1dSiluParams {
    rows: u32,
    channels: u32,
    kwidth: u32,
    has_bias: u32,
}

impl Conv1dSiluParams {
    fn words(self) -> [u32; 4] {
        [self.rows, self.channels, self.kwidth, self.has_bias]
    }
}

/// Packed parameters for `mamba2_f32`, matching `Mamba2Params` in `shaders/deltanet.metal` 1:1.
#[repr(C)]
#[derive(Clone, Copy)]
struct Mamba2Params {
    rows: u32,
    nh: u32,
    hd: u32,
    ds: u32,
    ng: u32,
}

impl Mamba2Params {
    fn words(self) -> [u32; 5] {
        [self.rows, self.nh, self.hd, self.ds, self.ng]
    }
}

/// Packed parameters for `kda_f32`, matching `KdaParams` in `shaders/deltanet.metal` 1:1.
#[repr(C)]
#[derive(Clone, Copy)]
struct KdaParams {
    rows: u32,
    nv: u32,
    nk: u32,
    kd: u32,
    vd: u32,
    eps: f32,
    has_lb: u32,
    lb: f32,
    src_stride: u32,
}

impl KdaParams {
    fn words(self) -> [u32; 9] {
        [
            self.rows,
            self.nv,
            self.nk,
            self.kd,
            self.vd,
            self.eps.to_bits(),
            self.has_lb,
            self.lb.to_bits(),
            self.src_stride,
        ]
    }
}

impl MetalBackend {
    // Sequential per-token recurrences (control-flow heavy, tiny) — host-side, exactly
    // mirroring the CPU reference. The recurrent `state` is a bound f32 Input read/written
    // through `vals` (loaded in the preamble, written back after the op loop).
    pub(super) fn conv1d_silu(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::Conv1dSilu {
            x,
            weight,
            bias,
            state,
            dst,
            rows,
            channels,
            kernel,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::Conv1dSilu` here");
        };
        let (rr, cc, kk) = (rows as usize, channels as usize, kernel as usize);
        // Device path: each thread owns one channel and its state column — no cross-
        // thread deps, rows loop in-kernel, state updated in the BOUND buffer (the
        // write-back self-copy guard keeps it authoritative). kk > 8 exceeds the
        // kernel's register window; no real conv ships that (qwen3-next uses 4).
        if kk <= 8
            && self.metal().deltanet
            && let Some(sb) = bindings.get(state)
        {
            let bx = self.ensure_device(r, x)?;
            let bw = self.weight_buf(weight, CacheUse::NonLinear, g, bindings)?;
            let bb = match bias {
                Some(b_id) => self.weight_buf(b_id, CacheUse::NonLinear, g, bindings)?,
                None => bw.clone(),
            };
            let bd = self.dev_dst(r, dst, rr * cc)?;
            let sbuf = metal_buf(sb);
            let i = state.0 as usize;
            r.dev[i] = Some(Arc::new(sbuf.raw.clone()));
            r.loc[i] = Loc::Device;
            let params = Conv1dSiluParams {
                rows,
                channels,
                kwidth: kernel,
                has_bias: u32::from(bias.is_some()),
            }
            .words();
            let p = bytemuck::cast_slice(&params);
            let parallel = prefer_conv1d_parallel(rr, kk) && self.metal().conv1d_par;
            if parallel {
                let pso = self.pipelines.get("conv1d_silu_par_f32")?;
                self.encode_w(
                    r,
                    &pso,
                    &[
                        bx.as_ref(),
                        bw.as_ref(),
                        bb.as_ref(),
                        &sbuf.raw,
                        bd.as_ref(),
                    ],
                    1 << 4,
                    p,
                    rr * cc,
                );
                if kk > 1 {
                    let shift = self.pipelines.get("conv1d_shift_f32")?;
                    self.encode_w(
                        r,
                        &shift,
                        &[bx.as_ref(), &sbuf.raw],
                        1 << 1,
                        p,
                        (kk - 1) * cc,
                    );
                }
            } else {
                let pso = self.pipelines.get("conv1d_silu_f32")?;
                self.encode_w(
                    r,
                    &pso,
                    &[
                        bx.as_ref(),
                        bw.as_ref(),
                        bb.as_ref(),
                        &sbuf.raw,
                        bd.as_ref(),
                    ],
                    (1 << 3) | (1 << 4),
                    p,
                    cc,
                );
            }
            r.loc[dst.0 as usize] = Loc::Device;
            return Ok(());
        }
        self.ensure_host(r, g, x)?;
        self.ensure_host(r, g, state)?;
        let xs = r.vals[x.0 as usize].clone(); // [rows, channels]
        let ws = self.weight_host(weight, g, bindings)?; // [channels, kernel]
        let bs = bias
            .map(|b_id| self.weight_host(b_id, g, bindings))
            .transpose()?;
        let st = &mut r.vals[state.0 as usize]; // [(kernel-1), channels], oldest first
        let out = host_causal_conv(&xs, &ws, bs.as_deref(), st, rr, cc, kk, true);
        r.vals[dst.0 as usize] = out;
        r.loc[dst.0 as usize] = Loc::Host;
        Ok(())
    }

    // LFM gated short convolution: Conv1dSilu's kernels and gates, on the B ⊙ X input
    // with a C ⊙ output and no SiLU (see `Op::ShortConv`).
    pub(super) fn short_conv(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::ShortConv {
            bcx,
            weight,
            state,
            dst,
            rows,
            channels,
            kernel,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::ShortConv` here");
        };
        let (rr, cc, kk) = (rows as usize, channels as usize, kernel as usize);
        if kk <= 8
            && self.metal().deltanet
            && let Some(sb) = bindings.get(state)
        {
            let bx = self.ensure_device(r, bcx)?;
            let bw = self.weight_buf(weight, CacheUse::NonLinear, g, bindings)?;
            let bd = self.dev_dst(r, dst, rr * cc)?;
            let sbuf = metal_buf(sb);
            let i = state.0 as usize;
            r.dev[i] = Some(Arc::new(sbuf.raw.clone()));
            r.loc[i] = Loc::Device;
            let mut p = (rr as u32).to_ne_bytes().to_vec();
            p.extend_from_slice(&(cc as u32).to_ne_bytes());
            p.extend_from_slice(&(kk as u32).to_ne_bytes());
            if prefer_conv1d_parallel(rr, kk) && self.metal().conv1d_par {
                let pso = self.pipelines.get("shortconv_par_f32")?;
                self.encode_w(
                    r,
                    &pso,
                    &[bx.as_ref(), bw.as_ref(), &sbuf.raw, bd.as_ref()],
                    1 << 3,
                    &p,
                    rr * cc,
                );
                let shift = self.pipelines.get("shortconv_shift_f32")?;
                self.encode_w(
                    r,
                    &shift,
                    &[bx.as_ref(), &sbuf.raw],
                    1 << 1,
                    &p,
                    (kk - 1) * cc,
                );
            } else {
                let pso = self.pipelines.get("shortconv_f32")?;
                self.encode_w(
                    r,
                    &pso,
                    &[bx.as_ref(), bw.as_ref(), &sbuf.raw, bd.as_ref()],
                    (1 << 2) | (1 << 3),
                    &p,
                    cc,
                );
            }
            r.loc[dst.0 as usize] = Loc::Device;
            return Ok(());
        }
        self.ensure_host(r, g, bcx)?;
        self.ensure_host(r, g, state)?;
        let bv = r.vals[bcx.0 as usize].clone(); // [rows, 3*channels]: B | C | X
        let bxs: Vec<f32> = (0..rr * cc)
            .map(|i| {
                let row = &bv[(i / cc) * 3 * cc..];
                row[i % cc] * row[2 * cc + i % cc]
            })
            .collect();
        let ws = self.weight_host(weight, g, bindings)?;
        let st = &mut r.vals[state.0 as usize];
        let mut out = host_causal_conv(&bxs, &ws, None, st, rr, cc, kk, false);
        for (i, o) in out.iter_mut().enumerate() {
            *o *= bv[(i / cc) * 3 * cc + cc + i % cc];
        }
        r.vals[dst.0 as usize] = out;
        r.loc[dst.0 as usize] = Loc::Host;
        Ok(())
    }

    /// `Op::DeltaNet` on the device where a kernel instantiation fits, else the host scan. Kept
    /// whole: the two share every operand, so neither half has few inputs.
    pub(super) fn deltanet(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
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
            unreachable!("`run_op` sends only `Op::DeltaNet` here");
        };
        policy::check_implemented_fields(op).map_err(Error::Unsupported)?;
        let (rr, nv, nk, kd, vd) = (
            rows as usize,
            n_vhead as usize,
            n_khead as usize,
            head_k as usize,
            head_v as usize,
        );
        if src_stride > 0 {
            let need_row = n_khead
                .checked_mul(head_k)
                .and_then(|v| v.checked_mul(2))
                .and_then(|v| n_vhead.checked_mul(head_v).and_then(|vv| v.checked_add(vv)))
                .ok_or_else(|| {
                    Error::Backend(format!(
                        "metal Op::DeltaNet: strided row size overflow (n_khead={nk}, head_k={kd}, n_vhead={nv}, head_v={vd})"
                    ))
                })?;
            let need_total = rows.checked_mul(src_stride).ok_or_else(|| {
                Error::Backend(format!(
                    "metal Op::DeltaNet: strided q/k/v buffer overflow ({rr} x {src_stride})"
                ))
            })?;
            if src_stride < need_row || g.desc(q).numel() < need_total as usize {
                return Err(Error::Backend(format!(
                    "metal Op::DeltaNet: strided q/k/v buffer too small (len {}, need {need_total} with stride {src_stride} >= {need_row})",
                    g.desc(q).numel()
                )));
            }
        }
        // Device path: one SIMDGROUP owns 4 adjacent value dims (float4) across all `kd` keys
        // (KPL = kd/32 entries per lane, indexed j*32 + lane, register-resident for the whole
        // chunk), sharing q/k loads across the 4 columns; 4 simdgroups (16 value dims) share a
        // threadgroup (`grid = nv * vd.div_ceil(16)` threadgroups, with `if (d >= p.vd) return;`
        // for tails). State updates the BOUND buffer in place. Gates match the kernel's
        // register/split budgets (compiled lane width kd/32, see `policy::deltanet_kpl_index`;
        // vd % 4 == 0 for the float4 column tile).
        let kpl = policy::deltanet_kpl_index(kd)
            .filter(|_| vd.is_multiple_of(4) && vd <= 1024 && self.metal().deltanet);
        if let Some(kpl) = kpl
            && let Some(sb) = bindings.get(state)
        {
            // KPL = kd/32 is a compile-time template parameter (register
            // promotion needs the fixed bound) — pick the instantiation. Each list is
            // in `policy::DELTANET_KPL` order.
            let gate_prep = prefer_deltanet_gate_prep(rr) && self.metal().dn_gate_prep;
            let norm_prep = gate_prep && prefer_deltanet_norm_prep(rr) && self.metal().dn_norm_prep;
            let dn_kern: &'static str = match (gate_prep, norm_prep) {
                (false, _) => [
                    "deltanet_f32_k1",
                    "deltanet_f32_k2",
                    "deltanet_f32_k4",
                    "deltanet_f32_k8",
                ][kpl],
                (true, false) => [
                    "deltanet_gates_k1",
                    "deltanet_gates_k2",
                    "deltanet_gates_k4",
                    "deltanet_gates_k8",
                ][kpl],
                (true, true) => [
                    "deltanet_prepared_k1",
                    "deltanet_prepared_k2",
                    "deltanet_prepared_k4",
                    "deltanet_prepared_k8",
                ][kpl],
            };
            // The norm-prep kernel launches the same 128-wide threadgroup as the
            // scan; a pipeline capped lower would skip elements, so it must fit too.
            let norm_kern = norm_prep.then(|| {
                [
                    "deltanet_norm_k1",
                    "deltanet_norm_k2",
                    "deltanet_norm_k4",
                    "deltanet_norm_k8",
                ][kpl]
            });
            let fits = std::iter::once(dn_kern).chain(norm_kern).all(|name| {
                self.pipelines
                    .get(name)
                    .is_ok_and(|pl| pl.max_total_threads_per_threadgroup() >= 128)
            });
            if fits {
                let bq = self.ensure_device(r, q)?;
                let bk = if src_stride > 0 {
                    bq.clone()
                } else {
                    self.ensure_device(r, k)?
                };
                let bv = if src_stride > 0 {
                    bq.clone()
                } else {
                    self.ensure_device(r, v)?
                };
                let bb = self.ensure_device(r, b)?;
                let ba = self.ensure_device(r, a)?;
                let bac = self.weight_buf(a_coef, CacheUse::NonLinear, g, bindings)?;
                let bdt = self.weight_buf(dt_bias, CacheUse::NonLinear, g, bindings)?;
                let gates = if gate_prep {
                    self.scratch_buf(rr * nv * 2, 15)?
                } else {
                    bb.clone()
                };
                let (scan_q, scan_k) = if norm_prep {
                    (
                        self.scratch_buf(rr * nk * kd, 16)?,
                        self.scratch_buf(rr * nk * kd, 17)?,
                    )
                } else {
                    (bq.clone(), bk.clone())
                };
                let bd = self.dev_dst(r, dst, rr * nv * vd)?;
                let sbuf = metal_buf(sb);
                let i = state.0 as usize;
                r.dev[i] = Some(Arc::new(sbuf.raw.clone()));
                r.loc[i] = Loc::Device;
                let pso = self.pipelines.get(dn_kern)?;
                let mut p = (rr as u32).to_ne_bytes().to_vec();
                p.extend_from_slice(&(nv as u32).to_ne_bytes());
                p.extend_from_slice(&(nk as u32).to_ne_bytes());
                p.extend_from_slice(&(kd as u32).to_ne_bytes());
                p.extend_from_slice(&(vd as u32).to_ne_bytes());
                p.extend_from_slice(&eps.to_ne_bytes());
                p.extend_from_slice(&u32::from(grouped_heads).to_ne_bytes());
                p.extend_from_slice(&src_stride.to_ne_bytes());
                if gate_prep {
                    let gpso = self.pipelines.get("deltanet_gates_f32")?;
                    let mut gp = (rr as u32).to_ne_bytes().to_vec();
                    gp.extend_from_slice(&(nv as u32).to_ne_bytes());
                    self.encode_w(
                        r,
                        &gpso,
                        &[
                            bb.as_ref(),
                            ba.as_ref(),
                            bac.as_ref(),
                            bdt.as_ref(),
                            gates.as_ref(),
                        ],
                        1 << 4,
                        &gp,
                        rr * nv,
                    );
                }
                if let Some(norm_kern) = norm_kern {
                    let npso = self.pipelines.get(norm_kern)?;
                    let mut np = (rr as u32).to_ne_bytes().to_vec();
                    np.extend_from_slice(&(nk as u32).to_ne_bytes());
                    np.extend_from_slice(&(kd as u32).to_ne_bytes());
                    np.extend_from_slice(&eps.to_ne_bytes());
                    np.extend_from_slice(&src_stride.to_ne_bytes());
                    self.encode_tg_w(
                        r,
                        &npso,
                        &[bq.as_ref(), bk.as_ref(), scan_q.as_ref(), scan_k.as_ref()],
                        (1 << 2) | (1 << 3),
                        &np,
                        (rr * nk).div_ceil(4) * 128,
                        128,
                    );
                }
                self.encode_tg_w(
                    r,
                    &pso,
                    &[
                        scan_q.as_ref(),
                        scan_k.as_ref(),
                        bv.as_ref(),
                        bb.as_ref(),
                        ba.as_ref(),
                        bac.as_ref(),
                        bdt.as_ref(),
                        gates.as_ref(),
                        &sbuf.raw,
                        bd.as_ref(),
                    ],
                    (1 << 8) | (1 << 9),
                    &p,
                    nv * vd.div_ceil(16) * 128,
                    128,
                );
                r.loc[dst.0 as usize] = Loc::Device;
                return Ok(());
            }
        }
        for id in [q, b, a, state] {
            self.ensure_host(r, g, id)?;
        }
        let (qf, kf, vf) = if src_stride > 0 {
            let stride = src_stride as usize;
            let raw = &r.vals[q.0 as usize];
            let mut qv = vec![0f32; rr * nk * kd];
            let mut kv = vec![0f32; rr * nk * kd];
            let mut vv = vec![0f32; rr * nv * vd];
            for t in 0..rr {
                let row = t * stride;
                qv[t * nk * kd..(t + 1) * nk * kd].copy_from_slice(&raw[row..row + nk * kd]);
                kv[t * nk * kd..(t + 1) * nk * kd]
                    .copy_from_slice(&raw[row + nk * kd..row + 2 * nk * kd]);
                vv[t * nv * vd..(t + 1) * nv * vd]
                    .copy_from_slice(&raw[row + 2 * nk * kd..row + 2 * nk * kd + nv * vd]);
            }
            (qv, kv, vv)
        } else {
            self.ensure_host(r, g, k)?;
            self.ensure_host(r, g, v)?;
            (
                r.vals[q.0 as usize].clone(),
                r.vals[k.0 as usize].clone(),
                r.vals[v.0 as usize].clone(),
            )
        };
        let bf = r.vals[b.0 as usize].clone(); // [rows, nv]
        let af = r.vals[a.0 as usize].clone();
        let acoef = self.weight_host(a_coef, g, bindings)?;
        let dtb = self.weight_host(dt_bias, g, bindings)?;
        let st = &mut r.vals[state.0 as usize]; // [nv, kd, vd]
        let mut out = vec![0f32; rr * nv * vd];
        let qscale = 1.0 / (kd as f32).sqrt();
        let l2 = |slice: &[f32]| -> f32 { (slice.iter().map(|x| x * x).sum::<f32>() + eps).sqrt() };
        // Sequential scan over rows, carrying the per-head state S across tokens.
        for t in 0..rr {
            let (qb, vb, bb) = (t * nk * kd, t * nv * vd, t * nv);
            for h in 0..nv {
                let kh_idx = if grouped_heads { h / (nv / nk) } else { h % nk }; // GQA: grouped (qwen3next) or tiled (qwen35) q/k heads to nv value heads
                let mut qh = qf[qb + kh_idx * kd..qb + kh_idx * kd + kd].to_vec();
                let mut kh = kf[qb + kh_idx * kd..qb + kh_idx * kd + kd].to_vec();
                let vh = &vf[vb + h * vd..vb + h * vd + vd];
                let qn = l2(&qh);
                let kn = l2(&kh);
                for x in qh.iter_mut() {
                    *x = *x / qn * qscale;
                }
                for x in kh.iter_mut() {
                    *x /= kn;
                }
                let beta = math::sigmoid(bf[bb + h]);
                let sp = math::softplus(af[bb + h] + dtb[h]);
                let decay = math::exp(acoef[h] * sp);
                let sh = &mut st[h * kd * vd..(h + 1) * kd * vd]; // [kd, vd]
                for x in sh.iter_mut() {
                    *x *= decay;
                }
                let mut kv = vec![0f32; vd];
                for kk in 0..kd {
                    let kkv = kh[kk];
                    let row = &sh[kk * vd..kk * vd + vd];
                    for d in 0..vd {
                        kv[d] += kkv * row[d];
                    }
                }
                let delta: Vec<f32> = (0..vd).map(|d| (vh[d] - kv[d]) * beta).collect();
                for kk in 0..kd {
                    let kkv = kh[kk];
                    let row = &mut sh[kk * vd..kk * vd + vd];
                    for d in 0..vd {
                        row[d] += kkv * delta[d];
                    }
                }
                let oh = &mut out[vb + h * vd..vb + h * vd + vd];
                for kk in 0..kd {
                    let qv = qh[kk];
                    let row = &sh[kk * vd..kk * vd + vd];
                    for d in 0..vd {
                        oh[d] += qv * row[d];
                    }
                }
            }
        }
        r.vals[dst.0 as usize] = out;
        r.loc[dst.0 as usize] = Loc::Host;
        Ok(())
    }

    /// `Op::Mamba2` scalar-decay selective state-space scan on device (`mamba2_f32`, one
    /// simdgroup per `(head, head_dim)`), with a host fallback mirroring the CPU scan.
    pub(super) fn mamba2(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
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
            unreachable!("`run_op` sends only `Op::Mamba2` here");
        };
        let (rr, nh, hd, ds, ng) = (
            rows as usize,
            n_head as usize,
            head_dim as usize,
            d_state as usize,
            n_group as usize,
        );
        if ng == 0 || nh == 0 || hd == 0 || ds == 0 || !nh.is_multiple_of(ng) {
            return Err(Error::Backend(format!(
                "metal Op::Mamba2: invalid shape (n_head={nh}, head_dim={hd}, d_state={ds}, n_group={ng})"
            )));
        }
        if self.metal().deltanet
            && let Some(sb) = bindings.get(state)
            && let Ok(pso) = self.pipelines.get("mamba2_f32")
            && pso.max_total_threads_per_threadgroup() >= 32
        {
            let bx = self.ensure_device(r, x)?;
            let bb = self.ensure_device(r, b)?;
            let bc = self.ensure_device(r, c)?;
            let bdt = self.ensure_device(r, dt)?;
            let ba = self.weight_buf(a, CacheUse::NonLinear, g, bindings)?;
            let bd_w = self.weight_buf(d, CacheUse::NonLinear, g, bindings)?;
            let bdtb = self.weight_buf(dt_bias, CacheUse::NonLinear, g, bindings)?;
            let bd = self.dev_dst(r, dst, rr * nh * hd)?;
            let sbuf = metal_buf(sb);
            let i = state.0 as usize;
            r.dev[i] = Some(Arc::new(sbuf.raw.clone()));
            r.loc[i] = Loc::Device;
            let params = Mamba2Params {
                rows,
                nh: n_head,
                hd: head_dim,
                ds: d_state,
                ng: n_group,
            }
            .words();
            self.encode_tg_w(
                r,
                &pso,
                &[
                    bx.as_ref(),
                    bb.as_ref(),
                    bc.as_ref(),
                    bdt.as_ref(),
                    ba.as_ref(),
                    bd_w.as_ref(),
                    bdtb.as_ref(),
                    &sbuf.raw,
                    bd.as_ref(),
                ],
                (1 << 7) | (1 << 8),
                bytemuck::cast_slice(&params),
                nh * hd * 32,
                32,
            );
            r.loc[dst.0 as usize] = Loc::Device;
            return Ok(());
        }
        for id in [x, b, c, dt, state] {
            self.ensure_host(r, g, id)?;
        }
        let xf = r.vals[x.0 as usize].clone();
        let bf = r.vals[b.0 as usize].clone();
        let cf = r.vals[c.0 as usize].clone();
        let dtf = r.vals[dt.0 as usize].clone();
        let af = self.weight_host(a, g, bindings)?;
        let df = self.weight_host(d, g, bindings)?;
        let dtb = self.weight_host(dt_bias, g, bindings)?;
        let st = &mut r.vals[state.0 as usize];
        let mut out = vec![0f32; rr * nh * hd];
        let group_size = nh / ng;
        for h in 0..nh {
            let g_idx = h / group_size;
            let a_h = af[h];
            let d_h = df[h];
            let dtb_h = dtb[h];
            let sh = &mut st[h * hd * ds..(h + 1) * hd * ds];
            for t in 0..rr {
                let dt_sp = math::softplus(dtf[t * nh + h] + dtb_h);
                let da = math::exp(dt_sp * a_h);
                let b_g = &bf[(t * ng + g_idx) * ds..][..ds];
                let c_g = &cf[(t * ng + g_idx) * ds..][..ds];
                let x_h = &xf[t * nh * hd + h * hd..][..hd];
                let y_h = &mut out[t * nh * hd + h * hd..][..hd];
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
        }
        r.vals[dst.0 as usize] = out;
        r.loc[dst.0 as usize] = Loc::Host;
        Ok(())
    }

    /// `Op::Kda` (Kimi Delta Attention) per-key-dim decay recurrence on device (`kda_f32`, one
    /// simdgroup per `(value-head, value-dim)`), with a host fallback mirroring the CPU scan.
    pub(super) fn kda(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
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
            unreachable!("`run_op` sends only `Op::Kda` here");
        };
        if head_k == 0
            || head_v == 0
            || n_khead == 0
            || n_vhead == 0
            || !n_vhead.is_multiple_of(n_khead)
        {
            return Err(Error::Backend(format!(
                "metal Op::Kda: invalid shape (n_vhead={n_vhead}, n_khead={n_khead}, head_k={head_k}, head_v={head_v})"
            )));
        }
        let grid_groups = n_vhead.checked_mul(head_v).ok_or_else(|| {
            Error::Backend(format!(
                "metal Op::Kda: grid overflow ({n_vhead} x {head_v})"
            ))
        })? as usize;
        let out_elems = rows
            .checked_mul(n_vhead)
            .and_then(|v| v.checked_mul(head_v))
            .ok_or_else(|| {
                Error::Backend(format!(
                    "metal Op::Kda: output overflow ({rows} x {n_vhead} x {head_v})"
                ))
            })? as usize;
        n_vhead
            .checked_mul(head_k)
            .and_then(|v| v.checked_mul(head_v))
            .ok_or_else(|| {
                Error::Backend(format!(
                    "metal Op::Kda: state overflow ({n_vhead} x {head_k} x {head_v})"
                ))
            })?;
        rows.checked_mul(n_vhead)
            .and_then(|v| v.checked_mul(head_k))
            .ok_or_else(|| {
                Error::Backend(format!(
                    "metal Op::Kda: alpha overflow ({rows} x {n_vhead} x {head_k})"
                ))
            })?;
        if src_stride > 0 {
            let need_row = n_khead
                .checked_mul(head_k)
                .and_then(|v| v.checked_mul(2))
                .and_then(|v| n_vhead.checked_mul(head_v).and_then(|vv| v.checked_add(vv)))
                .ok_or_else(|| {
                    Error::Backend(format!(
                        "metal Op::Kda: strided row size overflow (n_khead={n_khead}, head_k={head_k}, n_vhead={n_vhead}, head_v={head_v})"
                    ))
                })?;
            let need_total = rows.checked_mul(src_stride).ok_or_else(|| {
                Error::Backend(format!(
                    "metal Op::Kda: strided q/k/v buffer overflow ({rows} x {src_stride})"
                ))
            })?;
            if src_stride < need_row || g.desc(q).numel() < need_total as usize {
                return Err(Error::Backend(format!(
                    "metal Op::Kda: strided q/k/v buffer too small (len {}, need {need_total} with stride {src_stride} >= {need_row})",
                    g.desc(q).numel()
                )));
            }
        }
        if self.metal().deltanet
            && let Some(sb) = bindings.get(state)
            && let Ok(pso) = self.pipelines.get("kda_f32")
            && pso.max_total_threads_per_threadgroup() >= 32
        {
            let bq = self.ensure_device(r, q)?;
            let bk = if src_stride > 0 {
                bq.clone()
            } else {
                self.ensure_device(r, k)?
            };
            let bv = if src_stride > 0 {
                bq.clone()
            } else {
                self.ensure_device(r, v)?
            };
            let bb = self.ensure_device(r, b)?;
            let ba = self.ensure_device(r, a)?;
            let bac = self.weight_buf(a_coef, CacheUse::NonLinear, g, bindings)?;
            let bdt = self.weight_buf(dt_bias, CacheUse::NonLinear, g, bindings)?;
            let bd = self.dev_dst(r, dst, out_elems)?;
            let sbuf = metal_buf(sb);
            let i = state.0 as usize;
            r.dev[i] = Some(Arc::new(sbuf.raw.clone()));
            r.loc[i] = Loc::Device;
            let params = KdaParams {
                rows,
                nv: n_vhead,
                nk: n_khead,
                kd: head_k,
                vd: head_v,
                eps,
                has_lb: u32::from(gate_lower_bound.is_some()),
                lb: gate_lower_bound.unwrap_or(0.0),
                src_stride,
            }
            .words();
            self.encode_tg_w(
                r,
                &pso,
                &[
                    bq.as_ref(),
                    bk.as_ref(),
                    bv.as_ref(),
                    bb.as_ref(),
                    ba.as_ref(),
                    bac.as_ref(),
                    bdt.as_ref(),
                    &sbuf.raw,
                    bd.as_ref(),
                ],
                (1 << 7) | (1 << 8),
                bytemuck::cast_slice(&params),
                grid_groups * 32,
                32,
            );
            r.loc[dst.0 as usize] = Loc::Device;
            return Ok(());
        }
        let (rr, nv, nk, kd, vd) = (
            rows as usize,
            n_vhead as usize,
            n_khead as usize,
            head_k as usize,
            head_v as usize,
        );
        self.ensure_host(r, g, q)?;
        if src_stride == 0 {
            self.ensure_host(r, g, k)?;
            self.ensure_host(r, g, v)?;
        }
        for id in [b, a, state] {
            self.ensure_host(r, g, id)?;
        }
        let qf_raw = r.vals[q.0 as usize].clone();
        let (qf, kf, vf) = if src_stride > 0 {
            let ss = src_stride as usize;
            let mut qv = vec![0f32; rr * nk * kd];
            let mut kv = vec![0f32; rr * nk * kd];
            let mut vv = vec![0f32; rr * nv * vd];
            for t in 0..rr {
                let row = t * ss;
                qv[t * nk * kd..(t + 1) * nk * kd].copy_from_slice(&qf_raw[row..row + nk * kd]);
                kv[t * nk * kd..(t + 1) * nk * kd]
                    .copy_from_slice(&qf_raw[row + nk * kd..row + 2 * nk * kd]);
                vv[t * nv * vd..(t + 1) * nv * vd]
                    .copy_from_slice(&qf_raw[row + 2 * nk * kd..row + 2 * nk * kd + nv * vd]);
            }
            (qv, kv, vv)
        } else {
            (
                qf_raw,
                r.vals[k.0 as usize].clone(),
                r.vals[v.0 as usize].clone(),
            )
        };
        let bf = r.vals[b.0 as usize].clone();
        let af = r.vals[a.0 as usize].clone();
        let acoef = self.weight_host(a_coef, g, bindings)?;
        let dtb = self.weight_host(dt_bias, g, bindings)?;
        let st = &mut r.vals[state.0 as usize];
        let mut out = vec![0f32; out_elems];
        let qscale = 1.0 / (kd as f32).sqrt();
        let l2 = |slice: &[f32]| -> f32 { (slice.iter().map(|x| x * x).sum::<f32>() + eps).sqrt() };
        for t in 0..rr {
            let (qb, vb, bb) = (t * nk * kd, t * nv * vd, t * nv);
            for h in 0..nv {
                let kh_idx = h % nk;
                let mut qh = qf[qb + kh_idx * kd..qb + kh_idx * kd + kd].to_vec();
                let mut kh = kf[qb + kh_idx * kd..qb + kh_idx * kd + kd].to_vec();
                let vh = &vf[vb + h * vd..vb + h * vd + vd];
                let qn = l2(&qh);
                let kn = l2(&kh);
                for x in qh.iter_mut() {
                    *x /= qn;
                }
                for x in kh.iter_mut() {
                    *x /= kn;
                }
                let beta = math::sigmoid(bf[bb + h]);
                let a_row = &af[t * nv * kd + h * kd..t * nv * kd + (h + 1) * kd];
                let dt_row = &dtb[h * kd..(h + 1) * kd];
                let sh = &mut st[h * kd * vd..(h + 1) * kd * vd];
                for kk in 0..kd {
                    let z = a_row[kk] + dt_row[kk];
                    let gv = match gate_lower_bound {
                        Some(lb) => lb * math::sigmoid((-acoef[h]) * z),
                        None => acoef[h] * math::softplus(z),
                    };
                    let decay = math::exp(gv);
                    let row = &mut sh[kk * vd..kk * vd + vd];
                    for x in row.iter_mut() {
                        *x *= decay;
                    }
                }
                let mut kv = vec![0f32; vd];
                for kk in 0..kd {
                    let kkv = kh[kk];
                    let row = &sh[kk * vd..kk * vd + vd];
                    for d in 0..vd {
                        kv[d] += kkv * row[d];
                    }
                }
                let delta: Vec<f32> = (0..vd).map(|d| (vh[d] - kv[d]) * beta).collect();
                for kk in 0..kd {
                    let kkv = kh[kk];
                    let row = &mut sh[kk * vd..kk * vd + vd];
                    for d in 0..vd {
                        row[d] += kkv * delta[d];
                    }
                }
                let oh = &mut out[vb + h * vd..vb + h * vd + vd];
                for kk in 0..kd {
                    let qv = qh[kk];
                    let row = &sh[kk * vd..kk * vd + vd];
                    for d in 0..vd {
                        oh[d] += qv * row[d];
                    }
                }
                for o in oh.iter_mut() {
                    *o *= qscale;
                }
            }
        }
        r.vals[dst.0 as usize] = out;
        r.loc[dst.0 as usize] = Loc::Host;
        Ok(())
    }
}
