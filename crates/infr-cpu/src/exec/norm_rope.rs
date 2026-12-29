//! The norms, softmax, RoPE and the hyper-connection mixes.

use super::*;

/// Refuse a stream count the fixed-size per-token scratch every backend uses cannot hold. See
/// `infr_core::graph::HYPER_CONNECT_MAX_MULT`; `what` names the op in the message.
fn hyper_check_hc(hc: usize, what: &str) -> Result<()> {
    let max = infr_core::graph::HYPER_CONNECT_MAX_MULT as usize;
    ensure!(
        hc >= 1 && hc <= max,
        "{what}: hc_mult {hc} outside the supported 1..={max} (every shipped DeepSeek V4 config \
         uses 4; the GPU kernels hold a token's whole hc*hc mixing matrix in a fixed-size array)"
    );
    Ok(())
}

/// Shared `pre` stream-collapse coefficients for `Op::HyperConnectMix` and
/// `Op::HyperConnectMixIndep`: `sigmoid(mix[t, h] * scale + base[h]) + eps`.
fn compute_hc_pre(
    mx: &[f32],
    mix_dim: usize,
    scale: f32,
    bs: &[f32],
    eps: f32,
    rows: usize,
    hc: usize,
) -> Vec<f32> {
    let mut pre_out = vec![0f32; rows * hc];
    for (t, p) in pre_out.chunks_exact_mut(hc).enumerate() {
        for (h, o) in p.iter_mut().enumerate() {
            let z = mx[t * mix_dim + h] * scale + bs[h];
            *o = math::sigmoid(z) + eps;
        }
    }
    pre_out
}

/// One token's Sinkhorn normalisation for `Op::HyperConnectMix`: in place over the `hc*hc` logit
/// matrix `m`, laid out `dst + hc*src` so `dst` is the fast axis (ggml's `[dst_hc, src_hc]`).
///
/// Transcribed from `deepseek4.cpp`'s `build_hc_sinkhorn`: softmax over `dst`, `+ eps` on every
/// element, then ONE normalisation over `src` followed by `n_iter - 1` (over-`dst`, over-`src`)
/// rounds. The asymmetry is the reference's (its loop starts at `i = 1`), and each sum takes
/// `+ eps` again before it divides — `Op::HyperConnectMix`'s doc lists every place `eps` is added.
/// Both reductions run their axis ASCENDING, `ggml_sum_rows`' order.
///
/// Named for the axis each normalisation REDUCES over, which is the opposite of what llama.cpp's
/// `norm_cols`/`norm_rows` lambdas are called there.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn hyper_sinkhorn(m: &mut [f32], hc: usize, eps: f32, n_iter: u32) {
    // Softmax over dst — a contiguous run of `hc` per src column — then the post-softmax eps.
    for src in 0..hc {
        let col = &mut m[src * hc..][..hc];
        let mx = col.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0f32;
        math::exp_sub_slice(col, mx);
        for v in col.iter() {
            sum += *v;
        }
        for v in col.iter_mut() {
            *v = *v / sum + eps;
        }
    }
    // Divide each dst row by its sum over src.
    let norm_src = |m: &mut [f32]| {
        for dst in 0..hc {
            let mut s = 0f32;
            for src in 0..hc {
                s += m[dst + hc * src];
            }
            let d = s + eps;
            for src in 0..hc {
                m[dst + hc * src] /= d;
            }
        }
    };
    // Divide each src column by its sum over dst.
    let norm_dst = |m: &mut [f32]| {
        for src in 0..hc {
            let col = &mut m[src * hc..][..hc];
            let d = col.iter().sum::<f32>() + eps;
            for v in col.iter_mut() {
                *v /= d;
            }
        }
    };
    norm_src(m);
    for _ in 1..n_iter {
        norm_dst(m);
        norm_src(m);
    }
}

/// `ActQuant`'s per-row absmax scale: `127.0 / max(1e-5, max_i |row[i]|)`.
fn act_quant_scale(row: &[f32]) -> f32 {
    let amax = row.iter().fold(1e-5_f32, |m, &v| m.max(v.abs()));
    127.0_f32 / amax
}

/// One `ActQuant` value: `clamp(roundEven(v * scale), -128.0, 127.0) / scale`.
fn act_quant_round(v: f32, scale: f32) -> f32 {
    (v * scale).round_ties_even().clamp(-128.0, 127.0) / scale
}

impl CpuBackend {
    pub(super) fn op_act_quant(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::ActQuant { x, dst, rows, dim } = *op else {
            unreachable!("`exec_op` sends only `Op::ActQuant` here")
        };
        let (rows, dim) = (rows as usize, dim as usize);
        let xs = &vals[x.0 as usize];
        let mut out = rc.for_overwrite(rows * dim);
        self.pool().for_chunks_mut(&mut out, dim, 4, &|r, orow| {
            let xrow = &xs[r * dim..r * dim + dim];
            let scale = act_quant_scale(xrow);
            for i in 0..dim {
                orow[i] = act_quant_round(xrow[i], scale);
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_rms_norm(&self, cx: ExecCtx<'_>, op: &Op) -> Result<Option<TensorId>> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            q8_cache,
            q8_32_cache,
            fusion,
            op_idx,
            reference,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::RmsNorm {
            x,
            weight: w,
            dst,
            rows,
            dim,
            eps,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::RmsNorm` here")
        };
        let (rows, dim) = (rows as usize, dim as usize);
        let xs = &vals[x.0 as usize];
        let ws = weight(w)?;
        // `RmsNorm -> in-place ActQuant`: compute each normalized row, then round it with the
        // exact `op_act_quant` formula; the absorbed `ActQuant` is skipped by the walk.
        let fused_act_quant = fusion.is_some_and(|f| f.rmsnorm_act_quant.contains_key(&op_idx));
        let compute_row = |r: usize, orow: &mut [f32]| {
            let xrow = &xs[r * dim..r * dim + dim];
            let ss: f32 = (0..dim).map(|i| xrow[i] * xrow[i]).sum::<f32>() / dim as f32;
            let s = 1.0 / (ss + eps).sqrt();
            for i in 0..dim {
                orow[i] = xrow[i] * s * ws[i];
            }
            if fused_act_quant {
                let scale = act_quant_scale(orow);
                for v in orow.iter_mut() {
                    *v = act_quant_round(*v, scale);
                }
            }
        };
        if !reference && let Some(&emit) = fusion.and_then(|f| f.quant_emit.get(&op_idx)) {
            // With a fused `RmsNorm -> ActQuant`, the `ActQuant` op is skipped and `dst` itself
            // must hold the act-quantized f32 row its consumers read, so a `quant_only` emitter
            // still has to write the f32 output.
            let emit = if fused_act_quant {
                fusion::QuantEmit {
                    quant_only: false,
                    ..emit
                }
            } else {
                emit
            };
            let mut out = (!emit.quant_only).then(|| rc.for_overwrite(rows * dim));
            fusion::run_with_quant_emit(
                self.pool(),
                rows,
                dim,
                emit,
                out.as_deref_mut(),
                &mut q8_cache[dst.0 as usize],
                &mut q8_32_cache[dst.0 as usize],
                &compute_row,
            );
            if let Some(out) = out {
                rc.set(vals, dst.0 as usize, out);
            }
            return Ok(Some(dst));
        }
        // Rows are independent (no cross-row reduction) — spin-pool over rows, so the pool's
        // size changes no bit.
        let mut out = rc.for_overwrite(rows * dim);
        self.pool().for_chunks_mut(&mut out, dim, 4, &compute_row);
        rc.set(vals, dst.0 as usize, out);
        Ok(None)
    }

    /// Fused `Add(a, b -> add_dst) + RmsNorm(add_dst, w -> norm_dst)` (optionally chained with
    /// `QuantEmit` on `norm_dst`): one row pass computes `h = a + b`, stores `add_dst` in place
    /// when safe, accumulates `ss_sum += h * h` in ascending `0..dim` order, and writes
    /// `h * s * ws[i]` (quantizing in L1 if fused).
    pub(super) fn op_add_rms_norm(
        &self,
        cx: ExecCtx<'_>,
        add_op: &Op,
        norm_op: &Op,
    ) -> Result<Option<TensorId>> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            q8_cache,
            q8_32_cache,
            fusion,
            op_idx,
            reference,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::Add {
            a,
            b,
            dst: add_dst,
            n,
        } = *add_op
        else {
            unreachable!("`op_add_rms_norm` expects `Op::Add`")
        };
        let Op::RmsNorm {
            weight: w,
            dst: norm_dst,
            rows,
            dim,
            eps,
            ..
        } = *norm_op
        else {
            unreachable!("`op_add_rms_norm` expects `Op::RmsNorm`")
        };
        let (n, rows, dim) = (n as usize, rows as usize, dim as usize);
        let ws = weight(w)?;
        let emit = (!reference)
            .then(|| fusion.and_then(|f| f.quant_emit.get(&op_idx).copied()))
            .flatten();

        // Dispatch on aliasing so no `&[f32]` and `&mut [f32]` slices ever overlap.
        let mut norm_owned = emit
            .is_none_or(|e| !e.quant_only)
            .then(|| rc.for_overwrite(rows * dim));

        enum AddSrc<'a> {
            InPlaceBoth,
            InPlaceA(&'a [f32]),
            InPlaceB(&'a [f32]),
            OutOfPlace(&'a [f32], &'a [f32]),
        }

        let in_place = (add_dst == a || add_dst == b) && vals[add_dst.0 as usize].len() == n;
        let mut add_owned = (!in_place).then(|| rc.for_overwrite(n));
        let (src, add_buf): (AddSrc<'_>, &mut [f32]) = if in_place {
            if add_dst == a && add_dst == b {
                (AddSrc::InPlaceBoth, &mut vals[add_dst.0 as usize][..n])
            } else if add_dst == a {
                let (bv, av) = borrow_two_mut(vals, b.0 as usize, add_dst.0 as usize);
                (AddSrc::InPlaceA(&bv[..n]), &mut av[..n])
            } else {
                let (av, bv) = borrow_two_mut(vals, a.0 as usize, add_dst.0 as usize);
                (AddSrc::InPlaceB(&av[..n]), &mut bv[..n])
            }
        } else {
            let av = &vals[a.0 as usize][..n];
            let bv = &vals[b.0 as usize][..n];
            let dst_buf = add_owned
                .as_mut()
                .expect("out-of-place allocates add_owned");
            (AddSrc::OutOfPlace(av, bv), &mut dst_buf[..n])
        };

        let add_ptr = pool::SendPtr::new(add_buf.as_mut_ptr());
        let compute_row = |r: usize, nrow: &mut [f32]| {
            let base = r * dim;
            // SAFETY: each row `r in 0..rows` owns its disjoint `[base..base + dim]` slice of
            // `add_buf` (length `n = rows * dim`), and `src` borrows only buffers disjoint from
            // `add_buf`.
            let out_row = unsafe { std::slice::from_raw_parts_mut(add_ptr.get().add(base), dim) };
            let mut ss_sum = 0.0f32;
            match src {
                AddSrc::InPlaceBoth => {
                    for slot in out_row.iter_mut() {
                        let h = *slot + *slot;
                        *slot = h;
                        ss_sum += h * h;
                    }
                }
                AddSrc::InPlaceA(bv) => {
                    let brow = &bv[base..base + dim];
                    for i in 0..dim {
                        let h = out_row[i] + brow[i];
                        out_row[i] = h;
                        ss_sum += h * h;
                    }
                }
                AddSrc::InPlaceB(av) => {
                    let arow = &av[base..base + dim];
                    for i in 0..dim {
                        let h = arow[i] + out_row[i];
                        out_row[i] = h;
                        ss_sum += h * h;
                    }
                }
                AddSrc::OutOfPlace(av, bv) => {
                    let arow = &av[base..base + dim];
                    let brow = &bv[base..base + dim];
                    for i in 0..dim {
                        let h = arow[i] + brow[i];
                        out_row[i] = h;
                        ss_sum += h * h;
                    }
                }
            }
            let ss = ss_sum / dim as f32;
            let s = 1.0 / (ss + eps).sqrt();
            for i in 0..dim {
                nrow[i] = out_row[i] * s * ws[i];
            }
        };

        let preserved = if let Some(emit) = emit {
            fusion::run_with_quant_emit(
                self.pool(),
                rows,
                dim,
                emit,
                norm_owned.as_deref_mut(),
                &mut q8_cache[norm_dst.0 as usize],
                &mut q8_32_cache[norm_dst.0 as usize],
                &compute_row,
            );
            Some(norm_dst)
        } else {
            let norm_out = norm_owned
                .as_mut()
                .expect("unquantized Add+RmsNorm allocates norm_out");
            self.pool().for_chunks_mut(norm_out, dim, 4, &compute_row);
            None
        };

        if let Some(add_out) = add_owned {
            rc.set(vals, add_dst.0 as usize, add_out);
        }
        if let Some(norm_out) = norm_owned {
            rc.set(vals, norm_dst.0 as usize, norm_out);
        }
        Ok(preserved)
    }

    /// Fused `RmsNorm(x, w -> sub) + Add(residual, sub -> add_dst)` when `sub` is `Internal` and
    /// dead after `Add`: mutates `vals[add_dst]` in place when `add_dst == residual && add_dst != x`,
    /// preserving the exact operand order (`dst_is_a`).
    pub(super) fn op_fused_rms_norm_add(
        &self,
        cx: ExecCtx<'_>,
        norm_op: &Op,
        fused_add: fusion::FusedAdd,
    ) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::RmsNorm {
            x,
            weight: w,
            rows,
            dim,
            eps,
            ..
        } = *norm_op
        else {
            unreachable!("`op_fused_rms_norm_add` expects `Op::RmsNorm`")
        };
        let (rows, dim) = (rows as usize, dim as usize);
        let n = rows * dim;
        let ws = weight(w)?;
        let fusion::FusedAdd {
            residual,
            dst: add_dst,
            dst_is_a,
        } = fused_add;
        if add_dst == residual && add_dst != x && vals[add_dst.0 as usize].len() == n {
            let (xs, dvals) = borrow_two_mut(vals, x.0 as usize, add_dst.0 as usize);
            self.pool().for_chunks_mut(dvals, dim, 4, &|r, drow| {
                let xrow = &xs[r * dim..r * dim + dim];
                let ss: f32 = (0..dim).map(|i| xrow[i] * xrow[i]).sum::<f32>() / dim as f32;
                let s = 1.0 / (ss + eps).sqrt();
                for i in 0..dim {
                    let normed = xrow[i] * s * ws[i];
                    drow[i] = fusion::add_ordered(normed, drow[i], dst_is_a);
                }
            });
        } else {
            let xs = &vals[x.0 as usize];
            let rs = &vals[residual.0 as usize];
            let mut out = rc.for_overwrite(n);
            self.pool().for_chunks_mut(&mut out, dim, 4, &|r, orow| {
                let xrow = &xs[r * dim..r * dim + dim];
                let rrow = &rs[r * dim..r * dim + dim];
                let ss: f32 = (0..dim).map(|i| xrow[i] * xrow[i]).sum::<f32>() / dim as f32;
                let s = 1.0 / (ss + eps).sqrt();
                for i in 0..dim {
                    let normed = xrow[i] * s * ws[i];
                    orow[i] = fusion::add_ordered(normed, rrow[i], dst_is_a);
                }
            });
            rc.set(vals, add_dst.0 as usize, out);
        }
        Ok(())
    }

    pub(super) fn op_rms_norm_add(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            op_idx,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::RmsNormAdd {
            x,
            weight: w,
            dst,
            rows,
            dim,
            eps,
            scale,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::RmsNormAdd` here")
        };
        let (rows, dim) = (rows as usize, dim as usize);
        let n = rows.checked_mul(dim).ok_or_else(|| {
            self.refuse(format!(
                "cpu backend: op {op_idx}: RmsNormAdd rows ({rows}) * dim ({dim}) overflows"
            ))
        })?;
        let xs = &vals[x.0 as usize];
        let ws = weight(w)?;
        let mut dst_vals = rc.copy_of(&vals[dst.0 as usize]);
        if n > 0 {
            if xs.len() < n {
                return Err(self.refuse(format!(
                    "cpu backend: op {op_idx}: RmsNormAdd x has {} elements, need {n}",
                    xs.len()
                )));
            }
            if ws.len() < dim {
                return Err(self.refuse(format!(
                    "cpu backend: op {op_idx}: RmsNormAdd weight has {} elements, need {dim}",
                    ws.len()
                )));
            }
            if dst_vals.len() < n {
                return Err(self.refuse(format!(
                    "cpu backend: op {op_idx}: RmsNormAdd dst has {} elements, need {n}",
                    dst_vals.len()
                )));
            }
            self.pool()
                .for_chunks_mut(&mut dst_vals[..n], dim, 4, &|r, drow| {
                    let xrow = &xs[r * dim..r * dim + dim];
                    let ss: f32 = (0..dim).map(|i| xrow[i] * xrow[i]).sum::<f32>() / dim as f32;
                    let s = 1.0 / (ss + eps).sqrt();
                    for i in 0..dim {
                        let v = drow[i] + xrow[i] * s * ws[i];
                        drow[i] = if scale == 1.0 { v } else { v * scale };
                    }
                });
        }
        rc.set(vals, dst.0 as usize, dst_vals);
        Ok(())
    }

    pub(super) fn op_layer_norm(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::LayerNorm {
            x,
            weight: w,
            bias,
            dst,
            rows,
            dim,
            eps,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::LayerNorm` here")
        };
        let (rows, dim) = (rows as usize, dim as usize);
        let xs = &vals[x.0 as usize];
        let ws = weight(w)?;
        let bs = weight(bias)?;
        // Mean-centred norm (ggml_norm): biased variance, eps inside the sqrt, then
        // `* weight + bias`. Rows are independent — spin-pool over rows like RmsNorm.
        let mut out = rc.for_overwrite(rows * dim);
        self.pool().for_chunks_mut(&mut out, dim, 4, &|r, orow| {
            let xrow = &xs[r * dim..r * dim + dim];
            let mean = xrow.iter().sum::<f32>() / dim as f32;
            let var = xrow.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
            let s = 1.0 / (var + eps).sqrt();
            for i in 0..dim {
                orow[i] = (xrow[i] - mean) * s * ws[i] + bs[i];
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_softmax(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::Softmax {
            x,
            dst,
            rows,
            dim,
            scale,
            scale_buf,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::Softmax` here")
        };
        let (rows, dim) = (rows as usize, dim as usize);
        // See `Op::Softmax::scale_buf`'s doc. A CPU graph sets it only for an emulated
        // reference's canvas denoise step, whose graph is the GPU's.
        let scale = match scale_buf {
            Some(sb) => vals[sb.0 as usize][0],
            None => scale,
        };
        let xs = &vals[x.0 as usize];
        let mut out = rc.zeroed(rows * dim);
        self.pool().for_chunks_mut(&mut out, dim, 1, &|r, o| {
            let row = &xs[r * dim..r * dim + dim];
            let mx = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v * scale));
            for (dst_v, &v) in o.iter_mut().zip(row) {
                *dst_v = v * scale - mx;
            }
            math::exp_slice(o);
            let mut denom = 0f32;
            for &e in o.iter() {
                denom += e;
            }
            let inv = 1.0 / denom;
            for dst_v in o.iter_mut() {
                *dst_v *= inv;
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_qk_norm(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::QkNorm {
            x,
            weight: w,
            dst,
            rows,
            n_head,
            head_dim,
            eps,
            x_stride,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::QkNorm` here")
        };
        // Strided reads (qwen35's q+g interleave) are wired only into QkNormRope, and
        // no emitter strides this op; refuse rather than read the rows as packed.
        ensure!(x_stride == 0, "QkNorm: strided x is not supported");
        let (rows, nh, hd) = (rows as usize, n_head as usize, head_dim as usize);
        let xs = &vals[x.0 as usize];
        // `None` = V4's weightless Q norm (bare `ggml_rms_norm` per head): the scale is
        // the only factor. The reduction is identical either way.
        let ws = w.map(weight).transpose()?;
        let mut out = rc.zeroed(rows * nh * hd);
        for r in 0..rows {
            for h in 0..nh {
                let b = (r * nh + h) * hd;
                let ss: f32 = (0..hd).map(|i| xs[b + i] * xs[b + i]).sum::<f32>() / hd as f32;
                let s = 1.0 / (ss + eps).sqrt();
                match &ws {
                    Some(ws) => {
                        for i in 0..hd {
                            out[b + i] = xs[b + i] * s * ws[i];
                        }
                    }
                    None => {
                        for i in 0..hd {
                            out[b + i] = xs[b + i] * s;
                        }
                    }
                }
            }
        }
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    // Fused per-head RMSNorm + SiLU gate multiply (qwen35 DeltaNet z-gate). Reduction
    // structure is IDENTICAL to the `QkNorm` arm above (bit-stable normalization); the
    // gate multiply is the extra elementwise step `GatedAct(Silu)` would otherwise do
    // as a second op.
    pub(super) fn op_gated_rms_norm(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::GatedRmsNorm {
            x,
            weight: w,
            gate,
            dst,
            rows,
            n_head,
            head_dim,
            eps,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::GatedRmsNorm` here")
        };
        let (rows, nh, hd) = (rows as usize, n_head as usize, head_dim as usize);
        let xs = &vals[x.0 as usize];
        let zs = &vals[gate.0 as usize];
        let ws = weight(w)?;
        let mut out = rc.zeroed(rows * nh * hd);
        let mut silu = vec![0f32; hd];
        for r in 0..rows {
            for h in 0..nh {
                let b = (r * nh + h) * hd;
                let ss: f32 = (0..hd).map(|i| xs[b + i] * xs[b + i]).sum::<f32>() / hd as f32;
                let s = 1.0 / (ss + eps).sqrt();
                silu.copy_from_slice(&zs[b..b + hd]);
                math::silu_slice(&mut silu);
                for i in 0..hd {
                    let normed = xs[b + i] * s * ws[i];
                    out[b + i] = normed * silu[i];
                }
            }
        }
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_rope(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::Rope {
            x,
            positions,
            dst,
            rows,
            n_head,
            head_dim,
            rope_dim,
            theta,
            freq_factors,
            neox,
            backward,
            x_stride,
            x_off,
            bias,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::Rope` here")
        };
        let (rows, nh, hd, rd) = (
            rows as usize,
            n_head as usize,
            head_dim as usize,
            rope_dim as usize,
        );
        let src_stride = if x_stride == 0 {
            nh * hd
        } else {
            x_stride as usize
        };
        let x_off = x_off as usize;
        let xs = &vals[x.0 as usize];
        let pos = &vals[positions.0 as usize];
        let ff = freq_factors.map(|f| &vals[f.0 as usize]);
        let bs = bias.map(weight).transpose()?;
        let mut out = rc.for_overwrite(rows * nh * hd);
        let hf = rd / 2;
        let sin_sign = if backward { -1.0 } else { 1.0 };
        let freqs = self.rope_freqs(theta, rd);
        self.pool()
            .for_chunks_mut(&mut out[..rows * nh * hd], nh * hd, 1, &|r, orow| {
                let p0 = pos[r];
                let sc: Vec<(f32, f32)> = (0..hf)
                    .map(|p| {
                        let (s, c) = math::rope_sin_cos(p0, freqs[p], ff.map(|ff| ff[p]));
                        (s * sin_sign, c)
                    })
                    .collect();
                let row_base = r * src_stride + x_off;
                for h in 0..nh {
                    let b = h * hd;
                    for i in 0..hd {
                        let src = xs[row_base + b + i];
                        orow[b + i] = match &bs {
                            Some(bs) => src + bs[b + i],
                            None => src,
                        };
                    }
                    for (p, &(s, c)) in sc.iter().enumerate() {
                        let (i0, i1) = if neox {
                            (p, p + hf)
                        } else {
                            (2 * p, 2 * p + 1)
                        };
                        let a = orow[b + i0];
                        let bb = orow[b + i1];
                        orow[b + i0] = a * c - bb * s;
                        orow[b + i1] = a * s + bb * c;
                    }
                }
            });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_qk_norm_rope(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::QkNormRope {
            x,
            weight: w,
            positions,
            dst,
            rows,
            n_head,
            head_dim,
            rope_dim,
            theta,
            eps,
            freq_factors,
            x_stride,
            x_off,
            x_head_stride,
            ..
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::QkNormRope` here")
        };
        let (rows, nh, hd, rd) = (
            rows as usize,
            n_head as usize,
            head_dim as usize,
            rope_dim as usize,
        );
        let raw = &vals[x.0 as usize];
        let x_stride = x_stride as usize;
        let src_stride = if x_stride > 0 { x_stride } else { nh * hd };
        let head_stride = if x_head_stride > 0 {
            x_head_stride as usize
        } else if x_stride > 0 {
            x_stride / nh.max(1)
        } else {
            hd
        };
        let x_off = x_off as usize;
        let ws = weight(w)?;
        let pos = &vals[positions.0 as usize];
        let ff = freq_factors.map(|f| &vals[f.0 as usize]);
        let mut out = rc.for_overwrite(rows * nh * hd);
        let hf = rd / 2;
        let freqs = self.rope_freqs(theta, rd);
        self.pool()
            .for_chunks_mut(&mut out, nh * hd, 1, &|r, orow| {
                let p0 = pos[r];
                let cs: Vec<(f32, f32)> = (0..hf)
                    .map(|p| {
                        let (s, c) = math::rope_sin_cos(p0, freqs[p], ff.map(|ff| ff[p]));
                        (c, s)
                    })
                    .collect();
                let row_base = r * src_stride + x_off;
                for h in 0..nh {
                    let b = h * hd;
                    let src_b = row_base + h * head_stride;
                    let ss: f32 = (0..hd)
                        .map(|i| raw[src_b + i] * raw[src_b + i])
                        .sum::<f32>()
                        / hd as f32;
                    let s = 1.0 / (ss + eps).sqrt();
                    for i in 0..hd {
                        orow[b + i] = raw[src_b + i] * s * ws[i];
                    }
                    #[expect(
                        clippy::needless_range_loop,
                        reason = "`p` also picks the second element of the rotated pair, `p + hf`"
                    )]
                    for p in 0..hf {
                        let (i0, i1) = (p, p + hf);
                        let (c, sn) = cs[p];
                        let a = orow[b + i0];
                        let bb = orow[b + i1];
                        orow[b + i0] = a * c - bb * sn;
                        orow[b + i1] = a * sn + bb * c;
                    }
                }
            });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_hyper_connect_mix(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::HyperConnectMix {
            mixes,
            scale,
            base,
            pre,
            gates,
            rows,
            hc,
            eps,
            n_iter,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::HyperConnectMix` here")
        };
        let (rows, hc) = (rows as usize, hc as usize);
        hyper_check_hc(hc, "cpu Op::HyperConnectMix")?;
        ensure!(
            n_iter >= 1,
            "cpu Op::HyperConnectMix: n_iter {n_iter} — Sinkhorn runs at least one \
                 normalisation over src"
        );
        let mx = &vals[mixes.0 as usize];
        let sc = weight(scale)?;
        let bs = weight(base)?;
        // The head form's `mixes` is the `pre` chunk alone (its `output_hc_fn` is
        // `{hc_dim, hc}`) — see `Op::HyperConnectMix`'s doc.
        let (mix_dim, n_scale) = if gates.is_some() {
            ((2 + hc) * hc, 3)
        } else {
            (hc, 1)
        };
        ensure!(
            mx.len() >= rows * mix_dim && sc.len() >= n_scale && bs.len() >= mix_dim,
            "cpu Op::HyperConnectMix: mixes {} / scale {} / base {} too small for rows \
                 {rows}, hc {hc} (needs {}, {n_scale}, {mix_dim})",
            mx.len(),
            sc.len(),
            bs.len(),
            rows * mix_dim,
        );
        let pre_out = compute_hc_pre(mx, mix_dim, sc[0], &bs, eps, rows, hc);
        // Every output is built before any is stored: `mx`/`sc`/`bs` borrow `vals`.
        let gate_out = gates.map(|infr_core::graph::HyperGates { post, comb }| {
            let mut post_out = vec![0f32; rows * hc];
            for (t, p) in post_out.chunks_exact_mut(hc).enumerate() {
                for (h, o) in p.iter_mut().enumerate() {
                    let z = mx[t * mix_dim + hc + h] * sc[1] + bs[hc + h];
                    // sigmoid, then × 2 — NOT + eps. Adjacent chunk, different tail.
                    *o = 2.0 / (1.0 + math::exp(-z));
                }
            }
            let mut comb_out = vec![0f32; rows * hc * hc];
            // Rows are independent; each is a `hc*hc` Sinkhorn, so the grain is a whole
            // token's matrix.
            self.pool()
                .for_chunks_mut(&mut comb_out, hc * hc, 8, &|t, m| {
                    // comb's chunk starts at 2*hc and its flat index is `dst + hc*src`
                    // — the same layout Sinkhorn and `Op::HyperConnectPost` read.
                    for (i, o) in m.iter_mut().enumerate() {
                        *o = mx[t * mix_dim + 2 * hc + i] * sc[2] + bs[2 * hc + i];
                    }
                    hyper_sinkhorn(m, hc, eps, n_iter);
                });
            (post, post_out, comb, comb_out)
        });
        rc.set(vals, pre.0 as usize, pre_out);
        if let Some((post, post_out, comb, comb_out)) = gate_out {
            rc.set(vals, post.0 as usize, post_out);
            rc.set(vals, comb.0 as usize, comb_out);
        }
        Ok(())
    }

    pub(super) fn op_hyper_connect_pre(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, dots, .. } = cx;
        let Op::HyperConnectPre {
            x,
            weights,
            dst,
            rows,
            hc,
            n_embd,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::HyperConnectPre` here")
        };
        let (rows, hc, ne) = (rows as usize, hc as usize, n_embd as usize);
        hyper_check_hc(hc, "cpu Op::HyperConnectPre")?;
        let xs = &vals[x.0 as usize];
        let ws = &vals[weights.0 as usize];
        let mut out = rc.zeroed(rows * ne);
        self.pool().for_chunks_mut(&mut out, ne, 1, &|t, o| {
            // dst[t, i] = Σ_h x[t, h, i] * w[t, h], h ASCENDING — the accumulation
            // order llama.cpp's chain of `ggml_add`s builds up.
            for h in 0..hc {
                let w = ws[t * hc + h];
                let xr = &xs[(t * hc + h) * ne..][..ne];
                dots.axpy(o, xr, w);
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_hyper_connect_post(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, dots, .. } = cx;
        let Op::HyperConnectPost {
            x,
            residual,
            post,
            comb,
            dst,
            rows,
            hc,
            n_embd,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::HyperConnectPost` here")
        };
        let (rows, hc, ne) = (rows as usize, hc as usize, n_embd as usize);
        hyper_check_hc(hc, "cpu Op::HyperConnectPost")?;
        let xs = &vals[x.0 as usize];
        let rs = &vals[residual.0 as usize];
        let ps = &vals[post.0 as usize];
        let cs = &vals[comb.0 as usize];
        let mut out = rc.zeroed(rows * hc * ne);
        // One chunk per (token, dst stream).
        self.pool().for_chunks_mut(&mut out, ne, 4, &|c, o| {
            let (t, d) = (c / hc, c % hc);
            let xr = &xs[t * ne..][..ne];
            let g = ps[t * hc + d];
            for (o, &xv) in o.iter_mut().zip(xr) {
                *o = xv * g;
            }
            for src in 0..hc {
                // comb[t, dst, src] at `dst + hc*src` — transposing this is the
                // failure `Op::HyperConnectMix`'s doc warns about.
                let w = cs[t * hc * hc + d + hc * src];
                let rr = &rs[(t * hc + src) * ne..][..ne];
                dots.axpy(o, rr, w);
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_hyper_connect_pre_gated(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::HyperConnectPreGated {
            x,
            gate,
            dst,
            rows,
            hc,
            n_embd,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::HyperConnectPreGated` here")
        };
        let (rows, hc, ne) = (rows as usize, hc as usize, n_embd as usize);
        ensure!(hc >= 1, "cpu Op::HyperConnectPreGated: hc must be >= 1");
        let xs = &vals[x.0 as usize];
        let gs = &vals[gate.0 as usize];
        let need = rows * hc * ne;
        ensure!(
            xs.len() >= need && gs.len() >= need,
            "cpu Op::HyperConnectPreGated: x ({}) / gate ({}) too small for {rows}x{hc}x{ne}",
            xs.len(),
            gs.len()
        );
        let inv_hc = 1.0f32 / hc as f32;
        let mut out = rc.for_overwrite(rows * ne);
        self.pool().for_chunks_mut(&mut out, ne, 1, &|t, o| {
            fusion::with_row_buf(ne, |sig| {
                for h in 0..hc {
                    let off = (t * hc + h) * ne;
                    let xr = &xs[off..off + ne];
                    sig.copy_from_slice(&gs[off..off + ne]);
                    math::sigmoid_slice(sig);
                    if h == 0 {
                        for i in 0..ne {
                            o[i] = xr[i] * sig[i];
                        }
                    } else {
                        for i in 0..ne {
                            o[i] += xr[i] * sig[i];
                        }
                    }
                }
            });
            for v in o.iter_mut() {
                *v *= inv_hc;
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_hyper_connect_post_gated(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::HyperConnectPostGated {
            x,
            residual,
            inject,
            dst,
            rows,
            hc,
            n_embd,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::HyperConnectPostGated` here")
        };
        let (rows, hc, ne) = (rows as usize, hc as usize, n_embd as usize);
        ensure!(hc >= 1, "cpu Op::HyperConnectPostGated: hc must be >= 1");
        let xs = &vals[x.0 as usize];
        let rs = &vals[residual.0 as usize];
        let inj = &vals[inject.0 as usize];
        ensure!(
            xs.len() >= rows * ne && rs.len() >= rows * hc * ne && inj.len() >= rows * hc,
            "cpu Op::HyperConnectPostGated: operand buffer too small for {rows}x{hc}x{ne}"
        );
        let mut out = rc.for_overwrite(rows * hc * ne);
        self.pool().for_chunks_mut(&mut out, ne, 4, &|c, o| {
            let (t, d) = (c / hc, c % hc);
            let xr = &xs[t * ne..t * ne + ne];
            let rr = &rs[c * ne..c * ne + ne];
            let w = math::sigmoid(inj[t * hc + d]) * 2.0;
            for i in 0..ne {
                o[i] = rr[i] + xr[i] * w;
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_hyper_connect_mix_indep(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::HyperConnectMixIndep {
            mixes,
            scale,
            base,
            pre,
            post,
            rows,
            hc,
            eps,
            magnitude,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::HyperConnectMixIndep` here")
        };
        let (rows, hc) = (rows as usize, hc as usize);
        hyper_check_hc(hc, "cpu Op::HyperConnectMixIndep")?;
        let mx = &vals[mixes.0 as usize];
        let sc = weight(scale)?;
        let bs = weight(base)?;
        let mix_dim = 2 * hc;
        ensure!(
            mx.len() >= rows * mix_dim && sc.len() >= 2 && bs.len() >= mix_dim,
            "cpu Op::HyperConnectMixIndep: mixes {} / scale {} / base {} too small for rows \
             {rows}, hc {hc} (needs {}, 2, {mix_dim})",
            mx.len(),
            sc.len(),
            bs.len(),
            rows * mix_dim,
        );
        let pre_out = compute_hc_pre(mx, mix_dim, sc[0], &bs, eps, rows, hc);
        let mut post_out = vec![0f32; rows * hc];
        for (t, p) in post_out.chunks_exact_mut(hc).enumerate() {
            for (h, o) in p.iter_mut().enumerate() {
                let z = mx[t * mix_dim + hc + h] * sc[1] + bs[hc + h];
                *o = math::sigmoid(z) * magnitude + eps;
            }
        }
        rc.set(vals, pre.0 as usize, pre_out);
        rc.set(vals, post.0 as usize, post_out);
        Ok(())
    }

    pub(super) fn op_hyper_connect_post_indep(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::HyperConnectPostIndep {
            x,
            residual,
            post,
            dst,
            rows,
            hc,
            n_embd,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::HyperConnectPostIndep` here")
        };
        let (rows, hc, ne) = (rows as usize, hc as usize, n_embd as usize);
        hyper_check_hc(hc, "cpu Op::HyperConnectPostIndep")?;
        let xs = &vals[x.0 as usize];
        let rs = &vals[residual.0 as usize];
        let ps = &vals[post.0 as usize];
        ensure!(
            xs.len() >= rows * ne && rs.len() >= rows * hc * ne && ps.len() >= rows * hc,
            "cpu Op::HyperConnectPostIndep: operand buffer too small for {rows}x{hc}x{ne}"
        );
        let mut out = rc.for_overwrite(rows * hc * ne);
        self.pool().for_chunks_mut(&mut out, ne, 4, &|c, o| {
            let (t, d) = (c / hc, c % hc);
            let xr = &xs[t * ne..][..ne];
            let rr = &rs[c * ne..][..ne];
            let g = ps[t * hc + d];
            for i in 0..ne {
                o[i] = rr[i] + xr[i] * g;
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_ple_gate(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::PleGate {
            key,
            query,
            value,
            hc_scale,
            valid,
            dst,
            rows,
            hc,
            n_embd,
            copysign,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::PleGate` here")
        };
        let (rows, hc, ne) = (rows as usize, hc as usize, n_embd as usize);
        ensure!(
            hc >= 1 && ne >= 1,
            "cpu Op::PleGate: hc ({hc}) and n_embd ({ne}) must be >= 1"
        );
        let ks = &vals[key.0 as usize];
        let qs = &vals[query.0 as usize];
        let vs = &vals[value.0 as usize];
        let hc_scale_w = hc_scale.map(weight).transpose()?;
        if let Some(ref hs) = hc_scale_w {
            ensure!(
                hs.len() >= hc * ne,
                "cpu Op::PleGate: hc_scale holds {} elements, need {}",
                hs.len(),
                hc * ne
            );
        }
        let valid_v = valid.map(|v| vals[v.0 as usize].as_slice());
        if let Some(vv) = valid_v {
            ensure!(
                vv.len() >= rows,
                "cpu Op::PleGate: valid holds {} elements, need {rows}",
                vv.len()
            );
        }
        let need_kq = rows * hc * ne;
        let need_v = rows * ne;
        ensure!(
            ks.len() >= need_kq && qs.len() >= need_kq && vs.len() >= need_v,
            "cpu Op::PleGate: operand buffer too small for {rows}x{hc}x{ne}"
        );
        let inv_sqrt = 1.0f32 / (ne as f32).sqrt();
        let mut out = rc.for_overwrite(need_kq);
        self.pool().for_chunks_mut(&mut out, hc * ne, 1, &|t, o| {
            let vrow = &vs[t * ne..(t + 1) * ne];
            let mask = valid_v.map(|vv| vv[t]);
            for h in 0..hc {
                let off = (t * hc + h) * ne;
                let krow = &ks[off..off + ne];
                let qrow = &qs[off..off + ne];
                let mut dot = 0.0f32;
                for i in 0..ne {
                    dot += krow[i] * qrow[i];
                }
                let s = dot * inv_sqrt;
                let sgn = if s > 0.0 {
                    1.0f32
                } else if s < 0.0 {
                    -1.0f32
                } else if copysign {
                    1.0f32
                } else {
                    0.0f32
                };
                let gate = math::sigmoid(sgn * s.abs().max(1.0e-6).sqrt());
                let dst_h = &mut o[h * ne..(h + 1) * ne];
                match (hc_scale_w.as_deref(), mask) {
                    (Some(hs), Some(m)) => {
                        let hs_h = &hs[h * ne..(h + 1) * ne];
                        for i in 0..ne {
                            dst_h[i] = (vrow[i] * (gate + hs_h[i])) * m;
                        }
                    }
                    (Some(hs), None) => {
                        let hs_h = &hs[h * ne..(h + 1) * ne];
                        for i in 0..ne {
                            dst_h[i] = vrow[i] * (gate + hs_h[i]);
                        }
                    }
                    (None, Some(m)) => {
                        for i in 0..ne {
                            dst_h[i] = (vrow[i] * gate) * m;
                        }
                    }
                    (None, None) => {
                        for i in 0..ne {
                            dst_h[i] = vrow[i] * gate;
                        }
                    }
                }
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_attn_res(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::AttnRes {
            bank,
            cur,
            score_w,
            dst,
            rows,
            n_ckpt,
            n_embd,
            eps,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::AttnRes` here")
        };
        let (rows, n_ckpt, ne) = (rows as usize, n_ckpt as usize, n_embd as usize);
        ensure!(
            n_ckpt >= 1 && ne >= 1,
            "cpu Op::AttnRes: n_ckpt ({n_ckpt}) and n_embd ({ne}) must be >= 1"
        );
        let bs = &vals[bank.0 as usize];
        let cs = &vals[cur.0 as usize];
        let ws = weight(score_w)?;
        let need_bank = n_ckpt
            .checked_mul(rows)
            .and_then(|n| n.checked_mul(ne))
            .ok_or_else(|| infr_core::error::Error::backend("cpu Op::AttnRes: size overflow"))?;
        let need_cur = rows
            .checked_mul(ne)
            .ok_or_else(|| infr_core::error::Error::backend("cpu Op::AttnRes: size overflow"))?;
        ensure!(
            bs.len() >= need_bank && cs.len() >= need_cur && ws.len() >= ne,
            "cpu Op::AttnRes: operand buffer too small for rows={rows}, n_ckpt={n_ckpt}, n_embd={ne}"
        );
        let mut out = rc.for_overwrite(need_cur);
        if rows > 0 {
            self.pool().for_chunks_mut(&mut out, ne, 1, &|t, orow| {
                let mut scores = vec![0.0f32; n_ckpt + 1];
                for (s, sc) in scores.iter_mut().enumerate() {
                    let v = if s < n_ckpt {
                        &bs[(s * rows + t) * ne..(s * rows + t) * ne + ne]
                    } else {
                        &cs[t * ne..t * ne + ne]
                    };
                    let ss: f32 = v.iter().map(|&x| x * x).sum::<f32>() / ne as f32;
                    let inv_rms = 1.0 / (ss + eps).sqrt();
                    let mut dot = 0.0f32;
                    for (&x, &w) in v.iter().zip(&ws[..ne]) {
                        dot += (x * inv_rms) * w;
                    }
                    *sc = dot;
                }
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                math::exp_sub_slice(&mut scores, mx);
                let sum: f32 = scores.iter().sum();
                for p in &mut scores {
                    *p /= sum;
                }
                orow.fill(0.0);
                for (s, &p) in scores.iter().take(n_ckpt).enumerate() {
                    let v = &bs[(s * rows + t) * ne..(s * rows + t) * ne + ne];
                    for (o, &x) in orow.iter_mut().zip(v) {
                        *o += x * p;
                    }
                }
                let p_cur = scores[n_ckpt];
                let v_cur = &cs[t * ne..t * ne + ne];
                for (o, &x) in orow.iter_mut().zip(v_cur) {
                    *o += x * p_cur;
                }
            });
        }
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }
}

#[cfg(test)]
#[path = "norm_rope_tests.rs"]
mod tests;
