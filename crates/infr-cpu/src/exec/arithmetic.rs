//! The ops that compute their output from their inputs by arithmetic: each works on values or
//! rows independently, with no weight matrix and no cache.

use super::*;

impl CpuBackend {
    pub(super) fn op_gated_act(&self, cx: ExecCtx<'_>, op: &Op) -> Result<Option<TensorId>> {
        let ExecCtx {
            vals,
            rc,
            q8_cache,
            q8_32_cache,
            fusion,
            op_idx,
            reference,
            ..
        } = cx;
        let Op::GatedAct {
            gate,
            up,
            dst,
            rows,
            nff,
            act,
            up_off,
            up_stride,
            gate_stride,
            gate_block_width,
            swiglu_clamp,
            ..
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::GatedAct` here")
        };
        ensure!(
            !matches!(
                act,
                Activation::Situ { beta, linear_beta }
                    if !(beta > 0.0 && beta.is_finite() && linear_beta.is_finite())
            ),
            "cpu Op::GatedAct: Activation::Situ requires finite beta > 0 and finite \
             linear_beta; got {act:?}"
        );
        ensure!(
            swiglu_clamp.is_none()
                || !matches!(
                    act,
                    Activation::Sigmoid
                        | Activation::ReluSquared
                        | Activation::SwigluOai
                        | Activation::Situ { .. }
                ),
            "cpu Op::GatedAct: swiglu_clamp is defined for the gated SiLU/GELU forms \
                 only (llama.cpp clamps in its LLM_FFN_SILU arm); got {act:?}"
        );
        let (rows, nff, up_off, up_stride, gate_stride, gate_block_width) = (
            rows as usize,
            nff as usize,
            up_off as usize,
            up_stride as usize,
            gate_stride as usize,
            gate_block_width as usize,
        );
        let gs = &vals[gate.0 as usize];
        let us = &vals[up.0 as usize];
        let compute_row = |r: usize, orow: &mut [f32]| {
            let gb = if gate_block_width > 0 || gate_stride > 0 {
                r * gate_stride
            } else {
                r * nff
            };
            let ub = if up_stride == 0 {
                r * nff + up_off
            } else {
                r * up_stride + up_off
            };
            let gate_at = |i: usize| {
                let gi = if gate_block_width > 0 {
                    let headw = gate_block_width / 2;
                    let head = i / headw;
                    let off = i % headw;
                    gb + head * gate_block_width + headw + off
                } else {
                    gb + i
                };
                gs[gi]
            };
            gated_act_row(act, swiglu_clamp, &mut orow[..nff], gate_at, |i| us[ub + i]);
        };
        if !reference && let Some(&emit) = fusion.and_then(|f| f.quant_emit.get(&op_idx)) {
            let mut out = (!emit.quant_only).then(|| rc.for_overwrite(rows * nff));
            fusion::run_with_quant_emit(
                self.pool(),
                rows,
                nff,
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
        let mut out = rc.for_overwrite(rows * nff);
        self.pool().for_chunks_mut(&mut out, nff, 1, &compute_row);
        rc.set(vals, dst.0 as usize, out);
        Ok(None)
    }

    pub(super) fn op_gated_act_fused(&self, cx: ExecCtx<'_>, op: &Op) -> Result<Option<TensorId>> {
        let ExecCtx {
            vals,
            rc,
            q8_cache,
            q8_32_cache,
            fusion,
            op_idx,
            reference,
            ..
        } = cx;
        let Op::GatedActFused {
            gu,
            dst,
            rows,
            nff,
            act,
            swiglu_clamp,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::GatedActFused` here")
        };
        ensure!(
            !matches!(
                act,
                Activation::Situ { beta, linear_beta }
                    if !(beta > 0.0 && beta.is_finite() && linear_beta.is_finite())
            ),
            "cpu Op::GatedActFused: Activation::Situ requires finite beta > 0 and finite \
             linear_beta; got {act:?}"
        );
        ensure!(
            swiglu_clamp.is_none()
                || !matches!(
                    act,
                    Activation::Sigmoid
                        | Activation::ReluSquared
                        | Activation::SwigluOai
                        | Activation::Situ { .. }
                ),
            "cpu Op::GatedActFused: swiglu_clamp is defined for the gated SiLU/GELU \
                 forms only (llama.cpp clamps in its LLM_FFN_SILU arm); got {act:?}"
        );
        // Combined [rows, 2*nff] gate|up buffer: gate half first, up half second. Rows
        // are independent, so they fan out over the spin-pool.
        let (rows, nff) = (rows as usize, nff as usize);
        let gus = &vals[gu.0 as usize];
        let compute_row = |r: usize, orow: &mut [f32]| {
            let gb = r * 2 * nff;
            gated_act_row(
                act,
                swiglu_clamp,
                &mut orow[..nff],
                |i| gus[gb + i],
                |i| gus[gb + nff + i],
            );
        };
        if !reference && let Some(&emit) = fusion.and_then(|f| f.quant_emit.get(&op_idx)) {
            let mut out = (!emit.quant_only).then(|| rc.for_overwrite(rows * nff));
            fusion::run_with_quant_emit(
                self.pool(),
                rows,
                nff,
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
        let mut out = rc.for_overwrite(rows * nff);
        self.pool().for_chunks_mut(&mut out, nff, 1, &compute_row);
        rc.set(vals, dst.0 as usize, out);
        Ok(None)
    }

    pub(super) fn op_add(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::Add { a, b, dst, n } = *op else {
            unreachable!("`exec_op` sends only `Op::Add` here")
        };
        let n = n as usize;
        // Elementwise with no cross-element dependency, so it fans out over the
        // spin-pool in chunks.
        let av = &vals[a.0 as usize];
        let bv = &vals[b.0 as usize];
        let mut out = rc.for_overwrite(n);
        self.pool().for_chunks_mut(&mut out, 4096, 4, &|c, oc| {
            let base = c * 4096;
            for (i, o) in oc.iter_mut().enumerate() {
                *o = av[base + i] + bv[base + i];
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    // Broadcast bias: add the length-`n` `bias` to each of `rows` rows (Qwen2 q/k/v).
    pub(super) fn op_add_bias(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::AddBias {
            x,
            bias,
            dst,
            rows,
            n,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::AddBias` here")
        };
        let (rows, n) = (rows as usize, n as usize);
        let xs = &vals[x.0 as usize];
        let bv = weight(bias)?; // bias is a bound weight, not an activation
        // Rows independent — spin-pool over rows.
        let mut out = rc.zeroed(rows * n);
        self.pool().for_chunks_mut(&mut out, n, 1, &|r, orow| {
            for (c, o) in orow.iter_mut().enumerate() {
                *o = xs[r * n + c] + bv[c];
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_scale(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::Scale { x, dst, s, n } = *op else {
            unreachable!("`exec_op` sends only `Op::Scale` here")
        };
        let n = n as usize;
        let xs = &vals[x.0 as usize];
        // Elementwise — chunked spin-pool.
        let mut out = rc.zeroed(n);
        self.pool().for_chunks_mut(&mut out, 4096, 4, &|c, oc| {
            let base = c * 4096;
            for (i, o) in oc.iter_mut().enumerate() {
                *o = xs[base + i] * s;
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_silu(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::Silu { x, dst, n } = *op else {
            unreachable!("`exec_op` sends only `Op::Silu` here")
        };
        let n = n as usize;
        let xs = &vals[x.0 as usize];
        ensure!(
            xs.len() >= n,
            "cpu Op::Silu: x holds {} elements, short of {n}",
            xs.len()
        );
        let mut out = rc.for_overwrite(n);
        self.pool().for_chunks_mut(&mut out, 4096, 4, &|c, oc| {
            let base = c * 4096;
            oc.copy_from_slice(&xs[base..base + oc.len()]);
            math::silu_slice(oc);
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_gelu(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::Gelu { x, dst, n } = *op else {
            unreachable!("`exec_op` sends only `Op::Gelu` here")
        };
        let n = n as usize;
        let xs = &vals[x.0 as usize];
        ensure!(
            xs.len() >= n,
            "cpu Op::Gelu: x holds {} elements, short of {n}",
            xs.len()
        );
        let mut out = rc.for_overwrite(n);
        self.pool().for_chunks_mut(&mut out, 4096, 4, &|c, oc| {
            let base = c * 4096;
            oc.copy_from_slice(&xs[base..base + oc.len()]);
            math::gelu_tanh_slice(oc);
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_gelu_erf(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::GeluErf { x, dst, n } = *op else {
            unreachable!("`exec_op` sends only `Op::GeluErf` here")
        };
        let n = n as usize;
        let xs = &vals[x.0 as usize];
        ensure!(
            xs.len() >= n,
            "cpu Op::GeluErf: x holds {} elements, short of {n}",
            xs.len()
        );
        let mut out = rc.for_overwrite(n);
        self.pool().for_chunks_mut(&mut out, 4096, 4, &|c, oc| {
            let base = c * 4096;
            oc.copy_from_slice(&xs[base..base + oc.len()]);
            math::gelu_erf_slice(oc);
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_relu_squared(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::ReluSquared { x, dst, n } = *op else {
            unreachable!("`exec_op` sends only `Op::ReluSquared` here")
        };
        let n = n as usize;
        let xs = &vals[x.0 as usize];
        ensure!(
            xs.len() >= n,
            "cpu Op::ReluSquared: x holds {} elements, short of {n}",
            xs.len()
        );
        let mut out = rc.for_overwrite(n);
        self.pool().for_chunks_mut(&mut out, 4096, 4, &|c, oc| {
            let base = c * 4096;
            oc.copy_from_slice(&xs[base..base + oc.len()]);
            kernels::act_slice(Activation::ReluSquared, oc);
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_xielu(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::Xielu {
            x,
            dst,
            n,
            alpha_n,
            alpha_p,
            beta,
            eps,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::Xielu` here")
        };
        let n = n as usize;
        let xs = &vals[x.0 as usize];
        ensure!(
            xs.len() >= n,
            "cpu Op::Xielu: x holds {} elements, short of {n}",
            xs.len()
        );
        let alpha_n_eff = beta + math::softplus(alpha_n);
        let alpha_p_eff = math::softplus(alpha_p);
        let mut out = rc.for_overwrite(n);
        self.pool().for_chunks_mut(&mut out, 4096, 4, &|c, oc| {
            let base = c * 4096;
            let len = oc.len();
            for (d, &xv) in oc.iter_mut().zip(&xs[base..base + len]) {
                *d = if xv > 0.0 {
                    alpha_p_eff * xv * xv + beta * xv
                } else {
                    let min_x_eps = xv.min(eps);
                    (math::expm1(min_x_eps) - xv) * alpha_n_eff + beta * xv
                };
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_gaussian_topk(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::GaussianTopk {
            x,
            dst,
            rows,
            dim,
            std_mul,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::GaussianTopk` here")
        };
        let (rows, dim) = (rows as usize, dim as usize);
        ensure!(
            dim >= 2 && std_mul.is_finite(),
            "cpu Op::GaussianTopk: dim ({dim}) must be >= 2 and std_mul ({std_mul}) must be finite"
        );
        let total = rows.checked_mul(dim).ok_or_else(|| {
            infr_core::error::Error::backend(format!(
                "cpu Op::GaussianTopk: shape overflow ({rows} x {dim})"
            ))
        })?;
        let xs = &vals[x.0 as usize];
        ensure!(
            xs.len() >= total,
            "cpu Op::GaussianTopk: x holds {} elements, short of {total}",
            xs.len()
        );
        if total == 0 {
            let out = rc.zeroed(0);
            rc.set(vals, dst.0 as usize, out);
            return Ok(());
        }
        let mut out = rc.for_overwrite(total);
        self.pool().for_chunks_mut(&mut out, dim, 1, &|r, orow| {
            let xrow = &xs[r * dim..(r + 1) * dim];
            let mean = xrow.iter().copied().sum::<f32>() / dim as f32;
            let var_sum: f32 = xrow
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum();
            let std = (var_sum / (dim - 1) as f32).sqrt();
            let cutoff = mean + std * std_mul;
            for (o, &xv) in orow.iter_mut().zip(xrow) {
                *o = (xv - cutoff).max(0.0);
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_match_magnitude(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::MatchMagnitude {
            x,
            target,
            dst,
            rows,
            dim,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::MatchMagnitude` here")
        };
        let (rows, dim) = (rows as usize, dim as usize);
        ensure!(dim >= 1, "cpu Op::MatchMagnitude: dim must be >= 1");
        let total = rows.checked_mul(dim).ok_or_else(|| {
            infr_core::error::Error::backend(format!(
                "cpu Op::MatchMagnitude: shape overflow ({rows} x {dim})"
            ))
        })?;
        let xs = &vals[x.0 as usize];
        let ts = &vals[target.0 as usize];
        ensure!(
            xs.len() >= total && ts.len() >= total,
            "cpu Op::MatchMagnitude: operand buffer too small for {rows}x{dim}"
        );
        if total == 0 {
            let out = rc.zeroed(0);
            rc.set(vals, dst.0 as usize, out);
            return Ok(());
        }
        let mut out = rc.for_overwrite(total);
        self.pool().for_chunks_mut(&mut out, dim, 4, &|r, orow| {
            let xrow = &xs[r * dim..(r + 1) * dim];
            let trow = &ts[r * dim..(r + 1) * dim];
            let t_mag = trow.iter().map(|&v| v * v).sum::<f32>().sqrt();
            let x_mag = xrow.iter().map(|&v| v * v).sum::<f32>().sqrt();
            for (o, &xv) in orow.iter_mut().zip(xrow) {
                *o = (xv * t_mag) / x_mag;
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_altup_predict(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::AltupPredict {
            x,
            coefs,
            dst,
            rows,
            n_altup,
            n_embd,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::AltupPredict` here")
        };
        let (rows, na, ne) = (rows as usize, n_altup as usize, n_embd as usize);
        ensure!(
            na >= 1 && ne >= 1,
            "cpu Op::AltupPredict: n_altup ({na}) and n_embd ({ne}) must be >= 1"
        );
        let na2 = na.checked_mul(na).ok_or_else(|| {
            infr_core::error::Error::backend("cpu Op::AltupPredict: n_altup^2 overflow")
        })?;
        let stride = na.checked_mul(ne).ok_or_else(|| {
            infr_core::error::Error::backend("cpu Op::AltupPredict: stream stride overflow")
        })?;
        let need_x = rows.checked_mul(stride).ok_or_else(|| {
            infr_core::error::Error::backend("cpu Op::AltupPredict: x size overflow")
        })?;
        let need_c = rows.checked_mul(na2).ok_or_else(|| {
            infr_core::error::Error::backend("cpu Op::AltupPredict: coefs size overflow")
        })?;
        let xs = &vals[x.0 as usize];
        let cs = &vals[coefs.0 as usize];
        ensure!(
            xs.len() >= need_x && cs.len() >= need_c,
            "cpu Op::AltupPredict: operand buffer too small for {rows}x{na}x{ne}"
        );
        if need_x == 0 {
            let out = rc.zeroed(0);
            rc.set(vals, dst.0 as usize, out);
            return Ok(());
        }
        let mut out = rc.for_overwrite(need_x);
        self.pool().for_chunks_mut(&mut out, stride, 1, &|t, orow| {
            let xrow = &xs[t * stride..(t + 1) * stride];
            let crow = &cs[t * na2..(t + 1) * na2];
            for dst_s in 0..na {
                let doff = dst_s * ne;
                let coff = dst_s * na;
                for d in 0..ne {
                    let mut sum = 0.0f32;
                    for src_s in 0..na {
                        sum += xrow[src_s * ne + d] * crow[coff + src_s];
                    }
                    orow[doff + d] = sum + xrow[doff + d];
                }
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    // Broadcast multiply: the length-`n` `vec` scales every one of `rows` rows
    // (diffusion-gemma's router input scale — the multiplicative twin of `AddBias`).
    pub(super) fn op_mul_vec(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::MulVec {
            x,
            vec: vecid,
            dst,
            rows,
            n,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::MulVec` here")
        };
        op_tap::record(op_tap::TappedOp::MulVec { rows, n });
        let (rows, n) = (rows as usize, n as usize);
        let xs = &vals[x.0 as usize];
        let vv = weight(vecid)?; // vec is a bound weight, not an activation
        // Rows independent — spin-pool over rows.
        let mut out = rc.zeroed(rows * n);
        self.pool().for_chunks_mut(&mut out, n, 1, &|r, orow| {
            for (c, o) in orow.iter_mut().enumerate() {
                *o = xs[r * n + c] * vv[c];
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    // Prism's block Walsh-Hadamard transform — see the `Op::Hadamard` doc. Rows are
    // independent; each is transformed in its own output row, so `dst` may be `x` (unpermuted).
    pub(super) fn op_hadamard(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let (x, signs, dst, rows, n, block, inverse, perm) = match *op {
            Op::Hadamard {
                x,
                signs,
                dst,
                rows,
                n,
                block,
                inverse,
            } => (x, signs, dst, rows, n, block, inverse, None),
            Op::HadamardPerm {
                x,
                signs,
                dst,
                rows,
                n,
                block,
                inverse,
                hd,
                nk,
                rep,
            } => (
                x,
                signs,
                dst,
                rows,
                n,
                block,
                inverse,
                Some((hd as usize, nk as usize, rep as usize)),
            ),
            _ => unreachable!("`exec_op` sends only a hadamard op here"),
        };
        infr_core::graph::check_hadamard(g, op)
            .map_err(|e| infr_core::error::Error::backend(format!("cpu backend: {e}")))?;
        let (rows, n, block) = (rows as usize, n as usize, block as usize);
        let xs = &vals[x.0 as usize];
        let sv = weight(signs)?;
        let mut out = rc.zeroed(rows * n);
        self.pool().for_chunks_mut(&mut out, n, 1, &|r, orow| {
            if let Some((hd, nk, rep)) = perm {
                for (col, o) in orow.iter_mut().enumerate() {
                    let head = col / hd;
                    let lane = col % hd;
                    let k = head / rep;
                    let rr = head % rep;
                    *o = xs[r * n + (rr * nk + k) * hd + lane];
                }
            } else {
                orow.copy_from_slice(&xs[r * n..(r + 1) * n]);
            }
            if !inverse {
                orow.iter_mut().zip(&sv[..n]).for_each(|(o, s)| *o *= s);
            }
            orow.chunks_exact_mut(block)
                .for_each(infr_core::graph::hadamard_block);
            if inverse {
                orow.iter_mut().zip(&sv[..n]).for_each(|(o, s)| *o *= s);
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_softcap(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::Softcap { x, dst, cap, n } = *op else {
            unreachable!("`exec_op` sends only `Op::Softcap` here")
        };
        let n = n as usize;
        let xs = &vals[x.0 as usize];
        // Pure elementwise map (no cross-element dependency), so it fans out over the
        // backend's pool. Each task takes a chunk rather than one element, and runs
        // the slice `tanh` over it.
        let mut out = rc.zeroed(n);
        self.pool().for_chunks_mut(&mut out, 4096, 4, &|c, oc| {
            let base = c * 4096;
            for (i, o) in oc.iter_mut().enumerate() {
                *o = xs[base + i] / cap;
            }
            math::tanh_slice(oc);
            for o in oc.iter_mut() {
                *o *= cap;
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    // Position-dependent attention temperature — see the `Op::AttnTemp` doc.
    // `llm_graph_input_attn_temp::set_input` takes the logarithm in f64 and rounds the
    // factor to f32 once; the logarithm here is the correctly rounded f32 one (the
    // platform's is off limits, `infr_core::math`), and the rest is f64 like there.
    pub(super) fn op_attn_temp(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::AttnTemp {
            x,
            dst,
            rows,
            n,
            pos,
            floor_scale,
            scale,
            offset,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::AttnTemp` here")
        };
        op_tap::record(op_tap::TappedOp::AttnTemp { rows, pos });
        if floor_scale == 0 {
            return Err(infr_core::error::Error::backend(
                "cpu backend: Op::AttnTemp with floor_scale 0".to_string(),
            ));
        }
        let (rows, n) = (rows as usize, n as usize);
        let xs = &vals[x.0 as usize];
        let mut out = rc.zeroed(rows * n);
        self.pool().for_chunks_mut(&mut out, n, 1, &|r, orow| {
            let p = u64::from(pos) + r as u64 + u64::from(offset);
            let k = (p / u64::from(floor_scale)) as f32;
            let t = (f64::from(math::ln(k + 1.0)) * f64::from(scale) + 1.0) as f32;
            for (c, o) in orow.iter_mut().enumerate() {
                *o = xs[r * n + c] * t;
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    // Per-head position-dependent query scale (`Op::Ssmax`): `s[h] * ln(p + 1) + b[h]`.
    pub(super) fn op_ssmax(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::Ssmax {
            x,
            s,
            b,
            dst,
            rows,
            n_head,
            head_dim,
            pos,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::Ssmax` here")
        };
        let (rows, nh, hd) = (rows as usize, n_head as usize, head_dim as usize);
        let sv = weight(s)?;
        let bv = weight(b)?;
        ensure!(
            sv.len() >= nh && bv.len() >= nh,
            "cpu Op::Ssmax: s/b lengths ({}, {}) short of n_head {nh}",
            sv.len(),
            bv.len()
        );
        let total = rows
            .checked_mul(nh)
            .and_then(|rh| rh.checked_mul(hd))
            .ok_or_else(|| {
                infr_core::error::Error::backend(format!(
                    "cpu Op::Ssmax: shape overflow ({rows} x {nh} x {hd})"
                ))
            })?;
        let xs = &vals[x.0 as usize];
        ensure!(
            xs.len() >= total,
            "cpu Op::Ssmax: x holds {} elements, short of {total}",
            xs.len()
        );
        if total == 0 {
            let empty = rc.zeroed(0);
            rc.set(vals, dst.0 as usize, empty);
            return Ok(());
        }
        let mut out = rc.zeroed(total);
        self.pool().for_chunks_mut(&mut out, hd, 16, &|rh, orow| {
            let r = rh / nh;
            let h = rh % nh;
            let p = u64::from(pos) + r as u64;
            let log_p1 = math::ln((p + 1) as f32);
            let factor = sv[h] * log_p1 + bv[h];
            let base = rh * hd;
            for (i, o) in orow.iter_mut().enumerate() {
                *o = xs[base + i] * factor;
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    // LFM3 attention output gate: one sigmoid per (row, head), broadcast over the
    // head's `head_dim` lanes — see the `Op::HeadGate` doc.
    pub(super) fn op_head_gate(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::HeadGate {
            x,
            gate,
            dst,
            rows,
            n_head,
            head_dim,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::HeadGate` here")
        };
        let (nh, hd) = (n_head as usize, head_dim as usize);
        let xs = &vals[x.0 as usize];
        let gv = &vals[gate.0 as usize]; // [rows, n_head] raw logits
        let mut out = rc.zeroed(rows as usize * nh * hd);
        self.pool().for_chunks_mut(&mut out, hd, 16, &|rh, orow| {
            let g = math::sigmoid(gv[rh]);
            for (i, o) in orow.iter_mut().enumerate() {
                *o = xs[rh * hd + i] * g;
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }
}

#[cfg(test)]
#[path = "arithmetic_tests.rs"]
mod tests;
