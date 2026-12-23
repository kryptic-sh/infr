//! The ops that compute their output from their inputs by arithmetic: the gated activations,
//! adds, scales, multiplies, the Hadamard transform, the softcap, attention's temperature and its
//! per-head gate.

use super::*;

impl CpuBackend {
    pub(super) fn op_gated_act(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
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
        assert!(
            swiglu_clamp.is_none() || !matches!(act, Activation::Sigmoid),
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
        let mut out = rc.for_overwrite(rows * nff);
        self.pool().for_chunks_mut(&mut out, nff, 1, &|r, orow| {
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
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_gated_act_fused(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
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
        assert!(
            swiglu_clamp.is_none() || !matches!(act, Activation::Sigmoid),
            "cpu Op::GatedActFused: swiglu_clamp is defined for the gated SiLU/GELU \
                 forms only (llama.cpp clamps in its LLM_FFN_SILU arm); got {act:?}"
        );
        // Combined [rows, 2*nff] gate|up buffer: gate half first, up half second. Rows
        // are independent — spin-pool over rows, bit-identical to the serial version.
        let (rows, nff) = (rows as usize, nff as usize);
        let gus = &vals[gu.0 as usize];
        let mut out = rc.for_overwrite(rows * nff);
        self.pool().for_chunks_mut(&mut out, nff, 1, &|r, orow| {
            let gb = r * 2 * nff;
            gated_act_row(
                act,
                swiglu_clamp,
                &mut orow[..nff],
                |i| gus[gb + i],
                |i| gus[gb + nff + i],
            );
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_add(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::Add { a, b, dst, n } = *op else {
            unreachable!("`exec_op` sends only `Op::Add` here")
        };
        let n = n as usize;
        // Elementwise with no cross-element dependency — chunked spin-pool, bit-
        // identical. (The oldest form CLONED the whole `a` vector, then added serially:
        // a ~0.7 MB memcpy + a one-thread loop per Add while 31 threads slept.)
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
        let bv = weight(bias); // bias is a bound weight, not an activation
                               // Rows independent — spin-pool over rows, bit-identical (no whole-input clone).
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
        // Elementwise — chunked spin-pool, bit-identical (no whole-input clone).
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
        let vv = weight(vecid); // vec is a bound weight, not an activation
                                // Rows independent — spin-pool over rows, bit-identical (no whole-input clone).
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
    // independent; each is transformed in its own output row, so `dst` may be `x`.
    pub(super) fn op_hadamard(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::Hadamard {
            x,
            signs,
            dst,
            rows,
            n,
            block,
            inverse,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::Hadamard` here")
        };
        infr_core::graph::check_hadamard(g, op)
            .map_err(|e| infr_core::error::Error::backend(format!("cpu backend: {e}")))?;
        let (rows, n, block) = (rows as usize, n as usize, block as usize);
        let xs = &vals[x.0 as usize];
        let sv = weight(signs);
        let mut out = rc.zeroed(rows * n);
        self.pool().for_chunks_mut(&mut out, n, 1, &|r, orow| {
            orow.copy_from_slice(&xs[r * n..(r + 1) * n]);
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
        // Pure elementwise map (no cross-element dependency) — safe to fan out over
        // rayon with ZERO numeric change. At the lm_head's shape (256 rows × 262144
        // vocab = ~67M `tanh` calls) this was the single most expensive scalar loop in
        // the interpreter outside `Op::Linear`/`Op::MoeFfn`.
        // Chunked (not per-element zip — 67M one-element items is pure plumbing).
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
