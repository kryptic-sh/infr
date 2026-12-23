//! The elementwise, copy and gather ops.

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

    pub(super) fn op_embed_gather(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let Op::EmbedGather {
            ids,
            table,
            dst,
            rows,
            ne,
            scale,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::EmbedGather` here")
        };
        // Dequantize the selected rows straight from the raw (mmap'd) table bytes —
        // identical math to the load-time dequant that used to build the host f32
        // table, so outputs are bit-equal to the old host-embed path.
        op_tap::record(op_tap::TappedOp::EmbedGather {
            rows,
            table: g.desc(table).dtype,
        });
        let (rows, ne) = (rows as usize, ne as usize);
        let buf = bindings.get(table).expect("cpu backend: unbound Weight");
        let bytes = cpu_buf(buf).read();
        let dt = g.desc(table).dtype;
        let total_rows = g.desc(table).numel().checked_div(ne).unwrap_or(0);
        let bpr = bytes.len().checked_div(total_rows).unwrap_or(0);
        let ids_v = vals[ids.0 as usize].clone();
        if ids_v.len() < rows {
            return Err(self.refuse(format!(
                "cpu Op::EmbedGather: ids holds {} entries, need {rows}",
                ids_v.len()
            )));
        }
        let mut out = rc.zeroed(rows * ne);
        for r in 0..rows {
            let tok = checked_row_index(ids_v[r], total_rows, "cpu Op::EmbedGather")
                .map_err(|m| self.refuse(m))?;
            let start = tok.checked_mul(bpr).ok_or_else(|| {
                self.refuse(format!(
                    "cpu Op::EmbedGather: byte offset overflow for id {tok}"
                ))
            })?;
            let end = tok
                .checked_add(1)
                .and_then(|next| next.checked_mul(bpr))
                .ok_or_else(|| {
                    self.refuse(format!(
                        "cpu Op::EmbedGather: byte range overflow for id {tok}"
                    ))
                })?;
            if end > bytes.len() {
                return Err(self.refuse(format!(
                    "cpu Op::EmbedGather: id {tok} byte range {start}..{end} exceeds \
                         table ({} bytes)",
                    bytes.len()
                )));
            }
            let row = bytes_to_f32(&bytes[start..end], dt);
            for (o, v) in out[r * ne..(r + 1) * ne].iter_mut().zip(&row) {
                *o = v * scale;
            }
        }
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_gather_i32(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let Op::GatherI32 {
            ids,
            table,
            dst,
            rows,
            ne,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::GatherI32` here")
        };
        // `ggml_get_rows` on an I32 table: values are copied, never dequantized. Both
        // `ids` and `dst` are I32 handles, which this interpreter carries as f32-widened
        // plain integers (`bytes_to_f32`'s I32 arm) — the same representation
        // `Op::MoeFfn::expert_ids` reads back.
        let (rows, ne) = (rows as usize, ne as usize);
        let buf = bindings.get(table).expect("cpu backend: unbound Weight");
        let dt = g.desc(table).dtype;
        assert_eq!(
            dt,
            DType::I32,
            "cpu Op::GatherI32: the table must be an I32 tensor"
        );
        // Widen only the ROWS asked for, straight out of the raw (mmap'd) table bytes
        // — same shape as `Op::EmbedGather` above, and for the same reason: the whole
        // table is `n_expert_used * n_vocab` entries and converting all of it per op
        // would allocate megabytes per token to read a handful of integers.
        let bytes = cpu_buf(buf).read();
        let bpr = ne.checked_mul(4).ok_or_else(|| {
            self.refuse(format!(
                "cpu Op::GatherI32: row byte stride overflow for ne={ne}"
            ))
        })?; // I32, one row of `ne`
        let total_rows = bytes.len().checked_div(bpr).unwrap_or(0);
        let ids_v = vals[ids.0 as usize].clone();
        if ids_v.len() < rows {
            return Err(self.refuse(format!(
                "cpu Op::GatherI32: ids holds {} entries, need {rows}",
                ids_v.len()
            )));
        }
        let mut out = rc.zeroed(rows * ne);
        for r in 0..rows {
            let tok = checked_row_index(ids_v[r], total_rows, "cpu Op::GatherI32")
                .map_err(|m| self.refuse(m))?;
            let start = tok.checked_mul(bpr).ok_or_else(|| {
                self.refuse(format!(
                    "cpu Op::GatherI32: byte offset overflow for id {tok}"
                ))
            })?;
            let end = tok
                .checked_add(1)
                .and_then(|next| next.checked_mul(bpr))
                .ok_or_else(|| {
                    self.refuse(format!(
                        "cpu Op::GatherI32: byte range overflow for id {tok}"
                    ))
                })?;
            if end > bytes.len() {
                return Err(self.refuse(format!(
                    "cpu Op::GatherI32: id {tok} is past the {total_rows} rows of the \
                         table"
                )));
            }
            let row = bytes_to_f32(&bytes[start..end], dt);
            out[r * ne..(r + 1) * ne].copy_from_slice(&row);
        }
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_copy(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, .. } = cx;
        let Op::Copy {
            src,
            src_off,
            dst,
            dst_off,
            n,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::Copy` here")
        };
        let (so, dof, n) = (src_off as usize, dst_off as usize, n as usize);
        if src.0 == dst.0 {
            // Aliasing copy within one tensor: a temp is required (can't borrow the
            // same Vec mutably and immutably). Clone only the read window.
            let s = vals[src.0 as usize][so..so + n].to_vec();
            vals[dst.0 as usize][dof..dof + n].copy_from_slice(&s);
        } else {
            let (s, d) = borrow_two_mut(vals, src.0 as usize, dst.0 as usize);
            d[dof..dof + n].copy_from_slice(&s[so..so + n]);
        }
        Ok(())
    }

    pub(super) fn op_copy_strided(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, .. } = cx;
        let Op::CopyStrided {
            src,
            src_off,
            src_stride,
            dst,
            dst_off,
            dst_stride,
            rows,
            n,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::CopyStrided` here")
        };
        let (so, ss, dof, ds, n) = (
            src_off as usize,
            src_stride as usize,
            dst_off as usize,
            dst_stride as usize,
            n as usize,
        );
        if src.0 == dst.0 {
            // Aliasing strided copy: clone the source rows (can't hold &s and &mut d on
            // one Vec). Rare — kept correct rather than fast.
            let s = vals[src.0 as usize].clone();
            let d = &mut vals[dst.0 as usize];
            for r in 0..rows as usize {
                d[dof + r * ds..dof + r * ds + n].copy_from_slice(&s[so + r * ss..so + r * ss + n]);
            }
        } else {
            let (s, d) = borrow_two_mut(vals, src.0 as usize, dst.0 as usize);
            for r in 0..rows as usize {
                d[dof + r * ds..dof + r * ds + n].copy_from_slice(&s[so + r * ss..so + r * ss + n]);
            }
        }
        Ok(())
    }
}
