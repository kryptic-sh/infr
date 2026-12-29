//! The ops that move rows and values into a destination: the row gathers (`Op::EmbedGather`
//! dequantizing and scaling what it reads) and the copies.

use super::*;

impl CpuBackend {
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
        // Dequantize only the selected rows, straight from the raw (mmap'd) table
        // bytes: no f32 copy of the whole table is built.
        op_tap::record(op_tap::TappedOp::EmbedGather {
            rows,
            table: g.desc(table).dtype,
        });
        let (rows, ne) = (rows as usize, ne as usize);
        let buf = bound(g, bindings, table)?;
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
        let buf = bound(g, bindings, table)?;
        let dt = g.desc(table).dtype;
        ensure!(
            dt == DType::I32,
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

    pub(super) fn op_gather_rows(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { g, vals, .. } = cx;
        let Op::GatherRows {
            src,
            idx,
            dst,
            rows,
            idx_off,
            src_stride,
            src_col,
            n,
            group,
            dst_group_stride,
            dst_row_off,
            fill,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::GatherRows` here")
        };
        let n_src = infr_core::graph::check_gather_rows(g, op)
            .map_err(|e| infr_core::error::Error::backend(format!("cpu {e}")))?;
        let (rows, idx_off, ss, sc, n) = (
            rows as usize,
            idx_off as usize,
            src_stride as usize,
            src_col as usize,
            n as usize,
        );
        let (group, dgs, dro) = (
            group as usize,
            dst_group_stride as usize,
            dst_row_off as usize,
        );
        // Validate every index before mutating `dst`: finite negative values are the
        // fill sentinel, while non-finite (`NaN`/`±inf`), fractional, or out-of-range
        // non-negative values are rejected cleanly instead of clamping to `0`.
        for r in 0..rows {
            let raw = vals[idx.0 as usize][idx_off + r];
            if !raw.is_finite() {
                return Err(self.refuse(format!(
                    "cpu Op::GatherRows: non-finite index {raw} at entry {}",
                    idx_off + r
                )));
            }
            if raw >= 0.0 {
                checked_row_index(raw, n_src, "cpu Op::GatherRows").map_err(|m| self.refuse(m))?;
            }
        }
        // `idx` is an I32 handle, carried here as f32-widened integers. The dtype
        // check makes it a third tensor, so it is set aside while `src` and `dst` are
        // borrowed and put back after.
        let ids = std::mem::take(&mut vals[idx.0 as usize]);
        let (s, d) = borrow_two_mut(vals, src.0 as usize, dst.0 as usize);
        for r in 0..rows {
            let i = ids[idx_off + r];
            let row = (r / group) * dgs + dro + r % group;
            let out = &mut d[row * n..(row + 1) * n];
            if i < 0.0 {
                out.fill(fill);
            } else {
                let i = i as usize;
                out.copy_from_slice(&s[i * ss + sc..i * ss + sc + n]);
            }
        }
        vals[idx.0 as usize] = ids;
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
        let ExecCtx { g, vals, .. } = cx;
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
        let (so, ss, dof, ds, rows, n) = (
            src_off as usize,
            src_stride as usize,
            dst_off as usize,
            dst_stride as usize,
            rows as usize,
            n as usize,
        );
        if rows == 0 || n == 0 {
            return Ok(());
        }
        // Prior layers may shrink a shared scratch buffer via `rc.set` (e.g. `Op::RmsNorm` on a
        // smaller per-layer MLA rank); grow it back up to its declared capacity before writing.
        let dst_need = dof + (rows - 1) * ds + n;
        if vals[dst.0 as usize].len() < dst_need && dst_need <= g.desc(dst).numel() {
            vals[dst.0 as usize].resize(dst_need, 0.0);
        }
        if src.0 == dst.0 {
            // Aliasing strided copy: can't hold &s and &mut d on one Vec, so clone the
            // whole tensor and read the rows from the clone. Rare — kept correct rather
            // than fast.
            let s = vals[src.0 as usize].clone();
            let d = &mut vals[dst.0 as usize];
            for r in 0..rows {
                d[dof + r * ds..dof + r * ds + n].copy_from_slice(&s[so + r * ss..so + r * ss + n]);
            }
        } else {
            let (s, d) = borrow_two_mut(vals, src.0 as usize, dst.0 as usize);
            for r in 0..rows {
                d[dof + r * ds..dof + r * ds + n].copy_from_slice(&s[so + r * ss..so + r * ss + n]);
            }
        }
        Ok(())
    }
}
