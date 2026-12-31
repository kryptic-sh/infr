//! Experimental sparse self-conditioning soft-embedding (`Op::ExpSparseSoft`, the
//! `kernels.exp_sparse_sc` knob).
//!
//! The Metal backend runs the host reference fallback: it pulls the row logits and the decoded
//! f16 embedding table to the host and runs [`infr_core::sparse_sc::exp_sparse_sc_row`] plus the
//! weighted row sum. No MSL kernel — the knob is experimental and off by default, and the host
//! path is the reference arithmetic the CPU backend runs.

use super::*;
use infr_core::sparse_sc::exp_sparse_sc_row;

impl MetalBackend {
    pub(super) fn exp_sparse_soft(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        infr_core::graph::check_exp_sparse_soft(g, op)
            .map_err(|e| Error::Unsupported(format!("metal {e}")))?;
        let Op::ExpSparseSoft {
            x,
            table,
            dst,
            dst_dropped,
            scale,
            scale_buf,
            rows,
            vocab,
            ne,
            k,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::ExpSparseSoft` here");
        };
        let (rows, vocab, ne, k) = (rows as usize, vocab as usize, ne as usize, k as usize);
        let temp_inv = match scale_buf {
            Some(sb) => {
                self.ensure_host(r, g, sb)?;
                r.vals[sb.0 as usize][0]
            }
            None => scale,
        };
        self.ensure_host(r, g, x)?;
        let table_buf = self.weight_buf(table, CacheUse::NonLinear, g, bindings)?;
        let table_vals = Self::read_f32(&table_buf, vocab * ne);
        let logits = &r.vals[x.0 as usize][..rows * vocab];
        let mut soft_all = Vec::with_capacity(rows * ne);
        let mut dropped_all = Vec::with_capacity(rows);
        for row in 0..rows {
            let row_logits = &logits[row * vocab..(row + 1) * vocab];
            let (idx, probs, dropped) = exp_sparse_sc_row(row_logits, temp_inv, k);
            let mut soft = vec![0f32; ne];
            for (&i, &p) in idx.iter().zip(&probs) {
                let erow = &table_vals[i * ne..(i + 1) * ne];
                for (s, &e) in soft.iter_mut().zip(erow) {
                    *s += p * e;
                }
            }
            soft_all.extend_from_slice(&soft);
            dropped_all.push(dropped);
        }
        r.vals[dst.0 as usize] = soft_all;
        r.loc[dst.0 as usize] = Loc::Host;
        if let Some(d) = dst_dropped {
            r.vals[d.0 as usize] = dropped_all;
            r.loc[d.0 as usize] = Loc::Host;
        }
        Ok(())
    }
}
