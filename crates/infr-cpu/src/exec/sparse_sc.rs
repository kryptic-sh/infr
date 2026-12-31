//! Experimental sparse self-conditioning soft-embedding (`Op::ExpSparseSoft`).
//!
//! The CPU backend is the op's reference: per row [`infr_core::sparse_sc::exp_sparse_sc_row`]
//! gives the kept top-`k` indices, their probabilities and the dropped mass, then the embedding
//! rows are summed in rank order.

use super::*;
use infr_core::sparse_sc::exp_sparse_sc_row;
use rayon::prelude::*;

impl CpuBackend {
    pub(super) fn op_exp_sparse_soft(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        infr_core::graph::check_exp_sparse_soft(g, op)
            .map_err(|e| self.refuse(format!("cpu backend: {e}")))?;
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
            unreachable!("`exec_op` sends only `Op::ExpSparseSoft` here")
        };
        let (rows, vocab, ne, k) = (rows as usize, vocab as usize, ne as usize, k as usize);
        let temp_inv = match scale_buf {
            Some(sb) => vals[sb.0 as usize][0],
            None => scale,
        };
        let logits = &vals[x.0 as usize][..rows * vocab];
        // The f16 table decoded to f32 (the weight reader's cached decode).
        let table_vals = self.weight_reader(g, bindings)(table)?;
        let table = &table_vals[..vocab * ne];
        let per_row: Vec<(Vec<f32>, f32)> = (0..rows)
            .into_par_iter()
            .map(|r| {
                let row = &logits[r * vocab..(r + 1) * vocab];
                let (idx, probs, dropped) = exp_sparse_sc_row(row, temp_inv, k);
                let mut soft = vec![0f32; ne];
                for (&i, &p) in idx.iter().zip(&probs) {
                    let erow = &table[i * ne..(i + 1) * ne];
                    for (s, &e) in soft.iter_mut().zip(erow) {
                        *s += p * e;
                    }
                }
                (soft, dropped)
            })
            .collect();
        let mut soft_all = Vec::with_capacity(rows * ne);
        let mut dropped_all = Vec::with_capacity(rows);
        for (soft, dropped) in per_row {
            soft_all.extend_from_slice(&soft);
            dropped_all.push(dropped);
        }
        rc.set(vals, dst.0 as usize, soft_all);
        if let Some(d) = dst_dropped {
            rc.set(vals, d.0 as usize, dropped_all);
        }
        Ok(())
    }
}
