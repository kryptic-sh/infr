//! Row-softmax then projection, fused (`Op::SoftmaxLinear`).
//!
//! The CPU backend is the op's reference: per row the probabilities are
//! `exp(x[r, v] * t - max[r]) / z[r]` in f32 over the full vocab, then the f16 embedding weight is
//! projected through the [`super::linear`] reference arm — the emulation's weight and activation
//! rounding, its minimum-term corrections and its sum order all apply — without materialising the
//! `[rows, vocab]` probability matrix. An emulation that declares an int8 activation arm for the
//! op is refused: the card's fused build is an f32-activation tile and this op has no int8 kernel
//! to model.

use super::linear::{LinearArgs, ResidualAdd};
use super::*;
use infr_core::precision::Part;
use rayon::prelude::*;

impl CpuBackend {
    pub(super) fn op_softmax_linear(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            dots,
            emu,
            op_idx,
            ..
        } = cx;
        infr_core::graph::check_softmax_linear(g, op)
            .map_err(|e| self.refuse(format!("cpu backend: {e}")))?;
        let Op::SoftmaxLinear {
            x,
            weight,
            max,
            z,
            dst,
            scale,
            scale_buf,
            rows,
            vocab,
            ne,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::SoftmaxLinear` here")
        };
        let (rows, vocab, ne) = (rows as usize, vocab as usize, ne as usize);
        let temp_inv = match scale_buf {
            Some(sb) => vals[sb.0 as usize][0],
            None => scale,
        };
        let dt = g.desc(weight).dtype;
        let lemu = self.linear_emu_reader(emu)(op_idx, Part::Whole)?;
        // The fused build computes an f32-activation dot: an emulation asking for a quantized
        // activation arm (an int8 kernel's lane order) has no kernel here to model, so refuse it.
        if let Some((e, phase, id, forward)) = emu
            && e.int8_arm(phase, id, forward, op_idx as u32, lemu)
                .map_err(self.min_err_mapper(op_idx))?
                .is_some()
        {
            return Err(self.refuse(format!(
                "cpu backend: emulation: op {op_idx} (SoftmaxLinear) declares an int8 activation \
                 arm, which the fused op has no kernel for"
            )));
        }
        let logits = &vals[x.0 as usize][..rows * vocab];
        let maxs = &vals[max.0 as usize][..rows];
        let zs = &vals[z.0 as usize][..rows];
        let mut probs = vec![0f32; rows * vocab];
        probs.par_chunks_mut(vocab).enumerate().for_each(|(r, pr)| {
            let (m, zr) = (maxs[r], zs[r]);
            let row = &logits[r * vocab..(r + 1) * vocab];
            for (p, &v) in pr.iter_mut().zip(row) {
                *p = infr_core::math::exp(v * temp_inv - m) / zr;
            }
        });
        let probs = match lemu
            .activations(dt, vocab, &probs)
            .map_err(self.emu_err_mapper())?
        {
            Some(p) => p,
            None => probs,
        };
        // The projection is the `Op::Linear` reference arm over the bound f16 weight, so an
        // emulation's sum order, minimum-term correction and weight rounding are the same as for a
        // `Linear` on the same weight. The row stride is the weight's bytes over its rows
        // (`numel / vocab` rows of `vocab` elements — the check admits an oversized tensor, and
        // the lowering reads rows 0..ne of the same layout), as `op_linear` derives it.
        let buf = bound(g, bindings, weight)?;
        let bytes = cpu_buf(buf).read();
        let total_rows = g.desc(weight).numel() / vocab;
        let args = LinearArgs {
            dt,
            wbytes: &bytes,
            bpr: bytes.len() / total_rows,
            xs: &probs,
            m: rows,
            in_f: vocab,
            out_f: ne,
            op_idx,
            dots,
        };
        let order = emu.map(|(e, ..)| e.sum_order());
        let reversed = order == Some(emulation::SumOrder::Reversed);
        let explicit = order.filter(|o| o.is_explicit());
        let mut out = rc.for_overwrite(rows * ne);
        self.linear_reference(
            &args,
            lemu,
            reversed,
            explicit,
            rc,
            &mut out,
            ResidualAdd::None,
        )?;
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }
}

#[cfg(test)]
#[path = "softmax_linear_tests.rs"]
mod tests;
