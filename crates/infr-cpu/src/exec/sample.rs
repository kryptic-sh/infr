//! Token selection.

use super::*;

/// Device-side stochastic sampling reference (see `Op::Sample`): the bounded top-k core the host
/// `sample_logits` calls too ([`infr_core::sampling`]), with the uniform draw `uu` factored out.
/// `top_k == 0` is the "disable top-k" sentinel → NO truncation (`k == len`); any `top_k >= 1`
/// truncates to `min(top_k, len)`. Returns the sampled token index.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn sample_token(logits: &[f32], uu: f32, top_k: usize, temp: f32, top_p: f32) -> u32 {
    // top_k == 0 disables truncation; otherwise cap at the vocab length, so the core never gets
    // `k == 0`.
    let k = if top_k == 0 {
        logits.len()
    } else {
        top_k.min(logits.len())
    };
    let (idx, probs) = infr_core::sampling::top_k_support(logits, k, temp, top_p);
    idx[infr_core::sampling::draw(&probs, uu).0] as u32
}

impl CpuBackend {
    pub(super) fn op_sample(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::Sample {
            x,
            u,
            dst,
            n,
            top_k,
            temp,
            top_p,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::Sample` here")
        };
        // Device-side stochastic sampling — see `sample_token` (top_k == 0 = no
        // truncation; the uniform draw is factored out into the 1-float `u` input).
        let logits = &vals[x.0 as usize][..n as usize];
        let uu = vals[u.0 as usize][0];
        let tok = sample_token(logits, uu, top_k as usize, temp, top_p);
        rc.set(vals, dst.0 as usize, vec![f32::from_bits(tok)]);
        Ok(())
    }

    pub(super) fn op_argmax(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::Argmax { x, dst, n, rows } = *op else {
            unreachable!("`exec_op` sends only `Op::Argmax` here")
        };
        // Greedy device-side sampling: strict `>` keeps the lowest index on ties —
        // identical to the host sampler's argmax (per row). Each id is stored as a
        // u32 bit-pattern in the f32 slot (the graph's only tensor dtype). rows == 1
        // is the decode loop; rows > 1 is the MTP verify accept (issue #31).
        let n = n as usize;
        let mut out = Vec::with_capacity(rows as usize);
        for r in 0..rows as usize {
            let xs = &vals[x.0 as usize][r * n..(r + 1) * n];
            let mut best = f32::NEG_INFINITY;
            let mut bi = 0u32;
            for (i, &v) in xs.iter().enumerate() {
                if v > best {
                    best = v;
                    bi = i as u32;
                }
            }
            out.push(f32::from_bits(bi));
        }
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_argmax_prob(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::ArgmaxProb {
            x,
            dst_id,
            dst_prob,
            n,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::ArgmaxProb` here")
        };
        // Exact reference: this MUST match `infr_llama::mtp::top1_softmax` bit-for-bit
        // (same strict-`>` argmax scan, then the SAME left-to-right `sum_j
        // exp(x[j]-max)` accumulation order) — the CPU backend is the golden oracle the
        // GPU two-stage reduction is checked against (`mtp_head_cpu_vulkan_parity`).
        let n = n as usize;
        let xs = &vals[x.0 as usize][0..n];
        let mut best = f32::NEG_INFINITY;
        let mut bi = 0u32;
        for (i, &v) in xs.iter().enumerate() {
            if v > best {
                best = v;
                bi = i as u32;
            }
        }
        let mut e = xs.to_vec();
        math::exp_sub_slice(&mut e, best);
        let z: f32 = e.iter().sum();
        rc.set(vals, dst_id.0 as usize, vec![f32::from_bits(bi)]);
        rc.set(vals, dst_prob.0 as usize, vec![1.0 / z]);
        Ok(())
    }
}

#[cfg(test)]
#[path = "sample_tests.rs"]
mod tests;
