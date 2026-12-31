//! Token selection.

use super::*;
use infr_core::sampling::{eb_sample_row, eb_sample_row_stats};
use rayon::prelude::*;

/// Device-side stochastic sampling reference (see `Op::Sample`): the bounded top-k core the host
/// `sample_logits` calls too ([`infr_core::sampling`]), with the uniform draw `uu` factored out.
/// `top_k == 0` is the "disable top-k" sentinel → NO truncation (`k == len`); any `top_k >= 1`
/// truncates to `min(top_k, len)`. Returns the sampled token index.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn sample_token(
    logits: &[f32],
    uu: f32,
    top_k: usize,
    temp: f32,
    top_p: f32,
    min_p: f32,
) -> u32 {
    // top_k == 0 disables truncation; otherwise cap at the vocab length, so the core never gets
    // `k == 0`.
    let k = if top_k == 0 {
        logits.len()
    } else {
        top_k.min(logits.len())
    };
    let (mut idx, mut probs) = infr_core::sampling::top_k_support(logits, k, temp, top_p);
    if min_p > 0.0 && !idx.is_empty() {
        let maxl = logits[idx[0]];
        let min_logit = (maxl + math::ln(min_p)).min(maxl);
        let kept = idx.iter().take_while(|&&i| logits[i] >= min_logit).count();
        idx.truncate(kept.max(1));
        probs.truncate(kept.max(1));
    }
    idx[infr_core::sampling::draw(&probs, uu).0] as u32
}

/// [`eb_sample_row`] over every row of the `[u.len(), n]` `logits`, rows in parallel on rayon's
/// pool: `(argmax, entropy, sampled)` per row. The CPU's `Op::EbSample` and DiffusionGemma's host
/// reduction both run it.
///
/// The working row is a per-thread buffer grown once to `n` and kept, not one made per call: a
/// denoise step calls this, and a fresh buffer the size of the vocabulary every step costs.
///
/// # Panics
/// If `u` is not empty, and `n` is 0 or `logits` is shorter than `u.len() * n`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn eb_sample_rows(logits: &[f32], n: usize, u: &[f32], temp_inv: f32) -> Vec<(u32, f32, u32)> {
    thread_local! {
        static SCRATCH: std::cell::RefCell<Vec<f32>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }
    (0..u.len())
        .into_par_iter()
        .map(|r| {
            SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
                if scratch.len() < n {
                    scratch.resize(n, 0.0);
                }
                let row = &logits[r * n..(r + 1) * n];
                eb_sample_row(row, temp_inv, u[r], &mut scratch[..n])
            })
        })
        .collect()
}

impl CpuBackend {
    pub(super) fn op_penalties(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g, bindings, vals, ..
        } = cx;
        let Op::Penalties {
            x,
            hist,
            state,
            n,
            prompt_len,
            seed_len,
            last_n,
            repeat,
            presence,
            frequency,
            pos,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::Penalties` here")
        };
        if prompt_len == 0 || pos + 1 < prompt_len {
            return Ok(());
        }
        let cursor = (seed_len + (pos - (prompt_len - 1))) as usize;
        let do_repeat = repeat != 1.0 && last_n > 0;
        let do_pf = presence != 0.0 || frequency != 0.0;
        if !do_repeat && !do_pf {
            return Ok(());
        }
        let win_lo = cursor.saturating_sub(last_n as usize);
        let seed_len_u = seed_len as usize;
        let scan_lo = if do_repeat {
            if do_pf {
                win_lo.min(seed_len_u)
            } else {
                win_lo
            }
        } else {
            seed_len_u
        };
        if scan_lo >= cursor {
            return Ok(());
        }
        let hist_buf = bound(g, bindings, hist)?;
        let hist_bytes = cpu_buf(hist_buf).read();
        let hist_u32: Vec<u32> = hist_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        ensure!(
            hist_u32.len() >= cursor,
            "cpu backend: Op::Penalties hist len {} < cursor {}",
            hist_u32.len(),
            cursor
        );
        let state_buf = bound(g, bindings, state)?;
        let mut state_bytes = cpu_buf(state_buf).owned();
        let state_chunks = state_bytes.as_chunks_mut::<4>().0;
        let vocab = n as usize;
        ensure!(
            state_chunks.len() >= vocab,
            "cpu backend: Op::Penalties state len {} < vocab {}",
            state_chunks.len(),
            vocab
        );
        // Pass 1: bit 31 = distinct-in-repeat-window, bits 0..30 = generated count.
        for (i, &t) in hist_u32[scan_lo..cursor].iter().enumerate() {
            let idx = scan_lo + i;
            let ti = t as usize;
            if ti >= vocab {
                continue;
            }
            let mut s = u32::from_le_bytes(state_chunks[ti]);
            if do_repeat && idx >= win_lo {
                s |= 0x8000_0000;
            }
            if do_pf && idx >= seed_len_u {
                s = s.wrapping_add(1);
            }
            state_chunks[ti] = s.to_le_bytes();
        }
        // Pass 2: sparse-clear `state[t]` and patch each distinct `logits[t]` once.
        let logits = &mut vals[x.0 as usize][..vocab];
        for &t in &hist_u32[scan_lo..cursor] {
            let ti = t as usize;
            if ti >= vocab {
                continue;
            }
            let s = u32::from_le_bytes(state_chunks[ti]);
            if s == 0 {
                continue;
            }
            state_chunks[ti] = 0u32.to_le_bytes();
            let l = &mut logits[ti];
            if (s & 0x8000_0000) != 0 {
                let scaled = if *l > 0.0 { *l / repeat } else { *l * repeat };
                *l = if l.is_finite() {
                    scaled.clamp(f32::MIN, f32::MAX)
                } else {
                    scaled
                };
            }
            let g_cnt = s & 0x7FFF_FFFF;
            if g_cnt > 0 {
                let shifted = *l - (presence + frequency * g_cnt as f32);
                *l = if l.is_finite() {
                    shifted.clamp(f32::MIN, f32::MAX)
                } else {
                    shifted
                };
            }
        }
        Ok(())
    }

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
            min_p,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::Sample` here")
        };
        // Device-side stochastic sampling — see `sample_token` (top_k == 0 = no
        // truncation; the uniform draw is factored out into the 1-float `u` input).
        let logits = &vals[x.0 as usize][..n as usize];
        let uu = vals[u.0 as usize][0];
        let tok = sample_token(logits, uu, top_k as usize, temp, top_p, min_p);
        rc.set(vals, dst.0 as usize, vec![f32::from_bits(tok)]);
        Ok(())
    }

    pub(super) fn op_eb_sample(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { g, vals, rc, .. } = cx;
        infr_core::graph::check_eb_sample(g, op)
            .map_err(|e| self.refuse(format!("cpu backend: {e}")))?;
        let Op::EbSample {
            x,
            draws,
            dst_argmax,
            dst_entropy,
            dst_sampled,
            dst_max,
            dst_z,
            rows,
            n,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::EbSample` here")
        };
        let (rows, n) = (rows as usize, n as usize);
        let logits = &vals[x.0 as usize];
        let draws = &vals[draws.0 as usize];
        let temp_inv = draws[rows];
        let per_row = eb_sample_rows(logits, n, &draws[..rows], temp_inv);
        let argmax = per_row.iter().map(|r| f32::from_bits(r.0)).collect();
        let entropy = per_row.iter().map(|r| r.1).collect();
        let sampled = per_row.iter().map(|r| f32::from_bits(r.2)).collect();
        // The reference's `m` and `Z` from the same helper `eb_sample_row` uses, computed while
        // `logits` is borrowed.
        let stats = (dst_max.is_some() || dst_z.is_some()).then(|| {
            let mut scratch = vec![0f32; n];
            let mut maxs = Vec::with_capacity(rows);
            let mut zs = Vec::with_capacity(rows);
            for r in 0..rows {
                let row = &logits[r * n..(r + 1) * n];
                let (_, m, z_sum) = eb_sample_row_stats(row, temp_inv, &mut scratch);
                maxs.push(m);
                zs.push(z_sum);
            }
            (maxs, zs)
        });
        rc.set(vals, dst_argmax.0 as usize, argmax);
        rc.set(vals, dst_entropy.0 as usize, entropy);
        rc.set(vals, dst_sampled.0 as usize, sampled);
        if let Some((maxs, zs)) = stats {
            if let Some(dst) = dst_max {
                rc.set(vals, dst.0 as usize, maxs);
            }
            if let Some(dst) = dst_z {
                rc.set(vals, dst.0 as usize, zs);
            }
        }
        Ok(())
    }

    pub(super) fn op_argmax(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::Argmax { x, dst, n, rows } = *op else {
            unreachable!("`exec_op` sends only `Op::Argmax` here")
        };
        // Greedy device-side sampling: strict `>` keeps the lowest index on ties — identical to the
        // host sampler's argmax (per row). Each id is stored as a u32 bit-pattern in the f32 slot
        // (the graph's only tensor dtype). rows == 1 is the decode loop; rows > 1 is the MTP verify
        // accept.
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
