//! `Op::Mla`: DeepSeek's Multi-head Latent Attention over one compressed K cache.

use super::*;

impl CpuBackend {
    pub(super) fn op_mla(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            dots,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::Mla {
            q,
            k_cache,
            wk_b,
            wv_b,
            dst,
            rows,
            kv_len,
            n_head,
            q_head_dim,
            kv_lora_rank,
            qk_nope_dim,
            qk_rope_dim,
            v_head_dim,
            scale,
            mask,
            pos,
            theta,
            freq_factors,
            key_bias,
            sinks,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::Mla` here")
        };
        op_tap::record(op_tap::TappedOp::Mla { rows });
        if let Some(b) = key_bias
            && let Err(e) =
                infr_core::graph::check_score_bias(g, b, rows, kv_len, "Op::Mla key_bias")
        {
            return Err(infr_core::error::Error::backend(format!(
                "cpu backend: {e}"
            )));
        }
        let (rows, kv_len, nh, qhd, kv_lora, np, qkr, vhd) = (
            rows as usize,
            kv_len as usize,
            n_head as usize,
            q_head_dim as usize,
            kv_lora_rank as usize,
            qk_nope_dim as usize,
            qk_rope_dim as usize,
            v_head_dim as usize,
        );
        let key_len = kv_lora + qkr;
        let qs = &vals[q.0 as usize];
        // K cache: one key_len-wide row per token. V = first kv_lora columns of same row.
        let kbuf = bound(g, bindings, k_cache)?;
        // `k_cache` stays locked while `weight` may read `wk_b`, `wv_b`, and optional `sinks`.
        check_relock(
            "Op::Mla",
            ("k_cache", kbuf),
            &[
                ("wk_b", bindings.get(wk_b)),
                ("wv_b", bindings.get(wv_b)),
                ("sinks", sinks.and_then(|s| bindings.get(s))),
            ],
        )
        .map_err(infr_core::error::Error::backend)?;
        let kguard = cpu_buf(kbuf).read();
        let cap_rows = g.desc(k_cache).numel() / key_len.max(1);
        let need = kv_len.min(cap_rows) * key_len;
        let ks = dequant_cache_prefix(&kguard, g.desc(k_cache).dtype, need);
        // Weights: wk_b [n_head, kv_lora, qk_nope], wv_b [n_head, kv_lora, v_head].
        let wk = weight(wk_b)?;
        let wv = weight(wv_b)?;
        let sk = sinks.map(weight).transpose()?;
        if let Some(ref sk) = sk {
            ensure!(
                sk.len() >= nh,
                "cpu Op::Mla: sinks length {} < n_head {nh}",
                sk.len()
            );
        }
        // Masking
        let (window, canvas_lo) = match mask {
            AttnMask::Causal => (0usize, None),
            AttnMask::SlidingWindow(w) => (w, None),
            AttnMask::Canvas { lo } => (0usize, Some(lo)),
        };
        let hf = qkr / 2; // rope pair count
        let mla_freqs = (theta != 0.0).then(|| self.rope_freqs(theta, qkr));
        let ff = freq_factors.map(|f| vals[f.0 as usize].clone());
        // deepseek32's top-k score mask `[rows, kv_len]` (0 on the selected keys,
        // -inf elsewhere) — indexed by KEY POSITION, not by the ring row. `None` on
        // deepseek2, which has no such mask.
        let kb = key_bias.map(|b| vals[b.0 as usize].clone());
        let mut out = rc.zeroed(rows * nh * vhd);
        self.pool()
            .for_chunks_mut(&mut out, vhd, 2, &|i, ob_slice| {
                let ti = i / nh;
                let h = i % nh;
                let abs = pos as usize + ti;
                let (lo, hi) = match canvas_lo {
                    Some(clo) => (clo, kv_len),
                    None => {
                        let lo = if window > 0 && abs + 1 > window {
                            abs + 1 - window
                        } else {
                            0
                        };
                        (lo, abs + 1)
                    }
                };
                let n_keys = hi - lo;
                // Build q_full: absorb q_nope, rope q_pe.
                let qhead_off = (ti * nh + h) * qhd;
                let q_nope = &qs[qhead_off..qhead_off + np];
                let q_pe_raw = &qs[qhead_off + np..qhead_off + qhd];
                // q_absorbed = wk_b[h]^T @ q_nope  (shape [kv_lora])
                let wk_off = h * kv_lora * np;
                let mut q_full = vec![0f32; key_len];
                for j in 0..kv_lora {
                    let mut s = 0f32;
                    for i in 0..np {
                        // wk_b[h][i][j]: element [i][j] of the per-head
                        // [qk_nope_dim, kv_lora_rank] matrix as stored in the GGUF —
                        // i is the FAST (row) dim: flat = i + j*qk_nope_dim.
                        s += wk[wk_off + i + j * np] * q_nope[i];
                    }
                    q_full[j] = s;
                }
                // Rope q_pe into q_full[kv_lora..] (skip when theta == 0.0 for unroped MLA).
                if let Some(mla_freqs) = mla_freqs.as_deref() {
                    for p in 0..hf {
                        let (i0, i1) = (2 * p, 2 * p + 1);
                        let (s, c) = math::rope_sin_cos(
                            abs as f32,
                            mla_freqs[p],
                            ff.as_ref().map(|ff| ff[p]),
                        );
                        let a = q_pe_raw[i0];
                        let b = q_pe_raw[i1];
                        q_full[kv_lora + i0] = a * c - b * s;
                        q_full[kv_lora + i1] = a * s + b * c;
                    }
                } else {
                    q_full[kv_lora..kv_lora + qkr].copy_from_slice(&q_pe_raw[..qkr]);
                }
                // SDPA: dot q_full against each cached K row, softmax, accumulate V.
                let mut sc = vec![0f32; n_keys];
                let mut mx = f32::NEG_INFINITY;
                for (jj, scj) in sc.iter_mut().enumerate() {
                    let j = lo + jj;
                    let jr = if cap_rows > 0 { j % cap_rows } else { j };
                    let krow = jr * key_len;
                    // dot(q_full, K row j), plus the optional top-k mask at key j
                    *scj = dots.dot(&q_full, &ks[krow..krow + key_len]) * scale;
                    if let Some(kb) = &kb {
                        *scj += kb[ti * kv_len + j];
                    }
                    mx = mx.max(*scj);
                }
                let sink = sk.as_ref().map(|w| w[h]);
                if let Some(sv) = sink {
                    mx = mx.max(sv);
                }
                if mx == f32::NEG_INFINITY {
                    return;
                }
                // Each score becomes its exponential once; the sum and the
                // weights read the same values.
                math::exp_sub_slice(&mut sc, mx);
                let mut l = 0f32;
                for &e in &sc {
                    l += e;
                }
                if let Some(sv) = sink {
                    l += math::exp(sv - mx);
                }
                // Accumulate: V is first kv_lora columns of K. Each key's projected
                // value row is gathered first, then added in by one `axpy`
                // (`p.mul_add(v, o)` and `v.mul_add(p, o)` are the same fused value).
                let mut vrow = vec![0f32; vhd];
                for (jj, &e) in sc.iter().enumerate() {
                    let j = lo + jj;
                    let jr = if cap_rows > 0 { j % cap_rows } else { j };
                    let p = e / l;
                    let krow = jr * key_len;
                    // attn_out[jj] += p * V[jj] where V[jj] = ks[krow..krow+kv_lora]
                    // Apply wv_b[h] to the accumulated output directly:
                    // ob_slice += p * wv_b[h] @ V[jj]
                    let wv_off = h * kv_lora * vhd;
                    for (o_idx, v) in vrow.iter_mut().enumerate() {
                        let mut vs = 0f32;
                        for a_idx in 0..kv_lora {
                            // wv_b[h][a_idx][o_idx]: element [a][o] with a the FAST
                            // (row) dim — flat = a + o*kv_lora (GGUF layout).
                            vs += wv[wv_off + a_idx + o_idx * kv_lora] * ks[krow + a_idx];
                        }
                        *v = vs;
                    }
                    dots.axpy(&mut ob_slice[..vhd], &vrow, p);
                }
            });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }
}
