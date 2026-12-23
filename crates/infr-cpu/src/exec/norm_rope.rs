//! The norms, softmax, RoPE and the hyper-connection mixes.

use super::*;

/// Refuse a stream count the fixed-size per-token scratch every backend uses cannot hold. See
/// `infr_core::graph::HYPER_CONNECT_MAX_MULT`; `what` names the op in the message.
fn hyper_check_hc(hc: usize, what: &str) -> Result<()> {
    let max = infr_core::graph::HYPER_CONNECT_MAX_MULT as usize;
    ensure!(
        hc >= 1 && hc <= max,
        "{what}: hc_mult {hc} outside the supported 1..={max} (every shipped DeepSeek V4 config \
         uses 4; the GPU kernels hold a token's whole hc*hc mixing matrix in a fixed-size array)"
    );
    Ok(())
}

/// One token's Sinkhorn normalisation for `Op::HyperConnectMix`: in place over the `hc*hc` logit
/// matrix `m`, laid out `dst + hc*src` so `dst` is the fast axis (ggml's `[dst_hc, src_hc]`).
///
/// Transcribed from `deepseek4.cpp`'s `build_hc_sinkhorn`: softmax over `dst`, `+ eps` on every
/// element, then ONE normalisation over `src` followed by `n_iter - 1` (over-`dst`, over-`src`)
/// rounds. The asymmetry is the reference's (its loop starts at `i = 1`), and the `+ eps` on each
/// sum before it divides is the second and third of the three eps sites — see
/// `Op::HyperConnectMix`'s doc. Both reductions run their axis ASCENDING, `ggml_sum_rows`' order.
///
/// Named for the axis each normalisation REDUCES over, which is the opposite of what llama.cpp's
/// `norm_cols`/`norm_rows` lambdas are called there.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn hyper_sinkhorn(m: &mut [f32], hc: usize, eps: f32, n_iter: u32) {
    // Softmax over dst — a contiguous run of `hc` per src column — then the post-softmax eps.
    for src in 0..hc {
        let col = &mut m[src * hc..][..hc];
        let mx = col.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0f32;
        math::exp_sub_slice(col, mx);
        for v in col.iter() {
            sum += *v;
        }
        for v in col.iter_mut() {
            *v = *v / sum + eps;
        }
    }
    // Divide each dst row by its sum over src.
    let norm_src = |m: &mut [f32]| {
        for dst in 0..hc {
            let mut s = 0f32;
            for src in 0..hc {
                s += m[dst + hc * src];
            }
            let d = s + eps;
            for src in 0..hc {
                m[dst + hc * src] /= d;
            }
        }
    };
    // Divide each src column by its sum over dst.
    let norm_dst = |m: &mut [f32]| {
        for src in 0..hc {
            let col = &mut m[src * hc..][..hc];
            let d = col.iter().sum::<f32>() + eps;
            for v in col.iter_mut() {
                *v /= d;
            }
        }
    };
    norm_src(m);
    for _ in 1..n_iter {
        norm_dst(m);
        norm_src(m);
    }
}

impl CpuBackend {
    pub(super) fn op_rms_norm(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::RmsNorm {
            x,
            weight: w,
            dst,
            rows,
            dim,
            eps,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::RmsNorm` here")
        };
        let (rows, dim) = (rows as usize, dim as usize);
        let xs = &vals[x.0 as usize];
        let ws = weight(w);
        // Rows are independent (no cross-row reduction) — spin-pool over rows, same
        // per-row math and order as before (bit-identical, just distributed).
        let mut out = rc.for_overwrite(rows * dim);
        self.pool().for_chunks_mut(&mut out, dim, 4, &|r, orow| {
            let xrow = &xs[r * dim..r * dim + dim];
            let ss: f32 = (0..dim).map(|i| xrow[i] * xrow[i]).sum::<f32>() / dim as f32;
            let s = 1.0 / (ss + eps).sqrt();
            for i in 0..dim {
                orow[i] = xrow[i] * s * ws[i];
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_rms_norm_add(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            op_idx,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::RmsNormAdd {
            x,
            weight: w,
            dst,
            rows,
            dim,
            eps,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::RmsNormAdd` here")
        };
        let (rows, dim) = (rows as usize, dim as usize);
        let n = rows.checked_mul(dim).ok_or_else(|| {
            self.refuse(format!(
                "cpu backend: op {op_idx}: RmsNormAdd rows ({rows}) * dim ({dim}) overflows"
            ))
        })?;
        let xs = &vals[x.0 as usize];
        let ws = weight(w);
        let mut dst_vals = rc.copy_of(&vals[dst.0 as usize]);
        if n > 0 {
            if xs.len() < n {
                return Err(self.refuse(format!(
                    "cpu backend: op {op_idx}: RmsNormAdd x has {} elements, need {n}",
                    xs.len()
                )));
            }
            if ws.len() < dim {
                return Err(self.refuse(format!(
                    "cpu backend: op {op_idx}: RmsNormAdd weight has {} elements, need {dim}",
                    ws.len()
                )));
            }
            if dst_vals.len() < n {
                return Err(self.refuse(format!(
                    "cpu backend: op {op_idx}: RmsNormAdd dst has {} elements, need {n}",
                    dst_vals.len()
                )));
            }
            self.pool()
                .for_chunks_mut(&mut dst_vals[..n], dim, 4, &|r, drow| {
                    let xrow = &xs[r * dim..r * dim + dim];
                    let ss: f32 = (0..dim).map(|i| xrow[i] * xrow[i]).sum::<f32>() / dim as f32;
                    let s = 1.0 / (ss + eps).sqrt();
                    for i in 0..dim {
                        drow[i] += xrow[i] * s * ws[i];
                    }
                });
        }
        rc.set(vals, dst.0 as usize, dst_vals);
        Ok(())
    }

    pub(super) fn op_layer_norm(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::LayerNorm {
            x,
            weight: w,
            bias,
            dst,
            rows,
            dim,
            eps,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::LayerNorm` here")
        };
        let (rows, dim) = (rows as usize, dim as usize);
        let xs = &vals[x.0 as usize];
        let ws = weight(w);
        let bs = weight(bias);
        // Mean-centred norm (ggml_norm): biased variance, eps inside the sqrt, then
        // `* weight + bias`. Rows are independent — spin-pool over rows like RmsNorm.
        let mut out = rc.for_overwrite(rows * dim);
        self.pool().for_chunks_mut(&mut out, dim, 4, &|r, orow| {
            let xrow = &xs[r * dim..r * dim + dim];
            let mean = xrow.iter().sum::<f32>() / dim as f32;
            let var = xrow.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
            let s = 1.0 / (var + eps).sqrt();
            for i in 0..dim {
                orow[i] = (xrow[i] - mean) * s * ws[i] + bs[i];
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_softmax(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::Softmax {
            x,
            dst,
            rows,
            dim,
            scale,
            scale_buf,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::Softmax` here")
        };
        let (rows, dim) = (rows as usize, dim as usize);
        // Perf (DiffusionGemma denoise, Vulkan) — see `Op::Softmax::scale_buf`'s doc.
        // CPU never builds a graph with this set (the CPU denoise path keeps its host
        // self-conditioning), but implements it generically rather than panicking.
        let scale = match scale_buf {
            Some(sb) => vals[sb.0 as usize][0],
            None => scale,
        };
        let xs = &vals[x.0 as usize];
        let mut out = rc.zeroed(rows * dim);
        self.pool().for_chunks_mut(&mut out, dim, 1, &|r, o| {
            let row = &xs[r * dim..r * dim + dim];
            let mx = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v * scale));
            for (dst_v, &v) in o.iter_mut().zip(row) {
                *dst_v = v * scale - mx;
            }
            math::exp_slice(o);
            let mut denom = 0f32;
            for &e in o.iter() {
                denom += e;
            }
            let inv = 1.0 / denom;
            for dst_v in o.iter_mut() {
                *dst_v *= inv;
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_qk_norm(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::QkNorm {
            x,
            weight: w,
            dst,
            rows,
            n_head,
            head_dim,
            eps,
            x_stride,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::QkNorm` here")
        };
        // Strided reads (qwen35's q+g interleave) are wired only into QkNormRope, and
        // no emitter strides this op; refuse rather than read the rows as packed.
        ensure!(x_stride == 0, "QkNorm: strided x is not supported");
        let (rows, nh, hd) = (rows as usize, n_head as usize, head_dim as usize);
        let xs = &vals[x.0 as usize];
        // `None` = V4's weightless Q norm (bare `ggml_rms_norm` per head): the scale is
        // the only factor. The reduction is identical either way.
        let ws = w.map(weight);
        let mut out = rc.zeroed(rows * nh * hd);
        for r in 0..rows {
            for h in 0..nh {
                let b = (r * nh + h) * hd;
                let ss: f32 = (0..hd).map(|i| xs[b + i] * xs[b + i]).sum::<f32>() / hd as f32;
                let s = 1.0 / (ss + eps).sqrt();
                match &ws {
                    Some(ws) => {
                        for i in 0..hd {
                            out[b + i] = xs[b + i] * s * ws[i];
                        }
                    }
                    None => {
                        for i in 0..hd {
                            out[b + i] = xs[b + i] * s;
                        }
                    }
                }
            }
        }
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    // Fused per-head RMSNorm + SiLU gate multiply (qwen35 DeltaNet z-gate). Reduction
    // structure is IDENTICAL to the `QkNorm` arm above (bit-stable normalization); the
    // gate multiply is the extra elementwise step `GatedAct(Silu)` would otherwise do
    // as a second op.
    pub(super) fn op_gated_rms_norm(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::GatedRmsNorm {
            x,
            weight: w,
            gate,
            dst,
            rows,
            n_head,
            head_dim,
            eps,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::GatedRmsNorm` here")
        };
        let (rows, nh, hd) = (rows as usize, n_head as usize, head_dim as usize);
        let xs = &vals[x.0 as usize];
        let zs = &vals[gate.0 as usize];
        let ws = weight(w);
        let mut out = rc.zeroed(rows * nh * hd);
        let mut silu = vec![0f32; hd];
        for r in 0..rows {
            for h in 0..nh {
                let b = (r * nh + h) * hd;
                let ss: f32 = (0..hd).map(|i| xs[b + i] * xs[b + i]).sum::<f32>() / hd as f32;
                let s = 1.0 / (ss + eps).sqrt();
                silu.copy_from_slice(&zs[b..b + hd]);
                math::silu_slice(&mut silu);
                for i in 0..hd {
                    let normed = xs[b + i] * s * ws[i];
                    out[b + i] = normed * silu[i];
                }
            }
        }
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_rope(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::Rope {
            x,
            positions,
            dst,
            rows,
            n_head,
            head_dim,
            rope_dim,
            theta,
            freq_factors,
            neox,
            backward,
            x_stride,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::Rope` here")
        };
        // As for QkNorm: only QkNormRope reads strided rows.
        ensure!(x_stride == 0, "Rope: strided x is not supported");
        let (rows, nh, hd, rd) = (
            rows as usize,
            n_head as usize,
            head_dim as usize,
            rope_dim as usize,
        );
        // Borrow the inputs (no clone) — `out` is the single owned copy we mutate and
        // then move into `vals[dst]`; the borrows end before that write (NLL). If
        // dst == x this still holds: `out` is an independent Vec.
        let xs = &vals[x.0 as usize];
        let pos = &vals[positions.0 as usize];
        let ff = freq_factors.map(|f| &vals[f.0 as usize]);
        let mut out = rc.copy_of(xs); // dims beyond rope_dim pass through unchanged
                                      // Pair p's two elements: INTERLEAVED (2p, 2p+1) for llama.cpp's ROPE_TYPE_NORM
                                      // (the llama family, DeepSeek's q_pe/k_pe), SPLIT-HALF (p, p + rope_dim/2) for
                                      // NEOX (deepseek32's lightning indexer). Angles and pass-through tail are the
                                      // same either way — see `Op::Rope::neox`, and QkNormRope for the same pairing
                                      // applied unconditionally.
        let hf = rd / 2;
        // `ggml_rope_ext_back` is this rotation with `sin` negated and `cos`
        // untouched (`sin_sign` in ggml_compute_forward_rope_flt) — the transpose,
        // which is the inverse because nothing scales the magnitude here. See
        // `Op::Rope::backward`.
        let sin_sign = if backward { -1.0 } else { 1.0 };
        // Parallel over rows. A pair's frequency depends only on the op's shape, so
        // it is computed once per op; its angle depends on the row's position and the
        // pair index, never the head, so each row computes its (sin, cos) table once
        // and every head reuses it — the same values the per-head form computed.
        let freqs = self.rope_freqs(theta, rd);
        self.pool()
            .for_chunks_mut(&mut out[..rows * nh * hd], nh * hd, 1, &|r, orow| {
                let p0 = pos[r];
                let sc: Vec<(f32, f32)> = (0..hf)
                    .map(|p| {
                        let (s, c) = math::rope_sin_cos(p0, freqs[p], ff.map(|ff| ff[p]));
                        (s * sin_sign, c)
                    })
                    .collect();
                let xr = &xs[r * nh * hd..(r + 1) * nh * hd];
                for h in 0..nh {
                    let b = h * hd;
                    for (p, &(s, c)) in sc.iter().enumerate() {
                        let (i0, i1) = if neox {
                            (p, p + hf)
                        } else {
                            (2 * p, 2 * p + 1)
                        };
                        let a = xr[b + i0];
                        let bb = xr[b + i1];
                        orow[b + i0] = a * c - bb * s;
                        orow[b + i1] = a * s + bb * c;
                    }
                }
            });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_qk_norm_rope(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::QkNormRope {
            x,
            weight: w,
            positions,
            dst,
            rows,
            n_head,
            head_dim,
            rope_dim,
            theta,
            eps,
            freq_factors,
            x_stride,
            ..
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::QkNormRope` here")
        };
        let (rows, nh, hd, rd) = (
            rows as usize,
            n_head as usize,
            head_dim as usize,
            rope_dim as usize,
        );
        let raw = &vals[x.0 as usize];
        let x_stride = x_stride as usize;
        // If input is interleaved (stride > 0), extract packed query data per row.
        let xs: std::borrow::Cow<[f32]> = if x_stride > 0 {
            let mut packed = vec![0f32; rows * nh * hd];
            for r in 0..rows {
                let row_base = r * x_stride;
                for h in 0..nh {
                    let src = row_base + h * 2 * hd; // head h query starts here
                    let dst = (r * nh + h) * hd;
                    packed[dst..dst + hd].copy_from_slice(&raw[src..src + hd]);
                }
            }
            packed.into()
        } else {
            raw.as_slice().into()
        };
        let xs = &xs;
        let ws = weight(w);
        let pos = &vals[positions.0 as usize];
        let ff = freq_factors.map(|f| &vals[f.0 as usize]);
        let mut out = rc.for_overwrite(rows * nh * hd);
        let hf = rd / 2;
        // Parallel over the m rows. The frequencies depend only on the op's shape
        // (computed once per op); within a row the RoPE angles depend only on the
        // position (not the head), so precompute (cos,sin) per rope index ONCE per row
        // and reuse across all heads — the sin/cos were the bulk and were redone nh×.
        let freqs = self.rope_freqs(theta, rd);
        self.pool()
            .for_chunks_mut(&mut out, nh * hd, 1, &|r, orow| {
                let p0 = pos[r];
                let cs: Vec<(f32, f32)> = (0..hf)
                    .map(|p| {
                        let (s, c) = math::rope_sin_cos(p0, freqs[p], ff.map(|ff| ff[p]));
                        (c, s)
                    })
                    .collect();
                let xr = &xs[r * nh * hd..r * nh * hd + nh * hd];
                for h in 0..nh {
                    let b = h * hd;
                    let ss: f32 = (0..hd).map(|i| xr[b + i] * xr[b + i]).sum::<f32>() / hd as f32;
                    let s = 1.0 / (ss + eps).sqrt();
                    for i in 0..hd {
                        orow[b + i] = xr[b + i] * s * ws[i];
                    }
                    #[expect(
                        clippy::needless_range_loop,
                        reason = "`p` also picks the second element of the rotated pair, `p + hf`"
                    )]
                    for p in 0..hf {
                        let (i0, i1) = (p, p + hf);
                        let (c, sn) = cs[p];
                        let a = orow[b + i0];
                        let bb = orow[b + i1];
                        orow[b + i0] = a * c - bb * sn;
                        orow[b + i1] = a * sn + bb * c;
                    }
                }
            });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_hyper_connect_mix(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::HyperConnectMix {
            mixes,
            scale,
            base,
            pre,
            gates,
            rows,
            hc,
            eps,
            n_iter,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::HyperConnectMix` here")
        };
        let (rows, hc) = (rows as usize, hc as usize);
        hyper_check_hc(hc, "cpu Op::HyperConnectMix")?;
        ensure!(
            n_iter >= 1,
            "cpu Op::HyperConnectMix: n_iter {n_iter} — Sinkhorn runs at least one \
                 normalisation over src"
        );
        let mx = &vals[mixes.0 as usize];
        let sc = weight(scale);
        let bs = weight(base);
        // The head form's `mixes` is the `pre` chunk alone (its `output_hc_fn` is
        // `{hc_dim, hc}`) — see `Op::HyperConnectMix`'s doc.
        let (mix_dim, n_scale) = if gates.is_some() {
            ((2 + hc) * hc, 3)
        } else {
            (hc, 1)
        };
        assert!(
            mx.len() >= rows * mix_dim && sc.len() >= n_scale && bs.len() >= mix_dim,
            "cpu Op::HyperConnectMix: mixes {} / scale {} / base {} too small for rows \
                 {rows}, hc {hc} (needs {}, {n_scale}, {mix_dim})",
            mx.len(),
            sc.len(),
            bs.len(),
            rows * mix_dim,
        );
        let mut pre_out = vec![0f32; rows * hc];
        for (t, p) in pre_out.chunks_exact_mut(hc).enumerate() {
            for (h, o) in p.iter_mut().enumerate() {
                let z = mx[t * mix_dim + h] * sc[0] + bs[h];
                // sigmoid, then + eps — the FOURTH eps site (`ggml_scale_bias(pre,
                // 1.0f, eps)`), distinct from the three inside Sinkhorn.
                *o = math::sigmoid(z) + eps;
            }
        }
        // Every output is built before any is stored: `mx`/`sc`/`bs` borrow `vals`.
        let gate_out = gates.map(|infr_core::graph::HyperGates { post, comb }| {
            let mut post_out = vec![0f32; rows * hc];
            for (t, p) in post_out.chunks_exact_mut(hc).enumerate() {
                for (h, o) in p.iter_mut().enumerate() {
                    let z = mx[t * mix_dim + hc + h] * sc[1] + bs[hc + h];
                    // sigmoid, then × 2 — NOT + eps. Adjacent chunk, different tail.
                    *o = 2.0 / (1.0 + math::exp(-z));
                }
            }
            let mut comb_out = vec![0f32; rows * hc * hc];
            // Rows are independent; each is a `hc*hc` Sinkhorn, so the grain is a whole
            // token's matrix.
            self.pool()
                .for_chunks_mut(&mut comb_out, hc * hc, 8, &|t, m| {
                    // comb's chunk starts at 2*hc and its flat index is `dst + hc*src`
                    // — the same layout Sinkhorn and `Op::HyperConnectPost` read.
                    for (i, o) in m.iter_mut().enumerate() {
                        *o = mx[t * mix_dim + 2 * hc + i] * sc[2] + bs[2 * hc + i];
                    }
                    hyper_sinkhorn(m, hc, eps, n_iter);
                });
            (post, post_out, comb, comb_out)
        });
        rc.set(vals, pre.0 as usize, pre_out);
        if let Some((post, post_out, comb, comb_out)) = gate_out {
            rc.set(vals, post.0 as usize, post_out);
            rc.set(vals, comb.0 as usize, comb_out);
        }
        Ok(())
    }

    pub(super) fn op_hyper_connect_pre(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, dots, .. } = cx;
        let Op::HyperConnectPre {
            x,
            weights,
            dst,
            rows,
            hc,
            n_embd,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::HyperConnectPre` here")
        };
        let (rows, hc, ne) = (rows as usize, hc as usize, n_embd as usize);
        hyper_check_hc(hc, "cpu Op::HyperConnectPre")?;
        let xs = &vals[x.0 as usize];
        let ws = &vals[weights.0 as usize];
        let mut out = rc.zeroed(rows * ne);
        self.pool().for_chunks_mut(&mut out, ne, 1, &|t, o| {
            // dst[t, i] = Σ_h x[t, h, i] * w[t, h], h ASCENDING — the accumulation
            // order llama.cpp's chain of `ggml_add`s builds up.
            for h in 0..hc {
                let w = ws[t * hc + h];
                let xr = &xs[(t * hc + h) * ne..][..ne];
                dots.axpy(o, xr, w);
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_hyper_connect_post(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, dots, .. } = cx;
        let Op::HyperConnectPost {
            x,
            residual,
            post,
            comb,
            dst,
            rows,
            hc,
            n_embd,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::HyperConnectPost` here")
        };
        let (rows, hc, ne) = (rows as usize, hc as usize, n_embd as usize);
        hyper_check_hc(hc, "cpu Op::HyperConnectPost")?;
        let xs = &vals[x.0 as usize];
        let rs = &vals[residual.0 as usize];
        let ps = &vals[post.0 as usize];
        let cs = &vals[comb.0 as usize];
        let mut out = rc.zeroed(rows * hc * ne);
        // One chunk per (token, dst stream).
        self.pool().for_chunks_mut(&mut out, ne, 4, &|c, o| {
            let (t, d) = (c / hc, c % hc);
            let xr = &xs[t * ne..][..ne];
            let g = ps[t * hc + d];
            for (o, &xv) in o.iter_mut().zip(xr) {
                *o = xv * g;
            }
            for src in 0..hc {
                // comb[t, dst, src] at `dst + hc*src` — transposing this is the
                // failure `Op::HyperConnectMix`'s doc warns about.
                let w = cs[t * hc * hc + d + hc * src];
                let rr = &rs[(t * hc + src) * ne..][..ne];
                dots.axpy(o, rr, w);
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }
}

#[cfg(test)]
#[path = "norm_rope_tests.rs"]
mod tests;
