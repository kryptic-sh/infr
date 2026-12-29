//! `run_op`'s arms for token selection.

use super::*;

const ARGMAX_SPLIT_CHUNK: usize = 4096;

const SAMPLE_SPLIT_CHUNK: usize = 4096;

pub(super) fn argmax_split_groups(n: usize) -> Option<usize> {
    (n > 8192).then(|| n.div_ceil(ARGMAX_SPLIT_CHUNK))
}

pub(super) fn sample_split_groups(n: usize) -> Option<usize> {
    (n > 8192).then(|| n.div_ceil(SAMPLE_SPLIT_CHUNK))
}

/// Per-group candidate cap the split sampler's stage-1 writes (`SAMPLE_KMAX` in the shader). The
/// scratch sizing AND the packed stage-1 `top_k` param MUST both use this clamped value: stage-1
/// writes `min(top_k, 64)` candidates per group into a `min(top_k, 64)`-per-group buffer, so a
/// `top_k > 64` caller that packed the RAW k while the buffer was sized clamped would drive an
/// out-of-bounds device write. Clamp once, here, and use it for both.
pub(super) fn sample_top_k(top_k: usize) -> usize {
    top_k.min(64)
}

pub(super) fn sample_split_shape(n: usize, top_k: usize) -> Option<(usize, usize)> {
    sample_split_groups(n).map(|groups| (groups, groups * sample_top_k(top_k)))
}

impl MetalBackend {
    pub(super) fn sample(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { r, .. } = cx;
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
            unreachable!("`run_op` sends only `Op::Sample` here");
        };
        // Device-side stochastic sampling: only the 4-byte token id reads back, not the
        // `[vocab]` logits. See `sample_f32` in elementwise_norms.metal for the algorithm
        // (mirrors the host `sample_logits` order of operations exactly).
        let bx = self.ensure_device(r, x)?;
        let bu = self.ensure_device(r, u)?;
        let bd = self.dev_dst(r, dst, 1)?;
        if let Some((groups, candidates)) = sample_split_shape(n as usize, top_k as usize) {
            let values = self.scratch_buf(candidates, 11)?;
            let indices = self.scratch_buf(candidates, 12)?;
            let mut p1 = n.to_ne_bytes().to_vec();
            // Clamp to match the scratch sizing (`sample_split_shape`) — stage-1 writes
            // `k` candidates per group into a `k`-per-group buffer; passing the raw
            // `top_k > 64` here would over-write past `candidates`.
            p1.extend_from_slice(&(sample_top_k(top_k as usize) as u32).to_ne_bytes());
            p1.extend_from_slice(&(SAMPLE_SPLIT_CHUNK as u32).to_ne_bytes());
            let stage1 = self.pipelines.get("sample_f32_stage1")?;
            self.encode_tg_w(
                r,
                &stage1,
                &[bx.as_ref(), values.as_ref(), indices.as_ref()],
                (1 << 1) | (1 << 2),
                &p1,
                groups * 256,
                256,
            );

            let mut p2 = (candidates as u32).to_ne_bytes().to_vec();
            p2.extend_from_slice(&top_k.to_ne_bytes());
            p2.extend_from_slice(&temp.to_ne_bytes());
            p2.extend_from_slice(&top_p.to_ne_bytes());
            p2.extend_from_slice(&min_p.to_ne_bytes());
            if let Some(posbuf) = r.posbuf.clone() {
                let stage2 = self.pipelines.get("sample_f32_stage2_dyn")?;
                self.encode_tg_w(
                    r,
                    &stage2,
                    &[
                        values.as_ref(),
                        indices.as_ref(),
                        bu.as_ref(),
                        &posbuf,
                        bd.as_ref(),
                    ],
                    1 << 4,
                    &p2,
                    256,
                    256,
                );
            } else {
                let stage2 = self.pipelines.get("sample_f32_stage2")?;
                self.encode_tg_w(
                    r,
                    &stage2,
                    &[values.as_ref(), indices.as_ref(), bu.as_ref(), bd.as_ref()],
                    1 << 3,
                    &p2,
                    256,
                    256,
                );
            }
        } else {
            let mut p = n.to_ne_bytes().to_vec();
            p.extend_from_slice(&top_k.to_ne_bytes());
            p.extend_from_slice(&temp.to_ne_bytes());
            p.extend_from_slice(&top_p.to_ne_bytes());
            p.extend_from_slice(&min_p.to_ne_bytes());
            if let Some(posbuf) = r.posbuf.clone() {
                let pso = self.pipelines.get("sample_f32_dyn")?;
                self.encode_tg_w(
                    r,
                    &pso,
                    &[bx.as_ref(), bu.as_ref(), &posbuf, bd.as_ref()],
                    1 << 3,
                    &p,
                    256,
                    256,
                );
            } else {
                let pso = self.pipelines.get("sample_f32")?;
                self.encode_tg_w(
                    r,
                    &pso,
                    &[bx.as_ref(), bu.as_ref(), bd.as_ref()],
                    1 << 2,
                    &p,
                    256,
                    256,
                );
            }
        }
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    /// `Op::EbSample` on the host: the logits are read out of unified memory whole and reduced by
    /// the reference's own row function, one row after another. There is no Metal kernel for it.
    pub(super) fn eb_sample(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, r, .. } = cx;
        infr_core::graph::check_eb_sample(g, op)
            .map_err(|e| Error::Unsupported(format!("metal {e}")))?;
        let Op::EbSample {
            x,
            draws,
            dst_argmax,
            dst_entropy,
            dst_sampled,
            rows,
            n,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::EbSample` here");
        };
        self.ensure_host(r, g, x)?;
        self.ensure_host(r, g, draws)?;
        let (rows, n) = (rows as usize, n as usize);
        let logits = &r.vals[x.0 as usize];
        let draws = &r.vals[draws.0 as usize];
        let temp_inv = draws[rows];
        let mut scratch = vec![0f32; n];
        let per_row: Vec<(u32, f32, u32)> = (0..rows)
            .map(|row| {
                let logits = &logits[row * n..(row + 1) * n];
                infr_core::sampling::eb_sample_row(logits, temp_inv, draws[row], &mut scratch)
            })
            .collect();
        for (dst, values) in [
            (
                dst_argmax,
                per_row.iter().map(|v| f32::from_bits(v.0)).collect(),
            ),
            (dst_entropy, per_row.iter().map(|v| v.1).collect()),
            (
                dst_sampled,
                per_row.iter().map(|v| f32::from_bits(v.2)).collect(),
            ),
        ] {
            r.vals[dst.0 as usize] = values;
            r.loc[dst.0 as usize] = Loc::Host;
        }
        Ok(())
    }

    pub(super) fn argmax(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { r, .. } = cx;
        let Op::Argmax { x, dst, n, rows } = *op else {
            unreachable!("`run_op` sends only `Op::Argmax` here");
        };
        // Greedy device-side sampling: one 256-thread threadgroup, the token id (u32
        // bit-pattern in the f32 slot) is the only readback greedy decode needs.
        // Single-row only (argmax_f32 scans the whole buffer with no row offset) —
        // `Capabilities::argmax_rows` is false so the runner never builds a multi-row
        // Argmax for Metal (the MTP verify accept keeps the host-logits path there).
        if rows != 1 {
            return Err(Error::Unsupported(
                "metal backend: Op::Argmax rows > 1 (MTP verify accept) not implemented".into(),
            ));
        }
        let bx = self.ensure_device(r, x)?;
        let bd = self.dev_dst(r, dst, 1)?;
        if let Some(groups) = argmax_split_groups(n as usize) {
            let values = self.scratch_buf(groups, 9)?;
            let indices = self.scratch_buf(groups, 10)?;
            let mut p = n.to_ne_bytes().to_vec();
            p.extend_from_slice(&(ARGMAX_SPLIT_CHUNK as u32).to_ne_bytes());
            let stage1 = self.pipelines.get("argmax_f32_stage1")?;
            self.encode_tg_w(
                r,
                &stage1,
                &[bx.as_ref(), values.as_ref(), indices.as_ref()],
                (1 << 1) | (1 << 2),
                &p,
                groups * 256,
                256,
            );
            let stage2 = self.pipelines.get("argmax_f32_stage2")?;
            self.encode_tg_w(
                r,
                &stage2,
                &[values.as_ref(), indices.as_ref(), bd.as_ref()],
                1 << 2,
                &(groups as u32).to_ne_bytes(),
                256,
                256,
            );
        } else {
            let pso = self.pipelines.get("argmax_f32")?;
            let p = n.to_ne_bytes().to_vec();
            self.encode_tg_w(r, &pso, &[bx.as_ref(), bd.as_ref()], 1 << 1, &p, 256, 256);
        }
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn penalties(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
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
            unreachable!("`run_op` sends only `Op::Penalties` here");
        };
        let pos = r.dynpos.unwrap_or(pos);
        if g.desc(state).numel() < n as usize {
            return Err(Error::Backend(format!(
                "metal Op::Penalties: state len {} < vocab {n}",
                g.desc(state).numel()
            )));
        }
        if r.posbuf.is_none() && prompt_len > 0 && pos + 1 >= prompt_len {
            let cursor = (seed_len + (pos - (prompt_len - 1))) as usize;
            if g.desc(hist).numel() < cursor {
                return Err(Error::Backend(format!(
                    "metal Op::Penalties: hist len {} < cursor {cursor}",
                    g.desc(hist).numel()
                )));
            }
        }
        let bx = self.ensure_device(r, x)?;
        let bh = self.ensure_device_i32(r, g, bindings, hist)?;
        let bs = metal_buf(
            bindings
                .get(state)
                .ok_or_else(|| Error::Backend("metal Op::Penalties: unbound state".into()))?,
        );
        let mut p = Vec::with_capacity(32);
        for w in [
            n,
            prompt_len,
            seed_len,
            last_n,
            repeat.to_bits(),
            presence.to_bits(),
            frequency.to_bits(),
            pos,
        ] {
            p.extend_from_slice(&w.to_ne_bytes());
        }
        if let Some(posbuf) = r.posbuf.clone() {
            let pso = self.pipelines.get("penalties_f32_dyn")?;
            let tgw = 256
                .min(pso.max_total_threads_per_threadgroup() as usize)
                .max(1);
            self.encode_tg_w(
                r,
                &pso,
                &[bh.as_ref(), &posbuf, bx.as_ref(), &bs.raw],
                (1 << 2) | (1 << 3),
                &p,
                tgw,
                tgw,
            );
        } else {
            let pso = self.pipelines.get("penalties_f32")?;
            let tgw = 256
                .min(pso.max_total_threads_per_threadgroup() as usize)
                .max(1);
            self.encode_tg_w(
                r,
                &pso,
                &[bh.as_ref(), bx.as_ref(), &bs.raw],
                (1 << 1) | (1 << 2),
                &p,
                tgw,
                tgw,
            );
        }
        r.loc[x.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn argmax_prob(&self) -> Result<()> {
        // No fused argmax+prob kernel on Metal yet (issue #33 follow-up, Vulkan-only so
        // far — `Capabilities::argmax_prob` is false, so the MTP driver never builds this
        // op for the Metal backend and keeps the host logits-download + `top1_softmax`
        // path there instead). Kept as an explicit Unsupported arm (not silently missing)
        // so a future caller that ignores the capability fails loudly.
        Err(Error::Unsupported(
            "metal backend: Op::ArgmaxProb not implemented (argmax_prob capability is \
             false; MTP draft loop uses the host logits path on Metal)"
                .into(),
        ))
    }
}
