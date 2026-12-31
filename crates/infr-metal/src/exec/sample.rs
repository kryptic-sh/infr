//! `run_op`'s arms for token selection.

use super::*;

const ARGMAX_SPLIT_CHUNK: usize = 4096;

const SAMPLE_SPLIT_CHUNK: usize = 4096;

/// Scratch pool tags for `dg_eb_sample`'s row `max` and `Z` outputs when the graph declares
/// neither (`MetalBackend::scratch_buf` keys one pooled buffer per tag; tags 28 and 29 are used
/// by no other caller).
const EB_MAX_SCRATCH: u8 = 28;

const EB_Z_SCRATCH: u8 = 29;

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

/// Which `Op::EbSample` path a device can run. `dg_eb_sample` needs its full 256-lane threadgroup
/// AND a 32-lane simdgroup: the chunk scan maps `c = iter * EB_WARPS + sg` with 32-lane strides
/// and reduces each chunk with simdgroup ops (`simd_max`/`simd_min`/`simd_sum`), so a wider
/// simdgroup would leave half the chunk slots unread, and `encode_tg_w` clamps launches to the
/// pipeline cap, so a capacity-capped device would reduce over uninitialized slots. Fall back to
/// the host row function otherwise.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum EbSampleTier {
    Gpu,
    HostFallback,
}

pub(super) fn eb_sample_tier(cap: usize, simd_width: usize) -> EbSampleTier {
    if cap >= 256 && simd_width == 32 {
        EbSampleTier::Gpu
    } else {
        EbSampleTier::HostFallback
    }
}

/// What the host fallback of [`MetalBackend::eb_sample`] writes for one `Op::EbSample`: the
/// `[rows]` argmax and sampled token ids, the entropy, and the optional row `max`/`Z` statistics
/// when the graph declares them.
pub(super) struct EbSampleHost {
    pub(super) argmax: Vec<u32>,
    pub(super) entropy: Vec<f32>,
    pub(super) sampled: Vec<u32>,
    pub(super) stats: Option<(Vec<f32>, Vec<f32>)>,
}

/// The host-row fallback for `Op::EbSample`, used when `dg_eb_sample` cannot run on the device
/// (no pipeline, or an [`EbSampleTier::HostFallback`] cap or simdgroup width): runs
/// [`infr_core::sampling::eb_sample_row`] per row and, when `want_stats`, also
/// [`infr_core::sampling::eb_sample_row_stats`] for the row `max` and `Z` (which `eb_sample_row`
/// discards, so the reference reduction runs twice on this path).
pub(super) fn eb_sample_host_rows(
    logits: &[f32],
    draws: &[f32],
    rows: usize,
    n: usize,
    want_stats: bool,
) -> EbSampleHost {
    let temp_inv = draws[rows];
    let mut scratch = vec![0f32; n];
    let mut argmax = Vec::with_capacity(rows);
    let mut entropy = Vec::with_capacity(rows);
    let mut sampled = Vec::with_capacity(rows);
    for row in 0..rows {
        let row_logits = &logits[row * n..(row + 1) * n];
        let (a, h, s) =
            infr_core::sampling::eb_sample_row(row_logits, temp_inv, draws[row], &mut scratch);
        argmax.push(a);
        entropy.push(h);
        sampled.push(s);
    }
    let stats = want_stats.then(|| {
        let mut maxs = Vec::with_capacity(rows);
        let mut zs = Vec::with_capacity(rows);
        for row in 0..rows {
            let row_logits = &logits[row * n..(row + 1) * n];
            let (_, m, z_sum) =
                infr_core::sampling::eb_sample_row_stats(row_logits, temp_inv, &mut scratch);
            maxs.push(m);
            zs.push(z_sum);
        }
        (maxs, zs)
    });
    EbSampleHost {
        argmax,
        entropy,
        sampled,
        stats,
    }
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

    /// `Op::EbSample`: dispatches `dg_eb_sample` on the GPU when the pipeline supports a
    /// 256-thread threadgroup of 32-lane simdgroups ([`eb_sample_tier`]), keeping the host
    /// row-function fallback only when that does not fit. Both paths write the optional
    /// `dst_max`/`dst_z` row `max` and `Z` statistics ([`infr_core::sampling::eb_sample_row_stats`])
    /// where the graph declares them.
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
            dst_max,
            dst_z,
            rows,
            n,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::EbSample` here");
        };
        let (rows_usize, n_usize) = (rows as usize, n as usize);
        let pso = self.pipelines.get("dg_eb_sample").ok();
        let (cap, simd_width) = pso.as_ref().map_or((0, 0), |pl| {
            (
                pl.max_total_threads_per_threadgroup() as usize,
                pl.thread_execution_width() as usize,
            )
        });
        if let (EbSampleTier::Gpu, Some(pso)) = (eb_sample_tier(cap, simd_width), &pso) {
            let bx = self.ensure_device(r, x)?;
            let bd = self.ensure_device(r, draws)?;
            let ba = self.dev_dst(r, dst_argmax, rows_usize)?;
            let be = self.dev_dst(r, dst_entropy, rows_usize)?;
            let bs = self.dev_dst(r, dst_sampled, rows_usize)?;
            // The kernel writes `max_z`/`z_sum` on every launch, so a graph that declares neither
            // output binds scratch the launch overwrites and nothing reads.
            let bm = match dst_max {
                Some(id) => self.dev_dst(r, id, rows_usize)?,
                None => self.scratch_buf(rows_usize, EB_MAX_SCRATCH)?,
            };
            let bz = match dst_z {
                Some(id) => self.dev_dst(r, id, rows_usize)?,
                None => self.scratch_buf(rows_usize, EB_Z_SCRATCH)?,
            };
            let mut p = Vec::with_capacity(8);
            p.extend_from_slice(&rows.to_ne_bytes());
            p.extend_from_slice(&n.to_ne_bytes());
            self.encode_tg_w(
                r,
                pso,
                &[
                    bx.as_ref(),
                    bd.as_ref(),
                    ba.as_ref(),
                    be.as_ref(),
                    bs.as_ref(),
                    bm.as_ref(),
                    bz.as_ref(),
                ],
                (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6),
                &p,
                rows_usize * 256,
                256,
            );
            for id in [dst_argmax, dst_entropy, dst_sampled]
                .into_iter()
                .chain([dst_max, dst_z].into_iter().flatten())
            {
                r.loc[id.0 as usize] = Loc::Device;
            }
            return Ok(());
        }
        self.ensure_host(r, g, x)?;
        self.ensure_host(r, g, draws)?;
        let EbSampleHost {
            argmax,
            entropy,
            sampled,
            stats,
        } = eb_sample_host_rows(
            &r.vals[x.0 as usize],
            &r.vals[draws.0 as usize],
            rows_usize,
            n_usize,
            dst_max.is_some() || dst_z.is_some(),
        );
        for (dst, values) in [
            (
                dst_argmax,
                argmax.iter().map(|&v| f32::from_bits(v)).collect(),
            ),
            (dst_entropy, entropy),
            (
                dst_sampled,
                sampled.iter().map(|&v| f32::from_bits(v)).collect(),
            ),
        ] {
            r.vals[dst.0 as usize] = values;
            r.loc[dst.0 as usize] = Loc::Host;
        }
        if let Some((maxs, zs)) = stats {
            for (dst, values) in [(dst_max, maxs), (dst_z, zs)] {
                if let Some(dst) = dst {
                    r.vals[dst.0 as usize] = values;
                    r.loc[dst.0 as usize] = Loc::Host;
                }
            }
        }
        Ok(())
    }

    pub(super) fn argmax(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, r, .. } = cx;
        let Op::Argmax { x, dst, n, rows } = *op else {
            unreachable!("`run_op` sends only `Op::Argmax` here");
        };
        let (n_usize, rows_usize) = (n as usize, rows as usize);
        if rows_usize == 0 {
            return Ok(());
        }
        if n_usize == 0 {
            return Err(Error::Unsupported("metal Op::Argmax: n must be > 0".into()));
        }
        let need_x = rows_usize.checked_mul(n_usize).ok_or_else(|| {
            Error::Backend(format!(
                "metal Op::Argmax: rows ({rows_usize}) * n ({n_usize}) overflows"
            ))
        })?;
        if g.desc(x).numel() < need_x {
            return Err(Error::Backend(format!(
                "metal Op::Argmax: input len {} < rows*n {need_x}",
                g.desc(x).numel()
            )));
        }
        if g.desc(dst).numel() < rows_usize {
            return Err(Error::Backend(format!(
                "metal Op::Argmax: dst len {} < rows {rows_usize}",
                g.desc(dst).numel()
            )));
        }
        let bx = self.ensure_device(r, x)?;
        let bd = self.dev_dst(r, dst, rows_usize)?;
        if let Some(groups) = argmax_split_groups(n_usize) {
            let total_groups = rows_usize.checked_mul(groups).ok_or_else(|| {
                Error::Backend(format!(
                    "metal Op::Argmax: rows ({rows_usize}) * groups ({groups}) overflows"
                ))
            })?;
            let values = self.scratch_buf(total_groups, 9)?;
            let indices = self.scratch_buf(total_groups, 10)?;
            let mut p1 = Vec::with_capacity(16);
            p1.extend_from_slice(&n.to_ne_bytes());
            p1.extend_from_slice(&(ARGMAX_SPLIT_CHUNK as u32).to_ne_bytes());
            p1.extend_from_slice(&(groups as u32).to_ne_bytes());
            p1.extend_from_slice(&rows.to_ne_bytes());
            let stage1 = self.pipelines.get("argmax_f32_stage1")?;
            self.encode_tg_w(
                r,
                &stage1,
                &[bx.as_ref(), values.as_ref(), indices.as_ref()],
                (1 << 1) | (1 << 2),
                &p1,
                total_groups * 256,
                256,
            );
            let mut p2 = Vec::with_capacity(8);
            p2.extend_from_slice(&(groups as u32).to_ne_bytes());
            p2.extend_from_slice(&rows.to_ne_bytes());
            let stage2 = self.pipelines.get("argmax_f32_stage2")?;
            self.encode_tg_w(
                r,
                &stage2,
                &[values.as_ref(), indices.as_ref(), bd.as_ref()],
                1 << 2,
                &p2,
                rows_usize * 256,
                256,
            );
        } else {
            let pso = self.pipelines.get("argmax_f32")?;
            let mut p = Vec::with_capacity(8);
            p.extend_from_slice(&n.to_ne_bytes());
            p.extend_from_slice(&rows.to_ne_bytes());
            self.encode_tg_w(
                r,
                &pso,
                &[bx.as_ref(), bd.as_ref()],
                1 << 1,
                &p,
                rows_usize * 256,
                256,
            );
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

    pub(super) fn argmax_prob(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, r, .. } = cx;
        let Op::ArgmaxProb {
            x,
            dst_id,
            dst_prob,
            n,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::ArgmaxProb` here");
        };
        let n_usize = n as usize;
        if n_usize == 0 {
            return Err(Error::Unsupported(
                "metal Op::ArgmaxProb: n must be > 0".into(),
            ));
        }
        if g.desc(x).numel() < n_usize {
            return Err(Error::Backend(format!(
                "metal Op::ArgmaxProb: input len {} < n {n_usize}",
                g.desc(x).numel()
            )));
        }
        if g.desc(dst_id).numel() < 1 || g.desc(dst_prob).numel() < 1 {
            return Err(Error::Backend(
                "metal Op::ArgmaxProb: dst_id and dst_prob must each hold at least 1 element"
                    .into(),
            ));
        }
        let bx = self.ensure_device(r, x)?;
        let bd_id = self.dev_dst(r, dst_id, 1)?;
        let bd_prob = self.dev_dst(r, dst_prob, 1)?;
        if let Some(groups) = argmax_split_groups(n_usize) {
            let values = self.scratch_buf(groups, 9)?;
            let indices = self.scratch_buf(groups, 10)?;
            let sums = self.scratch_buf(groups, 13)?;
            let mut p1 = Vec::with_capacity(16);
            p1.extend_from_slice(&n.to_ne_bytes());
            p1.extend_from_slice(&(ARGMAX_SPLIT_CHUNK as u32).to_ne_bytes());
            p1.extend_from_slice(&(groups as u32).to_ne_bytes());
            p1.extend_from_slice(&1u32.to_ne_bytes());
            let stage1 = self.pipelines.get("argmax_prob_f32_stage1")?;
            self.encode_tg_w(
                r,
                &stage1,
                &[
                    bx.as_ref(),
                    values.as_ref(),
                    indices.as_ref(),
                    sums.as_ref(),
                ],
                (1 << 1) | (1 << 2) | (1 << 3),
                &p1,
                groups * 256,
                256,
            );
            let mut p2 = Vec::with_capacity(8);
            p2.extend_from_slice(&(groups as u32).to_ne_bytes());
            p2.extend_from_slice(&1u32.to_ne_bytes());
            let stage2 = self.pipelines.get("argmax_prob_f32_stage2")?;
            self.encode_tg_w(
                r,
                &stage2,
                &[
                    values.as_ref(),
                    indices.as_ref(),
                    sums.as_ref(),
                    bd_id.as_ref(),
                    bd_prob.as_ref(),
                ],
                (1 << 3) | (1 << 4),
                &p2,
                256,
                256,
            );
        } else {
            let pso = self.pipelines.get("argmax_prob_f32")?;
            let mut p = Vec::with_capacity(8);
            p.extend_from_slice(&n.to_ne_bytes());
            p.extend_from_slice(&1u32.to_ne_bytes());
            self.encode_tg_w(
                r,
                &pso,
                &[bx.as_ref(), bd_id.as_ref(), bd_prob.as_ref()],
                (1 << 1) | (1 << 2),
                &p,
                256,
                256,
            );
        }
        r.loc[dst_id.0 as usize] = Loc::Device;
        r.loc[dst_prob.0 as usize] = Loc::Device;
        Ok(())
    }
}
