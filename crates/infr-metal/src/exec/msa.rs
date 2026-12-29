//! `run_op`'s arms for MiniMax Sparse Attention (`Op::MsaIndexer` and `Op::MsaAttention`).

use super::*;

/// Maximum head width supported by the MSL MSA indexer and attention kernels (`MAX_HD` in
/// `shaders/attention.metal`).
const MSA_MAX_HD: u32 = 512;

/// Whether `dt` is a KV cache format expanded via [`MetalBackend::dequant_kv_f16`].
fn needs_dequant_f16(dt: DType) -> bool {
    matches!(
        dt,
        DType::Q4_0
            | DType::Q4_1
            | DType::Q5_0
            | DType::Q5_1
            | DType::Iq4Nl
            | DType::Bf16
            | DType::Turbo2
            | DType::Turbo3
            | DType::Turbo4
    )
}

impl MetalBackend {
    pub(super) fn msa_indexer(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::MsaIndexer {
            q,
            k_cache,
            dst,
            rows,
            mut kv_len,
            n_head,
            head_dim,
            block_size,
            top_k,
            local_blocks,
            mut pos,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::MsaIndexer` here");
        };
        let (n_blk_usize, _) =
            infr_core::graph::check_msa_indexer(g, op).map_err(Error::Unsupported)?;
        if let (Some(dp), 1) = (r.dynpos, rows) {
            pos = dp;
            kv_len = dp + 1;
        }
        let cap_rows = (g.desc(k_cache).numel() / (head_dim as usize).max(1)) as u32;
        let dyn_replay = r.posbuf.is_some();
        if dyn_replay {
            kv_len = cap_rows;
        }
        let n_blk_usize = if dyn_replay || (r.dynpos.is_some() && rows == 1) {
            (kv_len as usize).div_ceil(block_size as usize)
        } else {
            n_blk_usize
        };
        if head_dim > MSA_MAX_HD {
            return Err(Error::Unsupported(format!(
                "metal Op::MsaIndexer: head_dim {head_dim} exceeds MAX_HD {MSA_MAX_HD}"
            )));
        }
        if q == dst {
            return Err(Error::Backend(
                "metal Op::MsaIndexer: dst must not alias q".into(),
            ));
        }
        let n_blk = u32::try_from(n_blk_usize).map_err(|_| {
            Error::Backend(format!(
                "metal Op::MsaIndexer: block count {n_blk_usize} exceeds u32"
            ))
        })?;
        let pairs = rows.checked_mul(n_head).ok_or_else(|| {
            Error::Backend(format!(
                "metal Op::MsaIndexer: pair count overflow ({rows} x {n_head})"
            ))
        })?;
        let q_elems = pairs.checked_mul(head_dim).ok_or_else(|| {
            Error::Backend(format!(
                "metal Op::MsaIndexer: q shape overflow ({pairs} x {head_dim})"
            ))
        })? as usize;
        let bmax_elems = pairs.checked_mul(n_blk).ok_or_else(|| {
            Error::Backend(format!(
                "metal Op::MsaIndexer: bmax scratch overflow ({pairs} x {n_blk})"
            ))
        })? as usize;
        let dst_elems = pairs.checked_mul(top_k).ok_or_else(|| {
            Error::Backend(format!(
                "metal Op::MsaIndexer: dst overflow ({pairs} x {top_k})"
            ))
        })? as usize;
        let kv_elems = kv_len.checked_mul(head_dim).ok_or_else(|| {
            Error::Backend(format!(
                "metal Op::MsaIndexer: k_cache prefix overflow ({kv_len} x {head_dim})"
            ))
        })? as usize;
        if g.desc(q).numel() < q_elems {
            return Err(Error::Backend(format!(
                "metal Op::MsaIndexer: q holds {} elements, need {q_elems}",
                g.desc(q).numel()
            )));
        }
        if g.desc(dst).numel() < dst_elems {
            return Err(Error::Backend(format!(
                "metal Op::MsaIndexer: dst holds {} elements, need {dst_elems}",
                g.desc(dst).numel()
            )));
        }
        let kdt = g.desc(k_cache).dtype;
        let kbuf = metal_buf(
            bindings
                .get(k_cache)
                .ok_or_else(|| Error::Backend("metal Op::MsaIndexer: unbound k_cache".into()))?,
        );
        let k_scratch = if needs_dequant_f16(kdt) {
            let n_words = kv_elems
                .checked_mul(2)
                .map(|b| b.max(4).div_ceil(4))
                .ok_or_else(|| {
                    Error::Backend("metal Op::MsaIndexer: dequant scratch size overflow".into())
                })?;
            let s = self.scratch_buf(n_words, 18)?;
            self.dequant_kv_f16(r, kdt, &kbuf.raw, &s, kv_elems)?;
            Some(s)
        } else if !matches!(kdt, DType::F16 | DType::F32) {
            return Err(Error::Unsupported(format!(
                "metal Op::MsaIndexer: unsupported k_cache dtype {kdt:?}"
            )));
        } else {
            None
        };
        let k_raw: &MtlBuffer = k_scratch.as_deref().unwrap_or(&kbuf.raw);
        let f16 = kdt == DType::F16 || k_scratch.is_some();
        let bq = self.ensure_device(r, q)?;
        let bm = self.scratch_buf(bmax_elems, 26)?;
        let bd = self.dev_dst(r, dst, dst_elems)?;
        let mut p = Vec::with_capacity(36);
        for w in [
            rows,
            kv_len,
            n_head,
            head_dim,
            block_size,
            top_k,
            local_blocks,
            pos,
            n_blk,
        ] {
            p.extend_from_slice(&w.to_ne_bytes());
        }
        let kern = match (f16, r.posbuf.is_some()) {
            (true, true) => "msa_indexer_f16kv_dyn",
            (false, true) => "msa_indexer_f32_dyn",
            (true, false) => "msa_indexer_f16kv",
            (false, false) => "msa_indexer_f32",
        };
        let pso = self.pipelines.get(kern)?;
        let tgw = 256
            .min(pso.max_total_threads_per_threadgroup() as usize)
            .max(1);
        let grid = (pairs as usize)
            .checked_mul(tgw)
            .ok_or_else(|| Error::Backend("metal Op::MsaIndexer: grid overflow".into()))?;
        if let Some(posbuf) = r.posbuf.clone() {
            self.encode_tg_w(
                r,
                &pso,
                &[bq.as_ref(), k_raw, bm.as_ref(), bd.as_ref(), &posbuf],
                (1 << 2) | (1 << 3),
                &p,
                grid,
                tgw,
            );
        } else {
            self.encode_tg_w(
                r,
                &pso,
                &[bq.as_ref(), k_raw, bm.as_ref(), bd.as_ref()],
                (1 << 2) | (1 << 3),
                &p,
                grid,
                tgw,
            );
        }
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn msa_attention(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::MsaAttention {
            q,
            k_cache,
            v_cache,
            block_idx,
            dst,
            rows,
            mut kv_len,
            n_head,
            n_kv,
            head_dim,
            scale,
            block_size,
            top_k,
            mut pos,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::MsaAttention` here");
        };
        let (n_blk_usize, _) =
            infr_core::graph::check_msa_attention(g, op).map_err(Error::Unsupported)?;
        if let (Some(dp), 1) = (r.dynpos, rows) {
            pos = dp;
            kv_len = dp + 1;
        }
        let row_elems = (n_kv as usize).saturating_mul(head_dim as usize).max(1);
        let cap_rows =
            (g.desc(k_cache).numel() / row_elems).min(g.desc(v_cache).numel() / row_elems) as u32;
        let dyn_replay = r.posbuf.is_some();
        if dyn_replay {
            kv_len = cap_rows;
        }
        let n_blk_usize = if dyn_replay || (r.dynpos.is_some() && rows == 1) {
            (kv_len as usize).div_ceil(block_size as usize)
        } else {
            n_blk_usize
        };
        if head_dim > MSA_MAX_HD {
            return Err(Error::Unsupported(format!(
                "metal Op::MsaAttention: head_dim {head_dim} exceeds MAX_HD {MSA_MAX_HD}"
            )));
        }
        if block_idx == dst {
            return Err(Error::Backend(
                "metal Op::MsaAttention: dst must not alias block_idx".into(),
            ));
        }
        let n_blk = u32::try_from(n_blk_usize).map_err(|_| {
            Error::Backend(format!(
                "metal Op::MsaAttention: block count {n_blk_usize} exceeds u32"
            ))
        })?;
        let pairs = rows.checked_mul(n_head).ok_or_else(|| {
            Error::Backend(format!(
                "metal Op::MsaAttention: pair count overflow ({rows} x {n_head})"
            ))
        })?;
        let q_elems = pairs.checked_mul(head_dim).ok_or_else(|| {
            Error::Backend(format!(
                "metal Op::MsaAttention: q shape overflow ({pairs} x {head_dim})"
            ))
        })? as usize;
        let kv_elems = kv_len
            .checked_mul(n_kv)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or_else(|| {
                Error::Backend(format!(
                    "metal Op::MsaAttention: kv prefix overflow ({kv_len} x {n_kv} x {head_dim})"
                ))
            })? as usize;
        rows.checked_mul(n_kv)
            .and_then(|v| v.checked_mul(top_k))
            .ok_or_else(|| {
                Error::Backend(format!(
                    "metal Op::MsaAttention: block_idx overflow ({rows} x {n_kv} x {top_k})"
                ))
            })?;
        if g.desc(q).numel() < q_elems {
            return Err(Error::Backend(format!(
                "metal Op::MsaAttention: q holds {} elements, need {q_elems}",
                g.desc(q).numel()
            )));
        }
        if g.desc(dst).numel() < q_elems {
            return Err(Error::Backend(format!(
                "metal Op::MsaAttention: dst holds {} elements, need {q_elems}",
                g.desc(dst).numel()
            )));
        }
        let kdt = g.desc(k_cache).dtype;
        let vdt = g.desc(v_cache).dtype;
        let kbuf = metal_buf(
            bindings
                .get(k_cache)
                .ok_or_else(|| Error::Backend("metal Op::MsaAttention: unbound k_cache".into()))?,
        );
        let vbuf = metal_buf(
            bindings
                .get(v_cache)
                .ok_or_else(|| Error::Backend("metal Op::MsaAttention: unbound v_cache".into()))?,
        );
        let scratch_words = kv_elems
            .checked_mul(2)
            .map(|b| b.max(4).div_ceil(4))
            .ok_or_else(|| {
                Error::Backend("metal Op::MsaAttention: dequant scratch size overflow".into())
            })?;
        let ks = if needs_dequant_f16(kdt) {
            let s = self.scratch_buf(scratch_words, 18)?;
            self.dequant_kv_f16(r, kdt, &kbuf.raw, &s, kv_elems)?;
            Some(s)
        } else {
            None
        };
        let vs = if v_cache == k_cache && ks.is_some() {
            ks.clone()
        } else if needs_dequant_f16(vdt) {
            let s = self.scratch_buf(scratch_words, 19)?;
            self.dequant_kv_f16(r, vdt, &vbuf.raw, &s, kv_elems)?;
            Some(s)
        } else {
            None
        };
        let k_is_f16 = kdt == DType::F16 || ks.is_some();
        let v_is_f16 = vdt == DType::F16 || vs.is_some();
        let f16 = if k_is_f16 && v_is_f16 {
            true
        } else if kdt == DType::F32 && vdt == DType::F32 {
            false
        } else {
            return Err(Error::Unsupported(format!(
                "metal Op::MsaAttention: unsupported KV dtype pair K={kdt:?} V={vdt:?}"
            )));
        };
        let k_raw: &MtlBuffer = ks.as_deref().unwrap_or(&kbuf.raw);
        let v_raw: &MtlBuffer = vs.as_deref().unwrap_or(&vbuf.raw);
        let bq = self.ensure_device(r, q)?;
        let bidx = self.ensure_device_i32(r, g, bindings, block_idx)?;
        let bd = self.dev_dst(r, dst, q_elems)?;
        let threads = (pairs as usize)
            .checked_mul(32)
            .ok_or_else(|| Error::Backend("metal Op::MsaAttention: grid overflow".into()))?;
        let mut p = Vec::with_capacity(40);
        for w in [
            rows,
            kv_len,
            n_head,
            n_kv,
            head_dim,
            scale.to_bits(),
            block_size,
            top_k,
            pos,
            n_blk,
        ] {
            p.extend_from_slice(&w.to_ne_bytes());
        }
        let kern = match (f16, r.posbuf.is_some()) {
            (true, true) => "msa_attention_f16kv_dyn",
            (false, true) => "msa_attention_f32_dyn",
            (true, false) => "msa_attention_f16kv",
            (false, false) => "msa_attention_f32",
        };
        let pso = self.pipelines.get(kern)?;
        if let Some(posbuf) = r.posbuf.clone() {
            self.encode_tg_w(
                r,
                &pso,
                &[
                    bq.as_ref(),
                    k_raw,
                    v_raw,
                    bidx.as_ref(),
                    bd.as_ref(),
                    &posbuf,
                ],
                1 << 4,
                &p,
                threads,
                32,
            );
        } else {
            self.encode_tg_w(
                r,
                &pso,
                &[bq.as_ref(), k_raw, v_raw, bidx.as_ref(), bd.as_ref()],
                1 << 4,
                &p,
                threads,
                32,
            );
        }
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }
}
