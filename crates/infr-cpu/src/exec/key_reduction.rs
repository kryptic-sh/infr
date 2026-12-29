//! The ops that cut down the keys an attention reads: DeepSeek's lightning indexer, the score
//! mask of its top-k and the V4 compressor's pooling.

use super::*;

/// Maximum bytes `Op::LightningIndexer` / `Op::LightningIndexerCand` may allocate for its
/// `rows × keys` f32 score buffer before chunking query rows (matching the 64 MiB prefill budget).
pub const INDEXER_SCORE_BYTES: usize = 64 << 20;

impl CpuBackend {
    /// Maximum query rows scored in one chunk so the `rows × keys` f32 score buffer stays within
    /// `self.indexer_score_bytes` (never fewer than one row).
    fn indexer_chunk_rows(&self, rows: usize, max_hi: usize) -> usize {
        if max_hi == 0 || rows <= 1 {
            return rows.max(1);
        }
        let budget_elems = self.indexer_score_bytes / std::mem::size_of::<f32>();
        (budget_elems / max_hi).max(1).min(rows)
    }

    /// Validate shared lightning-indexer geometry and score every eligible key `[0..his[ti])` for
    /// each query row `ti`, chunking query rows so the `chunk_rows × keys` f32 score buffer stays
    /// within `self.indexer_score_bytes`. Calls `on_chunk(r0, chunk_his, scores_key_major, vals)`
    /// for each contiguous row chunk `r0..r0 + chunk_his.len()`.
    #[expect(
        clippy::too_many_arguments,
        reason = "op fields shared between plain and candidate-block lightning indexers"
    )]
    fn run_indexer_chunks<const CAPPED: bool>(
        &self,
        cx: &mut ExecCtx<'_>,
        op_name: &str,
        q: TensorId,
        k_cache: TensorId,
        weights: TensorId,
        rows: usize,
        kv_len: usize,
        nh: usize,
        hd: usize,
        top_k: usize,
        scale: f32,
        pos: usize,
        block_ratio: usize,
        mut on_chunk: impl FnMut(usize, &[usize], &[f32], &[Vec<f32>]),
    ) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        ensure!(
            block_ratio >= 1,
            "cpu {op_name}: block_ratio 0 — a key covers at least one position"
        );
        ensure!(
            kv_len > 0 && top_k > 0,
            "cpu {op_name}: kv_len {kv_len} / top_k {top_k} — an indexer \
                 over no keys selects nothing; the caller skips it (and its TopkMask)"
        );
        ensure!(
            top_k <= kv_len,
            "cpu {op_name}: top_k {top_k} exceeds kv_len {kv_len} — there \
                 are not that many keys to name (llama.cpp clamps with \
                 `min(n_kv, n_indexer_top_k)`)"
        );
        let qs = &vals[q.0 as usize];
        let ws = &vals[weights.0 as usize];
        // Indexer K cache: ONE head_dim-wide row per token (MQA), key j at row j — no
        // ring fold (see `Op::LightningIndexer`'s doc: a causal-only mask makes every
        // position back to 0 eligible, so a wrapped cache could not serve this op).
        let kbuf = bound(g, bindings, k_cache)?;
        let kguard = cpu_buf(kbuf).read();
        let cap_rows = g.desc(k_cache).numel() / hd.max(1);
        ensure!(
            cap_rows >= kv_len,
            "cpu {op_name}: indexer cache holds {cap_rows} rows but kv_len \
                 is {kv_len} — a wrapped indexer cache has already lost keys this op must \
                 score"
        );
        // Causal: a key whose block the query has not completed is not eligible
        // (with one position per key, any key past the query's own position), and
        // the cache holds only kv_len keys. Only the eligible prefix is scored or
        // read — nothing reads the rest.
        let his: Vec<usize> = (0..rows)
            .map(|ti| ((pos + ti + 1) / block_ratio).min(kv_len))
            .collect();
        let max_hi = his.iter().copied().max().unwrap_or(0);
        let n_read = max_hi * hd;
        let kdt = g.desc(k_cache).dtype;
        let wide_keys;
        let keys = if kdt == DType::F16
            && let Ok(u16s) = bytemuck::try_cast_slice::<u8, u16>(&kguard[..n_read * 2])
        {
            use half::slice::HalfBitsSliceExt;
            indexer::Keys::F16(u16s.reinterpret_cast())
        } else {
            wide_keys = dequant_cache_prefix(&kguard, kdt, n_read);
            indexer::Keys::F32(&wide_keys)
        };
        // Split across the pool by keys, so that one decode row scores on every core.
        // `chunk_rows × keys` f32, bounded by `self.indexer_score_bytes` and reused across
        // chunks and across layers via the recycler.
        let chunk_rows = self.indexer_chunk_rows(rows, max_hi);
        let mut sc = rc.for_overwrite(max_hi * chunk_rows.min(rows));
        for r0 in (0..rows).step_by(chunk_rows) {
            let r1 = (r0 + chunk_rows).min(rows);
            let q_chunk = &qs[r0 * nh * hd..r1 * nh * hd];
            let w_chunk = &ws[r0 * nh..r1 * nh];
            let his_chunk = &his[r0..r1];
            sc = indexer::score::<CAPPED>(
                self.pool(),
                sc,
                q_chunk,
                w_chunk,
                keys,
                nh,
                hd,
                scale,
                his_chunk,
            );
            on_chunk(r0, his_chunk, &sc, vals);
        }
        rc.give(sc);
        Ok(())
    }

    pub(super) fn op_lightning_indexer<const CAPPED: bool>(
        &self,
        mut cx: ExecCtx<'_>,
        op: &Op,
    ) -> Result<()> {
        let Op::LightningIndexer {
            q,
            k_cache,
            weights,
            dst,
            rows,
            kv_len,
            n_head,
            head_dim,
            top_k,
            scale,
            pos,
            block_ratio,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::LightningIndexer` here")
        };
        let (rows, kv_len, nh, hd, top_k, pos, block_ratio) = (
            rows as usize,
            kv_len as usize,
            n_head as usize,
            head_dim as usize,
            top_k as usize,
            pos as usize,
            block_ratio as usize,
        );
        let mut out = vec![0f32; rows * top_k];
        let tap = indexer_tap::active().then(|| std::sync::Mutex::new(Vec::new()));
        self.run_indexer_chunks::<CAPPED>(
            &mut cx,
            "Op::LightningIndexer",
            q,
            k_cache,
            weights,
            rows,
            kv_len,
            nh,
            hd,
            top_k,
            scale,
            pos,
            block_ratio,
            |r0, his_chunk, sc, _vals| {
                let c_rows = his_chunk.len();
                let out_chunk = &mut out[r0 * top_k..(r0 + c_rows) * top_k];
                self.pool()
                    .for_chunks_mut(out_chunk, top_k, 1, &|local_ti, slots| {
                        let row: Vec<f32> = (0..his_chunk[local_ti])
                            .map(|j| sc[j * c_rows + local_ti])
                            .collect();
                        indexer::select_top_k(&row, slots);
                        if let Some(tap) = &tap {
                            tap.lock()
                                .expect("indexer tap lock")
                                .push((r0 + local_ti, row));
                        }
                    });
            },
        )?;
        let ExecCtx { vals, rc, .. } = cx;
        if let Some(tap) = tap {
            let mut scored = tap.into_inner().expect("indexer tap lock");
            scored.sort_by_key(|&(ti, _)| ti);
            let out = &out;
            indexer_tap::record(|op| {
                scored
                    .into_iter()
                    .map(move |(ti, scores)| indexer_tap::IndexerRow {
                        op,
                        pos: pos + ti,
                        kept: out[ti * top_k..(ti + 1) * top_k]
                            .iter()
                            .map(|v| v.to_bits())
                            .collect(),
                        scores,
                    })
            });
        }
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_lightning_indexer_cand<const CAPPED: bool>(
        &self,
        mut cx: ExecCtx<'_>,
        op: &Op,
    ) -> Result<()> {
        let Op::LightningIndexerCand {
            q,
            k_cache,
            weights,
            dst,
            cand_src,
            cand_dst,
            rows,
            kv_len,
            n_head,
            head_dim,
            top_k,
            cand_block_size,
            cand_top_k,
            scale,
            pos,
            block_ratio,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::LightningIndexerCand` here")
        };
        let (rows, kv_len, nh, hd, top_k, bs, cand_top_k, pos, block_ratio) = (
            rows as usize,
            kv_len as usize,
            n_head as usize,
            head_dim as usize,
            top_k as usize,
            cand_block_size as usize,
            cand_top_k as usize,
            pos as usize,
            block_ratio as usize,
        );
        ensure!(
            bs >= 1 && cand_top_k >= 1,
            "cpu Op::LightningIndexerCand: cand_block_size ({bs}) and cand_top_k ({cand_top_k}) \
             must be >= 1"
        );
        ensure!(
            cand_src.is_some() != cand_dst.is_some(),
            "cpu Op::LightningIndexerCand: exactly one of cand_src or cand_dst must be Some"
        );
        let n_blk = kv_len.div_ceil(bs);
        ensure!(
            cand_top_k <= n_blk,
            "cpu Op::LightningIndexerCand: cand_top_k ({cand_top_k}) exceeds block count {n_blk}"
        );
        if let Some(csrc) = cand_src {
            let sel = &cx.vals[csrc.0 as usize];
            ensure!(
                sel.len() >= rows * cand_top_k,
                "cpu Op::LightningIndexerCand: cand_src holds {} entries, need {}",
                sel.len(),
                rows * cand_top_k
            );
            for (i, v) in sel[..rows * cand_top_k].iter().enumerate() {
                let b = v.to_bits() as usize;
                ensure!(
                    b < n_blk,
                    "cpu Op::LightningIndexerCand: candidate block {b} at entry {i} is past \
                     block count {n_blk}"
                );
            }
        }
        let mut out = vec![0f32; rows * top_k];
        let mut cand_out = cand_dst.map(|_| vec![0f32; rows * cand_top_k]);
        self.run_indexer_chunks::<CAPPED>(
            &mut cx,
            "Op::LightningIndexerCand",
            q,
            k_cache,
            weights,
            rows,
            kv_len,
            nh,
            hd,
            top_k,
            scale,
            pos,
            block_ratio,
            |r0, his_chunk, sc, vals| {
                let c_rows = his_chunk.len();
                if let Some(cand_out) = cand_out.as_mut() {
                    for (local_ti, &hi) in his_chunk.iter().enumerate() {
                        let ti = r0 + local_ti;
                        let row: Vec<f32> = (0..hi).map(|j| sc[j * c_rows + local_ti]).collect();
                        indexer::select_top_k(&row, &mut out[ti * top_k..(ti + 1) * top_k]);
                        let mut bmax = vec![f32::NEG_INFINITY; n_blk];
                        for (j, &s) in row.iter().enumerate() {
                            let b = j / bs;
                            bmax[b] = bmax[b].max(s);
                        }
                        if hi > 0 {
                            // Pin the block holding the newest visible compressed row, matching
                            // `deepseek41.cpp`'s `+1e30f` finite pin.
                            let newest_blk = (hi - 1) / bs;
                            bmax[newest_blk] += 1e30f32;
                        }
                        indexer::select_top_k(
                            &bmax,
                            &mut cand_out[ti * cand_top_k..(ti + 1) * cand_top_k],
                        );
                    }
                } else {
                    let csrc = cand_src.expect("checked above");
                    let sel = &vals[csrc.0 as usize];
                    for (local_ti, &hi) in his_chunk.iter().enumerate() {
                        let ti = r0 + local_ti;
                        let mut allowed = vec![false; n_blk];
                        for &v in &sel[ti * cand_top_k..(ti + 1) * cand_top_k] {
                            allowed[v.to_bits() as usize] = true;
                        }
                        let row: Vec<f32> = (0..hi)
                            .map(|j| {
                                if allowed[j / bs] {
                                    sc[j * c_rows + local_ti]
                                } else {
                                    f32::NEG_INFINITY
                                }
                            })
                            .collect();
                        indexer::select_top_k(&row, &mut out[ti * top_k..(ti + 1) * top_k]);
                    }
                }
            },
        )?;
        let ExecCtx { vals, rc, .. } = cx;
        rc.set(vals, dst.0 as usize, out);
        if let (Some(cdst), Some(cand_out)) = (cand_dst, cand_out) {
            rc.set(vals, cdst.0 as usize, cand_out);
        }
        Ok(())
    }

    pub(super) fn op_topk_mask(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::TopkMask {
            idx,
            dst,
            rows,
            kv_len,
            top_k,
            block_ratio,
            pos,
            select_tail,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::TopkMask` here")
        };
        ensure!(
            block_ratio >= 1,
            "cpu Op::TopkMask: block_ratio 0 — a key covers at least one position"
        );
        ensure!(
            block_ratio > 1 || !select_tail,
            "cpu Op::TopkMask: select_tail is only valid when block_ratio > 1"
        );
        ensure!(
            kv_len > 0 && top_k > 0,
            "cpu Op::TopkMask: kv_len {kv_len} / top_k {top_k} — a mask over no keys \
                 selects nothing; the caller skips it"
        );
        let (rows, kv_len, top_k, block_ratio, pos) = (
            rows as usize,
            kv_len as usize,
            top_k as usize,
            block_ratio as usize,
            pos as usize,
        );
        let ids = &vals[idx.0 as usize];
        ensure!(
            ids.len() >= rows * top_k,
            "cpu Op::TopkMask: idx holds {} entries, need {}",
            ids.len(),
            rows * top_k
        );
        // `rows × kv_len`: the previous CSA layer's mask buffer when one is free.
        let mut out = rc.for_overwrite(rows * kv_len);
        out.fill(f32::NEG_INFINITY);
        if block_ratio == 1 {
            for (t, row) in out.chunks_exact_mut(kv_len).enumerate() {
                for s in 0..top_k {
                    // i32 index carried as a u32 bit pattern in the f32 slot — the
                    // convention `Op::LightningIndexer` writes and `Op::Argmax` uses.
                    let j = ids[t * top_k + s].to_bits() as usize;
                    ensure!(
                        j < kv_len,
                        "cpu Op::TopkMask: index {j} at (row {t}, slot {s}) is past \
                             kv_len {kv_len} — the indices did not come from a matching \
                             Op::LightningIndexer"
                    );
                    row[j] = 0.0;
                }
            }
        } else {
            let n_blocks = kv_len / block_ratio;
            ensure!(
                n_blocks > 0 && top_k <= n_blocks,
                "cpu Op::TopkMask: kv_len {kv_len} with block_ratio {block_ratio} has {n_blocks} \
                 complete blocks, incompatible with top_k {top_k}"
            );
            for (t, row) in out.chunks_exact_mut(kv_len).enumerate() {
                let end = (pos + t + 1).min(kv_len);
                let n_vis = ((pos + t + 1) / block_ratio).min(n_blocks);
                for s in 0..top_k {
                    let b = ids[t * top_k + s].to_bits() as usize;
                    ensure!(
                        b < n_blocks,
                        "cpu Op::TopkMask: block index {b} at (row {t}, slot {s}) is past \
                             n_blocks {n_blocks} — the indices did not come from a matching \
                             Op::LightningIndexer"
                    );
                    if b < n_vis {
                        let lo = b * block_ratio;
                        row[lo..lo + block_ratio].fill(0.0);
                    }
                }
                if select_tail {
                    let tail_start = n_vis * block_ratio;
                    if tail_start < end {
                        row[tail_start..end].fill(0.0);
                    }
                }
            }
        }
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_msa_indexer<const CAPPED: bool>(
        &self,
        cx: ExecCtx<'_>,
        op: &Op,
    ) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let Op::MsaIndexer {
            q,
            k_cache,
            dst,
            rows,
            kv_len,
            n_head,
            head_dim,
            block_size,
            top_k,
            local_blocks,
            pos,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::MsaIndexer` here")
        };
        let (n_blk, _) = infr_core::graph::check_msa_indexer(g, op)
            .map_err(|e| self.refuse(format!("cpu {e}")))?;
        let (rows, kv_len, nh, hd, blk, top_k, local, pos) = (
            rows as usize,
            kv_len as usize,
            n_head as usize,
            head_dim as usize,
            block_size as usize,
            top_k as usize,
            local_blocks as usize,
            pos as usize,
        );
        let qs = &vals[q.0 as usize];
        if qs.len() < rows * nh * hd {
            return Err(self.refuse(format!(
                "cpu Op::MsaIndexer: q holds {} elements, need {}",
                qs.len(),
                rows * nh * hd
            )));
        }
        let max_hi = (pos + rows).min(kv_len);
        let n_read = max_hi * hd;
        let kbuf = bound(g, bindings, k_cache)?;
        let kguard = cpu_buf(kbuf).read();
        let ks = dequant_cache_prefix(&kguard, g.desc(k_cache).dtype, n_read);
        drop(kguard);

        let dots = Dots::resolve::<CAPPED>();
        let mut out = vec![0f32; rows * nh * top_k];
        self.pool()
            .for_chunks_mut(&mut out, top_k, 1, &|pair, slots| {
                let ti = pair / nh;
                let h = pair % nh;
                let abs = pos + ti;
                let hi = (abs + 1).min(kv_len);
                let q_th = &qs[(ti * nh + h) * hd..(ti * nh + h + 1) * hd];
                let mut bmax = vec![f32::NEG_INFINITY; n_blk];
                for (b, bm) in bmax.iter_mut().enumerate() {
                    let j0 = b * blk;
                    if j0 >= hi {
                        break;
                    }
                    let j1 = ((b + 1) * blk).min(hi);
                    let mut mx = f32::NEG_INFINITY;
                    for j in j0..j1 {
                        mx = mx.max(dots.dot(q_th, &ks[j * hd..(j + 1) * hd]));
                    }
                    *bm = mx;
                }
                if local > 0 && hi > 0 {
                    let cur_blk = abs / blk;
                    for l in 0..local {
                        if let Some(b) = cur_blk.checked_sub(l)
                            && b < n_blk
                        {
                            bmax[b] += 1e30_f32;
                        }
                    }
                }
                indexer::select_top_k(&bmax, slots);
            });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_compress_pool(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, dots, .. } = cx;
        let Op::CompressPool {
            values,
            scores,
            dst,
            blocks,
            window,
            n_embd,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::CompressPool` here")
        };
        let (blocks, window, ne) = (blocks as usize, window as usize, n_embd as usize);
        ensure!(
            window >= 1 && ne >= 1,
            "cpu Op::CompressPool: window {window} / n_embd {ne} — a block pools at \
                 least one row of at least one channel"
        );
        let vs = &vals[values.0 as usize];
        let ss = &vals[scores.0 as usize];
        let need = blocks * window * ne;
        ensure!(
            vs.len() >= need && ss.len() >= need,
            "cpu Op::CompressPool: values {} / scores {} too small for blocks \
                 {blocks}, window {window}, n_embd {ne} (needs {need})",
            vs.len(),
            ss.len(),
        );
        let mut out = rc.zeroed(blocks * ne);
        // One chunk per block. Within it every pass walks the window rows in order and
        // the channels contiguously, so the softmax reduces over the STRIDED window
        // axis without ever transposing the slab — the two `ggml_cont`s the reference
        // pays for its permutes.
        self.pool().for_chunks_mut(&mut out, ne, 1, &|b, o| {
            let vb = &vs[b * window * ne..][..window * ne];
            let sb = &ss[b * window * ne..][..window * ne];
            let mut m = vec![f32::NEG_INFINITY; ne];
            for row in sb.chunks_exact(ne) {
                for (m, &s) in m.iter_mut().zip(row) {
                    *m = m.max(s);
                }
            }
            let mut den = vec![0f32; ne];
            let mut es = vec![0f32; ne];
            for (vr, sr) in vb.chunks_exact(ne).zip(sb.chunks_exact(ne)) {
                for ((e, &m), &s) in es.iter_mut().zip(m.iter()).zip(sr) {
                    *e = s - m;
                }
                math::exp_slice(&mut es);
                for (d, &e) in den.iter_mut().zip(es.iter()) {
                    *d += e;
                }
                dots.mul_add_into(o, vr, &es);
            }
            for ((o, &d), &m) in o.iter_mut().zip(den.iter()).zip(m.iter()) {
                // An all-`-inf` window is `0/0` (`s - m` is `NaN` for every lane): the
                // op defines it as 0.0 on every backend — see `Op::CompressPool`.
                *o = if m == f32::NEG_INFINITY { 0.0 } else { *o / d };
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_index_pool(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::IndexPool {
            k_cache,
            pool_idxs,
            ape,
            dst,
            n_pool,
            kpool,
            n_embd,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::IndexPool` here")
        };
        let (n_pool, kpool, ne) = (n_pool as usize, kpool as usize, n_embd as usize);
        ensure!(
            kpool >= 1 && ne >= 1,
            "cpu Op::IndexPool: kpool ({kpool}) and n_embd ({ne}) must be >= 1"
        );
        let pidxs_f = &vals[pool_idxs.0 as usize];
        let need_idxs = n_pool * kpool;
        ensure!(
            pidxs_f.len() >= need_idxs,
            "cpu Op::IndexPool: pool_idxs holds {} entries, need {need_idxs}",
            pidxs_f.len()
        );
        let aps = weight(ape)?;
        ensure!(
            aps.len() >= kpool * ne,
            "cpu Op::IndexPool: ape holds {} entries, need {}",
            aps.len(),
            kpool * ne
        );
        let row_w = 2 * ne;
        let cap_rows = g.desc(k_cache).numel() / row_w;
        let mut idxs = Vec::with_capacity(need_idxs);
        let mut max_row = 0usize;
        for &raw in &pidxs_f[..need_idxs] {
            let r = checked_row_index(raw, cap_rows, "cpu Op::IndexPool pool_idxs")
                .map_err(infr_core::error::Error::backend)?;
            max_row = max_row.max(r);
            idxs.push(r);
        }
        let mut out = rc.zeroed(n_pool * ne);
        if n_pool > 0 {
            let kbuf = bound(g, bindings, k_cache)?;
            let kguard = cpu_buf(kbuf).read();
            let kdt = g.desc(k_cache).dtype;
            let wide_cache = dequant_cache_prefix(&kguard, kdt, (max_row + 1) * row_w);
            self.pool().for_chunks_mut(&mut out, ne, 1, &|p, o| {
                let mut m_max = vec![f32::NEG_INFINITY; ne];
                for m in 0..kpool {
                    let row = idxs[p * kpool + m];
                    let pg = &wide_cache[row * row_w + ne..][..ne];
                    let ap = &aps[m * ne..][..ne];
                    for c in 0..ne {
                        m_max[c] = m_max[c].max(pg[c] + ap[c]);
                    }
                }
                let mut den = vec![0.0f32; ne];
                let mut exps = vec![0.0f32; kpool * ne];
                for m in 0..kpool {
                    let row = idxs[p * kpool + m];
                    let pg = &wide_cache[row * row_w + ne..][..ne];
                    let ap = &aps[m * ne..][..ne];
                    let erow = &mut exps[m * ne..][..ne];
                    for c in 0..ne {
                        erow[c] = (pg[c] + ap[c]) - m_max[c];
                    }
                    math::exp_slice(erow);
                    for c in 0..ne {
                        den[c] += erow[c];
                    }
                }
                o.fill(0.0);
                for m in 0..kpool {
                    let row = idxs[p * kpool + m];
                    let pv = &wide_cache[row * row_w..][..ne];
                    let erow = &exps[m * ne..][..ne];
                    for c in 0..ne {
                        o[c] += (erow[c] / den[c]) * pv[c];
                    }
                }
            });
        }
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_index_pool_select<const CAPPED: bool>(
        &self,
        cx: ExecCtx<'_>,
        op: &Op,
    ) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::IndexPoolSelect {
            q,
            k_pooled,
            weights,
            pool_mask,
            pool_idxs,
            tail_idxs,
            dst,
            rows,
            kv_len,
            n_pool,
            kpool,
            n_head,
            head_dim,
            n_top_pool,
            scale,
            pos,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::IndexPoolSelect` here")
        };
        let (rows, kv_len, n_pool, kpool, nh, hd, n_top_pool, pos) = (
            rows as usize,
            kv_len as usize,
            n_pool as usize,
            kpool as usize,
            n_head as usize,
            head_dim as usize,
            n_top_pool as usize,
            pos as usize,
        );
        ensure!(
            n_pool >= 1 && kpool >= 1 && nh >= 1 && hd >= 1 && kv_len >= 1 && n_top_pool >= 1,
            "cpu Op::IndexPoolSelect: invalid zero dimension"
        );
        ensure!(
            n_top_pool <= n_pool,
            "cpu Op::IndexPoolSelect: n_top_pool ({n_top_pool}) exceeds n_pool ({n_pool})"
        );
        let qs = &vals[q.0 as usize];
        let ks = &vals[k_pooled.0 as usize];
        let ws = &vals[weights.0 as usize];
        let pm = &vals[pool_mask.0 as usize];
        let pidxs_f = &vals[pool_idxs.0 as usize];
        ensure!(
            qs.len() >= rows * nh * hd
                && ks.len() >= n_pool * hd
                && ws.len() >= rows * nh
                && pm.len() >= rows * n_pool
                && pidxs_f.len() >= n_pool * kpool,
            "cpu Op::IndexPoolSelect: operand buffer too small"
        );
        let mut pidxs = Vec::with_capacity(n_pool * kpool);
        for &raw in &pidxs_f[..n_pool * kpool] {
            pidxs.push(
                checked_row_index(raw, kv_len, "cpu Op::IndexPoolSelect pool_idxs")
                    .map_err(infr_core::error::Error::backend)?,
            );
        }
        let tidxs = tail_idxs
            .map(|id| {
                let raw_t = &vals[id.0 as usize];
                ensure!(
                    raw_t.len() >= rows * kpool,
                    "cpu Op::IndexPoolSelect: tail_idxs holds {} entries, need {}",
                    raw_t.len(),
                    rows * kpool
                );
                let mut out = Vec::with_capacity(rows * kpool);
                for &raw in &raw_t[..rows * kpool] {
                    out.push(
                        checked_row_index(raw, kv_len, "cpu Op::IndexPoolSelect tail_idxs")
                            .map_err(infr_core::error::Error::backend)?,
                    );
                }
                Ok::<_, infr_core::error::Error>(out)
            })
            .transpose()?;

        let his = vec![n_pool; rows];
        let buf = rc.for_overwrite(n_pool * rows);
        let sc = indexer::score::<CAPPED>(
            self.pool(),
            buf,
            qs,
            ws,
            indexer::Keys::F32(ks),
            nh,
            hd,
            scale,
            &his,
        );
        let mut out = rc.for_overwrite(rows * kv_len);
        self.pool()
            .for_chunks_mut(&mut out, kv_len, 1, &|ti, dst_row| {
                dst_row.fill(f32::NEG_INFINITY);
                let mut row_scores = Vec::with_capacity(n_pool);
                for p in 0..n_pool {
                    row_scores.push(sc[p * rows + ti] + pm[ti * n_pool + p]);
                }
                let mut top_slots = vec![0.0f32; n_top_pool];
                indexer::select_top_k(&row_scores, &mut top_slots);
                let causal_end = (pos + ti + 1).min(kv_len);
                for slot in top_slots {
                    let p = slot.to_bits() as usize;
                    if row_scores[p] > f32::NEG_INFINITY {
                        for m in 0..kpool {
                            let c = pidxs[p * kpool + m];
                            if c < causal_end {
                                dst_row[c] = 0.0;
                            }
                        }
                    }
                }
                if let Some(ref ts) = tidxs {
                    for m in 0..kpool {
                        let c = ts[ti * kpool + m];
                        if c < causal_end {
                            dst_row[c] = 0.0;
                        }
                    }
                }
            });
        rc.give(sc);
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_core::backend::{Backend, Bindings, BufferUsage};
    use infr_core::graph::{Graph, Op};
    use infr_core::tensor::{DType, TensorDesc};

    #[test]
    fn topk_mask_expands_selected_blocks_keeps_tail_and_ignores_ineligible_fill() {
        // kv_len = 11 tokens with block_ratio = 4 -> n_blocks = 2 (blocks 0: [0..4), 1: [4..8)),
        // plus incomplete tail positions [8..11). Test 4 query rows starting at pos = 7:
        // - row 0 (abs=7): n_vis = 2, end = 8  (tail empty)
        // - row 1 (abs=8): n_vis = 2, end = 9  (tail [8..9))
        // - row 2 (abs=9): n_vis = 2, end = 10 (tail [8..10))
        // - row 3 (abs=10): n_vis = 2, end = 11 (tail [8..11))
        let be = CpuBackend::new();
        let mut g = Graph::new();
        let idx = g.input(TensorDesc::new(vec![4, 1], DType::F32));
        let dst = g.output(TensorDesc::new(vec![4, 11], DType::F32));
        g.push(Op::TopkMask {
            idx,
            dst,
            rows: 4,
            kv_len: 11,
            top_k: 1,
            block_ratio: 4,
            pos: 7,
            select_tail: true,
        });
        let plan = be.compile(&g).expect("compile");
        let ib = be
            .alloc(4 * 4, BufferUsage::Activations)
            .expect("alloc idx");
        let ob = be
            .alloc(4 * 11 * 4, BufferUsage::Readback)
            .expect("alloc dst");
        be.upload(ib.as_ref(), bytemuck::cast_slice(&[1u32, 0, 1, 0]))
            .expect("upload idx");
        let mut bindings = Bindings::new();
        bindings.bind(idx, ib.as_ref());
        bindings.bind(dst, ob.as_ref());
        be.execute(plan.as_ref(), &bindings).expect("execute");
        let mut bytes = vec![0u8; 4 * 11 * 4];
        be.download(ob.as_ref(), &mut bytes).expect("download");
        let out: &[f32] = bytemuck::cast_slice(&bytes);

        let check_row = |t: usize, kept: &[usize]| {
            let row = &out[t * 11..(t + 1) * 11];
            for (j, &v) in row.iter().enumerate() {
                if kept.contains(&j) {
                    assert_eq!(v, 0.0, "row {t} col {j} should be unmasked");
                } else {
                    assert_eq!(v, f32::NEG_INFINITY, "row {t} col {j} should be -inf");
                }
            }
        };
        check_row(0, &[4, 5, 6, 7]);
        check_row(1, &[0, 1, 2, 3, 8]);
        check_row(2, &[4, 5, 6, 7, 8, 9]);
        check_row(3, &[0, 1, 2, 3, 8, 9, 10]);
    }

    #[test]
    fn topk_mask_with_block_ratio_skips_blocks_past_n_vis() {
        // kv_len = 9, block_ratio = 4 (n_blocks = 2), pos = 2, rows = 3:
        // - row 0 (abs=2): n_vis = 0 -> selected block 0 ignored, tail [0..3) unmasked
        // - row 1 (abs=3): n_vis = 1 -> selected block 1 ignored (1 >= n_vis), block 0 not selected -> wait:
        //   if indexer selected [1] (ineligible), 1 >= n_vis (1) stays masked, tail empty!
        //   if indexer selected [0] (eligible), block 0 [0..4) unmasked!
        // - row 2 (abs=4): n_vis = 1 -> block 0 unmasked + tail [4..5)
        let be = CpuBackend::new();
        let mut g = Graph::new();
        let idx = g.input(TensorDesc::new(vec![3, 1], DType::F32));
        let dst = g.output(TensorDesc::new(vec![3, 9], DType::F32));
        g.push(Op::TopkMask {
            idx,
            dst,
            rows: 3,
            kv_len: 9,
            top_k: 1,
            block_ratio: 4,
            pos: 2,
            select_tail: true,
        });
        let plan = be.compile(&g).expect("compile");
        let ib = be
            .alloc(3 * 4, BufferUsage::Activations)
            .expect("alloc idx");
        let ob = be
            .alloc(3 * 9 * 4, BufferUsage::Readback)
            .expect("alloc dst");
        be.upload(ib.as_ref(), bytemuck::cast_slice(&[0u32, 1, 0]))
            .expect("upload idx");
        let mut bindings = Bindings::new();
        bindings.bind(idx, ib.as_ref());
        bindings.bind(dst, ob.as_ref());
        be.execute(plan.as_ref(), &bindings).expect("execute");
        let mut bytes = vec![0u8; 3 * 9 * 4];
        be.download(ob.as_ref(), &mut bytes).expect("download");
        let out: &[f32] = bytemuck::cast_slice(&bytes);

        let check_row = |t: usize, kept: &[usize]| {
            let row = &out[t * 9..(t + 1) * 9];
            for (j, &v) in row.iter().enumerate() {
                if kept.contains(&j) {
                    assert_eq!(v, 0.0, "row {t} col {j} should be unmasked");
                } else {
                    assert_eq!(v, f32::NEG_INFINITY, "row {t} col {j} should be -inf");
                }
            }
        };
        check_row(0, &[0, 1, 2]);
        check_row(1, &[]);
        check_row(2, &[0, 1, 2, 3, 4]);
    }

    #[test]
    fn topk_mask_with_block_ratio_and_select_tail_false_keeps_tail_masked() {
        let be = CpuBackend::new();
        let mut g = Graph::new();
        let idx = g.input(TensorDesc::new(vec![3, 1], DType::F32));
        let dst = g.output(TensorDesc::new(vec![3, 9], DType::F32));
        g.push(Op::TopkMask {
            idx,
            dst,
            rows: 3,
            kv_len: 9,
            top_k: 1,
            block_ratio: 4,
            pos: 2,
            select_tail: false,
        });
        let plan = be.compile(&g).expect("compile");
        let ib = be
            .alloc(3 * 4, BufferUsage::Activations)
            .expect("alloc idx");
        let ob = be
            .alloc(3 * 9 * 4, BufferUsage::Readback)
            .expect("alloc dst");
        be.upload(ib.as_ref(), bytemuck::cast_slice(&[0u32, 1, 0]))
            .expect("upload idx");
        let mut bindings = Bindings::new();
        bindings.bind(idx, ib.as_ref());
        bindings.bind(dst, ob.as_ref());
        be.execute(plan.as_ref(), &bindings).expect("execute");
        let mut bytes = vec![0u8; 3 * 9 * 4];
        be.download(ob.as_ref(), &mut bytes).expect("download");
        let out: &[f32] = bytemuck::cast_slice(&bytes);

        let check_row = |t: usize, kept: &[usize]| {
            let row = &out[t * 9..(t + 1) * 9];
            for (j, &v) in row.iter().enumerate() {
                if kept.contains(&j) {
                    assert_eq!(v, 0.0, "row {t} col {j} should be unmasked");
                } else {
                    assert_eq!(v, f32::NEG_INFINITY, "row {t} col {j} should be -inf");
                }
            }
        };
        check_row(0, &[]);
        check_row(1, &[]);
        check_row(2, &[0, 1, 2, 3]);
    }

    #[test]
    fn candidate_indexer_pins_newest_block_and_restricts_consumer_selection() {
        // 8 keys in 4 blocks of 2: keys 6,7 have the lowest scores, keys 0..=5 higher,
        // and block 3 (keys 6,7) still gets selected by the source due to the +1e30 pin
        // when pos = 7 (his[0] = 8 -> newest_blk = 3). Consumer then restricts to
        // cand_src blocks {highest_scoring_block, 3}.
        let be = CpuBackend::new();
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![1, 4], DType::F32));
        let k = g.input(TensorDesc::new(vec![8, 4], DType::F32));
        let w = g.input(TensorDesc::new(vec![1, 1], DType::F32));
        let dst_src = g.output(TensorDesc::new(vec![1, 2], DType::I32));
        let cand_dst = g.output(TensorDesc::new(vec![1, 2], DType::I32));
        let dst_con = g.output(TensorDesc::new(vec![1, 3], DType::I32));
        g.push(Op::LightningIndexerCand {
            q,
            k_cache: k,
            weights: w,
            dst: dst_src,
            cand_src: None,
            cand_dst: Some(cand_dst),
            rows: 1,
            kv_len: 8,
            n_head: 1,
            head_dim: 4,
            top_k: 2,
            cand_block_size: 2,
            cand_top_k: 2,
            scale: 1.0,
            pos: 7,
            block_ratio: 1,
        });
        g.push(Op::LightningIndexerCand {
            q,
            k_cache: k,
            weights: w,
            dst: dst_con,
            cand_src: Some(cand_dst),
            cand_dst: None,
            rows: 1,
            kv_len: 8,
            n_head: 1,
            head_dim: 4,
            top_k: 3,
            cand_block_size: 2,
            cand_top_k: 2,
            scale: 1.0,
            pos: 7,
            block_ratio: 1,
        });
        let plan = be.compile(&g).expect("compile");
        let qb = be.alloc(4 * 4, BufferUsage::Activations).unwrap();
        be.upload(qb.as_ref(), bytemuck::cast_slice(&[1.0f32, 0.0, 0.0, 0.0]))
            .unwrap();
        let mut keys = [0.0f32; 8 * 4];
        // Block 0: keys 0,1 score 3, 2; Block 1: keys 2,3 score 5, 1;
        // Block 2: keys 4,5 score 4, 4; Block 3: keys 6,7 score 0.1, 0.2.
        for (j, s) in [3.0, 2.0, 5.0, 1.0, 4.0, 4.0, 0.1, 0.2]
            .into_iter()
            .enumerate()
        {
            keys[j * 4] = s;
        }
        let kb = be.alloc(8 * 4 * 4, BufferUsage::Activations).unwrap();
        be.upload(kb.as_ref(), bytemuck::cast_slice(&keys)).unwrap();
        let wb = be.alloc(4, BufferUsage::Weights).unwrap();
        be.upload(wb.as_ref(), bytemuck::cast_slice(&[1.0f32]))
            .unwrap();
        let o_src = be.alloc(2 * 4, BufferUsage::Readback).unwrap();
        let o_cand = be.alloc(2 * 4, BufferUsage::Readback).unwrap();
        let o_con = be.alloc(3 * 4, BufferUsage::Readback).unwrap();
        let mut b = Bindings::new();
        b.bind(q, qb.as_ref())
            .bind(k, kb.as_ref())
            .bind(w, wb.as_ref())
            .bind(dst_src, o_src.as_ref())
            .bind(cand_dst, o_cand.as_ref())
            .bind(dst_con, o_con.as_ref());
        be.execute(plan.as_ref(), &b).expect("execute");
        let read_i32 = |buf: &dyn Buffer, n: usize| -> Vec<i32> {
            let mut raw = vec![0u8; n * 4];
            be.download(buf, &mut raw).unwrap();
            bytemuck::cast_slice::<u8, i32>(&raw).to_vec()
        };
        assert_eq!(read_i32(o_src.as_ref(), 2), vec![2, 4]);
        // Block 3 pinned (+1e30), block 1 has max score 5.0 > block 2 (4.0) > block 0 (3.0).
        assert_eq!(read_i32(o_cand.as_ref(), 2), vec![3, 1]);
        // Consumer restricts keys to blocks {1, 3} = keys {2, 3, 6, 7}, top 3 by score = [2, 3, 7].
        assert_eq!(read_i32(o_con.as_ref(), 3), vec![2, 3, 7]);
    }

    #[test]
    fn msa_indexer_pools_blocks_forces_local_and_breaks_ties_to_lower_index() {
        let be = CpuBackend::new();
        let mut g = Graph::new();
        // 2 rows (pos = 5, 6), 2 heads, head_dim = 4, block_size = 2, top_k = 2, local_blocks = 1.
        // kv_len = 7 -> n_blk = 4 (blocks 0:[0,1], 1:[2,3], 2:[4,5], 3:[6]).
        let q = g.input(TensorDesc::new(vec![2, 2 * 4], DType::F32));
        let k = g.input(TensorDesc::new(vec![7, 4], DType::F32));
        let dst = g.output(TensorDesc::new(vec![2, 2 * 2], DType::I32));
        g.push(Op::MsaIndexer {
            q,
            k_cache: k,
            dst,
            rows: 2,
            kv_len: 7,
            n_head: 2,
            head_dim: 4,
            block_size: 2,
            top_k: 2,
            local_blocks: 1,
            pos: 5,
        });
        let plan = be.compile(&g).expect("compile");
        // Head 0 queries [1,0,0,0], head 1 queries [0,1,0,0].
        let q_vals = [
            1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, // row 0 (pos=5)
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, // row 1 (pos=6)
        ];
        // Key scores:
        // Block 0 (0,1): head0=(2, 1)->max 2; head1=(5, 1)->max 5
        // Block 1 (2,3): head0=(2, 0)->max 2; head1=(1, 1)->max 1
        // Block 2 (4,5): head0=(0.1, 0.2)->max 0.2; head1=(0.3, 0.4)->max 0.4
        // Block 3 (6):   head0=(-1)->max -1; head1=(-2)->max -2
        let k_vals = [
            2.0f32, 5.0, 0.0, 0.0, // 0
            1.0, 1.0, 0.0, 0.0, // 1
            2.0, 1.0, 0.0, 0.0, // 2
            0.0, 1.0, 0.0, 0.0, // 3
            0.1, 0.3, 0.0, 0.0, // 4
            0.2, 0.4, 0.0, 0.0, // 5
            -1.0, -2.0, 0.0, 0.0, // 6
        ];
        let qb = be
            .alloc(q_vals.len() * 4, BufferUsage::Activations)
            .unwrap();
        let kb = be
            .alloc(k_vals.len() * 4, BufferUsage::Activations)
            .unwrap();
        let ob = be.alloc(2 * 2 * 2 * 4, BufferUsage::Readback).unwrap();
        be.upload(qb.as_ref(), bytemuck::cast_slice(&q_vals))
            .unwrap();
        be.upload(kb.as_ref(), bytemuck::cast_slice(&k_vals))
            .unwrap();
        let mut b = Bindings::new();
        b.bind(q, qb.as_ref())
            .bind(k, kb.as_ref())
            .bind(dst, ob.as_ref());
        be.execute(plan.as_ref(), &b).expect("execute");
        let mut raw = vec![0u8; 2 * 2 * 2 * 4];
        be.download(ob.as_ref(), &mut raw).unwrap();
        let got: &[i32] = bytemuck::cast_slice(&raw);
        // Row 0 (pos=5 -> local block 2):
        //   head 0: block 2 forced (+1e30), tie between block 0 (2.0) and block 1 (2.0) -> lower index 0!
        //   head 1: block 2 forced (+1e30), best remaining is block 0 (5.0).
        // Row 1 (pos=6 -> local block 3):
        //   head 0: block 3 forced (+1e30), tie between block 0 and block 1 -> 0!
        //   head 1: block 3 forced (+1e30), best remaining is block 0 (5.0).
        assert_eq!(got, &[2, 0, 2, 0, 3, 0, 3, 0]);
    }

    #[test]
    fn index_pool_and_select_pools_keys_skips_masked_pools_and_keeps_tail() {
        // 6 cache rows, 2-row pools (pool 0: [0, 1], pool 1: [2, 3], pool 2: [4, 5]), n_embd=2,
        // 1 indexer head. Write packed [value | gate] into F16 k_cache, pool via IndexPool, and
        // run IndexPoolSelect for 2 query rows starting at pos = 4 (abs = 4, 5).
        // Row 0 (pos=4): only pool 0 visible in pool_mask ([0, -inf, -inf]), tail = [4, 4]
        //   -> selects pool 0 ([0, 1]) + tail ([4]) + skips -inf pool picks + causal c <= 4.
        // Row 1 (pos=5): pools 0 and 1 visible ([0, 0, -inf]), pool 1 scores higher,
        //   n_top_pool = 1, tail = [4, 5] -> selects pool 1 ([2, 3]) + tail ([4, 5]).
        let be = CpuBackend::new();
        let mut g = Graph::new();
        let k_cache = g.input(TensorDesc::new(vec![6, 4], DType::F16));
        let pool_idxs = g.input(TensorDesc::new(vec![3, 2], DType::I32));
        let ape = g.weight(TensorDesc::new(vec![2, 2], DType::F32));
        let pooled = g.output(TensorDesc::new(vec![3, 2], DType::F32));
        let q = g.input(TensorDesc::new(vec![2, 1, 2], DType::F32));
        let weights = g.input(TensorDesc::new(vec![2, 1], DType::F32));
        let pool_mask = g.input(TensorDesc::new(vec![2, 3], DType::F32));
        let tail_idxs = g.input(TensorDesc::new(vec![2, 2], DType::I32));
        let sel = g.output(TensorDesc::new(vec![2, 6], DType::F32));

        g.push(Op::IndexPool {
            k_cache,
            pool_idxs,
            ape,
            dst: pooled,
            n_pool: 3,
            kpool: 2,
            n_embd: 2,
        });
        g.push(Op::IndexPoolSelect {
            q,
            k_pooled: pooled,
            weights,
            pool_mask,
            pool_idxs,
            tail_idxs: Some(tail_idxs),
            dst: sel,
            rows: 2,
            kv_len: 6,
            n_pool: 3,
            kpool: 2,
            n_head: 1,
            head_dim: 2,
            n_top_pool: 1,
            scale: 1.0,
            pos: 4,
        });

        let plan = be.compile(&g).expect("compile");
        let kv_f32: [f32; 6 * 4] = [
            // row 0..5: [v0, v1, g0, g1]
            1.0, 0.0, 0.0, 0.0, // row 0
            3.0, 2.0, 0.0, 0.0, // row 1 -> uniform softmax pool 0 => [2.0, 1.0]
            10.0, 0.0, 0.0, 0.0, // row 2
            10.0, 4.0, 0.0, 0.0, // row 3 -> pool 1 => [10.0, 2.0]
            0.0, 0.0, 0.0, 0.0, // row 4
            0.0, 0.0, 0.0, 0.0, // row 5
        ];
        let kv_f16: Vec<u16> = kv_f32
            .iter()
            .map(|&v| half::f16::from_f32(v).to_bits())
            .collect();
        let kb = be
            .alloc(kv_f16.len() * 2, BufferUsage::Activations)
            .unwrap();
        be.upload(kb.as_ref(), bytemuck::cast_slice(&kv_f16))
            .unwrap();
        let pib = be.alloc(6 * 4, BufferUsage::Activations).unwrap();
        be.upload(pib.as_ref(), bytemuck::cast_slice(&[0i32, 1, 2, 3, 4, 5]))
            .unwrap();
        let ab = be.alloc(4 * 4, BufferUsage::Weights).unwrap();
        be.upload(ab.as_ref(), bytemuck::cast_slice(&[0.0f32; 4]))
            .unwrap();
        let pb = be.alloc(6 * 4, BufferUsage::Readback).unwrap();
        let qb = be.alloc(4 * 4, BufferUsage::Activations).unwrap();
        be.upload(qb.as_ref(), bytemuck::cast_slice(&[1.0f32, 0.0, 1.0, 0.0]))
            .unwrap();
        let wb = be.alloc(2 * 4, BufferUsage::Activations).unwrap();
        be.upload(wb.as_ref(), bytemuck::cast_slice(&[1.0f32, 1.0]))
            .unwrap();
        let pmb = be.alloc(6 * 4, BufferUsage::Activations).unwrap();
        be.upload(
            pmb.as_ref(),
            bytemuck::cast_slice(&[
                0.0f32,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                0.0,
                0.0,
                f32::NEG_INFINITY,
            ]),
        )
        .unwrap();
        let tib = be.alloc(4 * 4, BufferUsage::Activations).unwrap();
        be.upload(tib.as_ref(), bytemuck::cast_slice(&[4i32, 4, 4, 5]))
            .unwrap();
        let sb = be.alloc(12 * 4, BufferUsage::Readback).unwrap();

        let mut b = Bindings::new();
        b.bind(k_cache, kb.as_ref())
            .bind(pool_idxs, pib.as_ref())
            .bind(ape, ab.as_ref())
            .bind(pooled, pb.as_ref())
            .bind(q, qb.as_ref())
            .bind(weights, wb.as_ref())
            .bind(pool_mask, pmb.as_ref())
            .bind(tail_idxs, tib.as_ref())
            .bind(sel, sb.as_ref());
        be.execute(plan.as_ref(), &b).expect("execute");

        let mut p_bytes = vec![0u8; 6 * 4];
        be.download(pb.as_ref(), &mut p_bytes).unwrap();
        let pooled_out: &[f32] = bytemuck::cast_slice(&p_bytes);
        assert_eq!(pooled_out, &[2.0, 1.0, 10.0, 2.0, 0.0, 0.0]);

        let mut s_bytes = vec![0u8; 12 * 4];
        be.download(sb.as_ref(), &mut s_bytes).unwrap();
        let sel_out: &[f32] = bytemuck::cast_slice(&s_bytes);
        let check_row = |t: usize, kept: &[usize]| {
            for c in 0..6 {
                let got = sel_out[t * 6 + c];
                if kept.contains(&c) {
                    assert_eq!(got, 0.0, "row {t} col {c}");
                } else {
                    assert_eq!(got, f32::NEG_INFINITY, "row {t} col {c}");
                }
            }
        };
        check_row(0, &[0, 1, 4]);
        check_row(1, &[2, 3, 4, 5]);
    }

    /// Chunking query rows in `Op::LightningIndexer` and `Op::LightningIndexerCand` to keep the
    /// score buffer within `indexer_score_bytes` gives the exact bits of an unchunked run across
    /// F16 and F32 key caches, V3.2 (`block_ratio = 1`) and V4 (`block_ratio = 4`) geometries, and
    /// both candidate-producing and candidate-consuming modes.
    #[test]
    fn lightning_indexer_chunked_score_buffer_matches_unchunked_bitwise() {
        let (rows, nh, hd, top_k) = (9usize, 5usize, 32usize, 6usize);
        let q: Vec<f32> = (0..rows * nh * hd)
            .map(|i| (((i * 31 + 7) % 97) as f32 - 48.0) / 35.0)
            .collect();
        let ws: Vec<f32> = (0..rows * nh)
            .map(|i| (((i * 19 + 3) % 53) as f32 - 20.0) / 25.0)
            .collect();

        for (kdt, block_ratio, kv_len, pos) in [
            (DType::F16, 1usize, 48usize, 39usize),
            (DType::F32, 1usize, 48usize, 39usize),
            (DType::F16, 4usize, 24usize, 52usize),
        ] {
            let k_f32: Vec<f32> = (0..kv_len * hd)
                .map(|i| (((i * 23 + 11) % 89) as f32 - 44.0) / 30.0)
                .collect();
            let k_bytes: Vec<u8> = match kdt {
                DType::F16 => k_f32
                    .iter()
                    .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                    .collect(),
                DType::F32 => bytemuck::cast_slice(&k_f32).to_vec(),
                _ => unreachable!(),
            };

            let run_plain = |budget: usize| -> Vec<u32> {
                let mut be = CpuBackend::new();
                be.indexer_score_bytes = budget;
                let mut g = Graph::new();
                let qt = g.input(TensorDesc::new(vec![rows, nh * hd], DType::F32));
                let kt = g.input(TensorDesc::new(vec![kv_len, hd], kdt));
                let wt = g.input(TensorDesc::new(vec![rows, nh], DType::F32));
                let dst = g.output(TensorDesc::new(vec![rows, top_k], DType::F32));
                g.push(Op::LightningIndexer {
                    q: qt,
                    k_cache: kt,
                    weights: wt,
                    dst,
                    rows: rows as u32,
                    kv_len: kv_len as u32,
                    n_head: nh as u32,
                    head_dim: hd as u32,
                    top_k: top_k as u32,
                    scale: 0.25,
                    pos: pos as u32,
                    block_ratio: block_ratio as u32,
                });
                let plan = be.compile(&g).unwrap();
                let up = |b: &[u8]| {
                    let buf = be.alloc(b.len(), BufferUsage::Activations).unwrap();
                    be.upload(buf.as_ref(), b).unwrap();
                    buf
                };
                let (qb, kb, wb) = (
                    up(bytemuck::cast_slice(&q)),
                    up(&k_bytes),
                    up(bytemuck::cast_slice(&ws)),
                );
                let ob = be.alloc(rows * top_k * 4, BufferUsage::Readback).unwrap();
                let mut bind = Bindings::new();
                bind.bind(qt, qb.as_ref())
                    .bind(kt, kb.as_ref())
                    .bind(wt, wb.as_ref())
                    .bind(dst, ob.as_ref());
                be.execute(plan.as_ref(), &bind).unwrap();
                let mut out = vec![0u32; rows * top_k];
                be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut out))
                    .unwrap();
                out
            };

            let unchunked = run_plain(usize::MAX);
            // Budget for ~2 rows at a time (2 * kv_len * 4 bytes) and 1 row at a time (1 byte).
            for budget in [2 * kv_len * 4, 1] {
                let chunked = run_plain(budget);
                assert_eq!(
                    chunked, unchunked,
                    "Op::LightningIndexer mismatch for kdt={kdt:?} ratio={block_ratio} budget={budget}"
                );
            }
        }

        // Also exercise Op::LightningIndexerCand (producer + consumer chained) with chunking.
        let (kv_len, pos, block_ratio, bs, cand_top_k) = (32usize, 23usize, 1usize, 4usize, 3usize);
        let k_f32: Vec<f32> = (0..kv_len * hd)
            .map(|i| (((i * 29 + 5) % 83) as f32 - 41.0) / 30.0)
            .collect();
        let run_cand = |budget: usize| -> (Vec<u32>, Vec<u32>, Vec<u32>) {
            let mut be = CpuBackend::new();
            be.indexer_score_bytes = budget;
            let mut g = Graph::new();
            let qt = g.input(TensorDesc::new(vec![rows, nh * hd], DType::F32));
            let kt = g.input(TensorDesc::new(vec![kv_len, hd], DType::F32));
            let wt = g.input(TensorDesc::new(vec![rows, nh], DType::F32));
            let dst1 = g.output(TensorDesc::new(vec![rows, top_k], DType::F32));
            let cand = g.output(TensorDesc::new(vec![rows, cand_top_k], DType::F32));
            let dst2 = g.output(TensorDesc::new(vec![rows, top_k], DType::F32));
            g.push(Op::LightningIndexerCand {
                q: qt,
                k_cache: kt,
                weights: wt,
                dst: dst1,
                cand_src: None,
                cand_dst: Some(cand),
                rows: rows as u32,
                kv_len: kv_len as u32,
                n_head: nh as u32,
                head_dim: hd as u32,
                top_k: top_k as u32,
                cand_block_size: bs as u32,
                cand_top_k: cand_top_k as u32,
                scale: 0.25,
                pos: pos as u32,
                block_ratio: block_ratio as u32,
            });
            g.push(Op::LightningIndexerCand {
                q: qt,
                k_cache: kt,
                weights: wt,
                dst: dst2,
                cand_src: Some(cand),
                cand_dst: None,
                rows: rows as u32,
                kv_len: kv_len as u32,
                n_head: nh as u32,
                head_dim: hd as u32,
                top_k: top_k as u32,
                cand_block_size: bs as u32,
                cand_top_k: cand_top_k as u32,
                scale: 0.25,
                pos: pos as u32,
                block_ratio: block_ratio as u32,
            });
            let plan = be.compile(&g).unwrap();
            let up = |xs: &[f32]| {
                let buf = be.alloc(xs.len() * 4, BufferUsage::Activations).unwrap();
                be.upload(buf.as_ref(), bytemuck::cast_slice(xs)).unwrap();
                buf
            };
            let (qb, kb, wb) = (up(&q), up(&k_f32), up(&ws));
            let o1 = be.alloc(rows * top_k * 4, BufferUsage::Readback).unwrap();
            let oc = be
                .alloc(rows * cand_top_k * 4, BufferUsage::Readback)
                .unwrap();
            let o2 = be.alloc(rows * top_k * 4, BufferUsage::Readback).unwrap();
            let mut bind = Bindings::new();
            bind.bind(qt, qb.as_ref())
                .bind(kt, kb.as_ref())
                .bind(wt, wb.as_ref())
                .bind(dst1, o1.as_ref())
                .bind(cand, oc.as_ref())
                .bind(dst2, o2.as_ref());
            be.execute(plan.as_ref(), &bind).unwrap();
            let dl = |buf: &dyn Buffer, n: usize| {
                let mut out = vec![0u32; n];
                be.download(buf, bytemuck::cast_slice_mut(&mut out))
                    .unwrap();
                out
            };
            (
                dl(o1.as_ref(), rows * top_k),
                dl(oc.as_ref(), rows * cand_top_k),
                dl(o2.as_ref(), rows * top_k),
            )
        };

        let unchunked = run_cand(usize::MAX);
        for budget in [2 * kv_len * 4, 1] {
            assert_eq!(
                run_cand(budget),
                unchunked,
                "Op::LightningIndexerCand mismatch for budget={budget}"
            );
        }
    }
}
