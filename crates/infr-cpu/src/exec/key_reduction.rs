//! The ops that cut down the keys an attention reads: DeepSeek's lightning indexer, the score
//! mask of its top-k and the V4 compressor's pooling.

use super::*;

impl CpuBackend {
    pub(super) fn op_lightning_indexer<const CAPPED: bool>(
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
        ensure!(
            block_ratio >= 1,
            "cpu Op::LightningIndexer: block_ratio 0 — a key covers at least one \
                 position"
        );
        let (rows, kv_len, nh, hd, top_k, pos, block_ratio) = (
            rows as usize,
            kv_len as usize,
            n_head as usize,
            head_dim as usize,
            top_k as usize,
            pos as usize,
            block_ratio as usize,
        );
        ensure!(
            kv_len > 0 && top_k > 0,
            "cpu Op::LightningIndexer: kv_len {kv_len} / top_k {top_k} — an indexer \
                 over no keys selects nothing; the caller skips it (and its TopkMask)"
        );
        ensure!(
            top_k <= kv_len,
            "cpu Op::LightningIndexer: top_k {top_k} exceeds kv_len {kv_len} — there \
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
            "cpu Op::LightningIndexer: indexer cache holds {cap_rows} rows but kv_len \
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
        let n_read = his.iter().copied().max().unwrap_or(0) * hd;
        let kdt = g.desc(k_cache).dtype;
        let wide_keys;
        let keys = if kdt == DType::F16 {
            use half::slice::HalfBitsSliceExt;
            indexer::Keys::F16(
                bytemuck::cast_slice::<u8, u16>(&kguard)[..n_read].reinterpret_cast(),
            )
        } else {
            wide_keys = dequant_cache_prefix(&kguard, kdt, n_read);
            indexer::Keys::F32(&wide_keys)
        };
        // Split across the pool by keys, so that one decode row scores on every core.
        // `rows × keys` f32, in a buffer an earlier op of this execute freed when one
        // fits (the previous CSA layer's scores, given back below).
        let buf = rc.for_overwrite(his.iter().copied().max().unwrap_or(0) * rows);
        let sc = indexer::score::<CAPPED>(self.pool(), buf, qs, ws, keys, nh, hd, scale, &his);
        let mut out = vec![0f32; rows * top_k];
        let tap = indexer_tap::active().then(|| std::sync::Mutex::new(Vec::new()));
        self.pool()
            .for_chunks_mut(&mut out, top_k, 1, &|ti, slots| {
                let row: Vec<f32> = (0..his[ti]).map(|j| sc[j * rows + ti]).collect();
                indexer::select_top_k(&row, slots);
                if let Some(tap) = &tap {
                    tap.lock().expect("indexer tap lock").push((ti, row));
                }
            });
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
        rc.give(sc);
        rc.set(vals, dst.0 as usize, out);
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
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::TopkMask` here")
        };
        ensure!(
            block_ratio >= 1,
            "cpu Op::TopkMask: block_ratio 0 — a key covers at least one position"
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
                let tail_start = n_vis * block_ratio;
                if tail_start < end {
                    row[tail_start..end].fill(0.0);
                }
            }
        }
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
}
