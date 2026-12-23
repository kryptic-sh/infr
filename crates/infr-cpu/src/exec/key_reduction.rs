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
        assert!(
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
        assert!(
            kv_len > 0 && top_k > 0,
            "cpu Op::LightningIndexer: kv_len {kv_len} / top_k {top_k} — an indexer \
                 over no keys selects nothing; the caller skips it (and its TopkMask)"
        );
        assert!(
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
        let kbuf = bindings
            .get(k_cache)
            .expect("cpu backend: unbound indexer k_cache");
        let kguard = cpu_buf(kbuf).read();
        let cap_rows = g.desc(k_cache).numel() / hd.max(1);
        assert!(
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
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::TopkMask` here")
        };
        assert!(
            kv_len > 0 && top_k > 0,
            "cpu Op::TopkMask: kv_len {kv_len} / top_k {top_k} — a mask over no keys \
                 selects nothing; the caller skips it"
        );
        let (rows, kv_len, top_k) = (rows as usize, kv_len as usize, top_k as usize);
        let ids = &vals[idx.0 as usize];
        // `rows × kv_len`: the previous CSA layer's mask buffer when one is free.
        let mut out = rc.for_overwrite(rows * kv_len);
        out.fill(f32::NEG_INFINITY);
        for (t, row) in out.chunks_exact_mut(kv_len).enumerate() {
            for s in 0..top_k {
                // i32 index carried as a u32 bit pattern in the f32 slot — the
                // convention `Op::LightningIndexer` writes and `Op::Argmax` uses.
                let j = ids[t * top_k + s].to_bits() as usize;
                assert!(
                    j < kv_len,
                    "cpu Op::TopkMask: index {j} at (row {t}, slot {s}) is past \
                         kv_len {kv_len} — the indices did not come from a matching \
                         Op::LightningIndexer"
                );
                row[j] = 0.0;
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
        assert!(
            window >= 1 && ne >= 1,
            "cpu Op::CompressPool: window {window} / n_embd {ne} — a block pools at \
                 least one row of at least one channel"
        );
        let vs = &vals[values.0 as usize];
        let ss = &vals[scores.0 as usize];
        let need = blocks * window * ne;
        assert!(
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
