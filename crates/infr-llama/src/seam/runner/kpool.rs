//! `glm5-next` `kpool` lightning indexer: per-full-MLA-layer raw key and pooling-gate tail
//! rings, softmax-weighted key pooling of completed blocks (`Op::AddBias` for APE +
//! `Op::CompressPool`), `Op::LightningIndexer` over the pooled cache, and `Op::TopkMask` expansion
//! into `Op::Mla::key_bias`.
use super::attention::Lin;
use super::{MixerCtx, f32_2d, f32d};
use crate::Config;
use crate::seam::weights::IndexerW;
use infr_core::graph::{Graph, Op};
use infr_core::tensor::{DType, TensorDesc, TensorId};

/// Bytes one `rows × kv_len` f32 mask buffer of a `kpool` layer may take in a prefill chunk.
const KPOOL_PREFILL_MASK_BYTES: usize = 64 << 20;

/// Maximum prefill chunk height starting at `start` so the `kpool` bias `[rows, start + rows]`
/// stays within [`KPOOL_PREFILL_MASK_BYTES`].
pub(super) fn prefill_chunk_rows(c: &Config, start: usize, max_rows: usize) -> usize {
    if !(c.glm5_next && c.indexer_kpool > 0) {
        return max_rows;
    }
    let bytes = |rows: usize| rows * (start + rows) * std::mem::size_of::<f32>();
    let (mut lo, mut hi) = (1, max_rows.max(1));
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if bytes(mid) <= KPOOL_PREFILL_MASK_BYTES {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

struct KpoolCommit {
    blocks: u32,
    first_block: u32,
    read_idx: TensorId,
    src_k: TensorId,
    src_g: TensorId,
    win_k: TensorId,
    win_g: TensorId,
    pooled_new: TensorId,
}

struct KpoolSelect {
    n_blocks: u32,
    top_k: u32,
    q: TensorId,
    weights: TensorId,
    top_k_idx: TensorId,
    bias: TensorId,
}

struct KpoolEmptyMask {
    idx: TensorId,
    bias: TensorId,
}

/// Shared per-graph state and scratch for every `glm5-next` full `kpool` indexer layer.
pub(super) struct KpoolTier {
    kpool: usize,
    idx_dim: usize,
    idx_nh: usize,
    ik: TensorId,
    ig: TensorId,
    persist_src_row: u32,
    persist_dst_row: u32,
    persist_count: u32,
    commit: Option<KpoolCommit>,
    select: Option<KpoolSelect>,
    empty_mask: Option<KpoolEmptyMask>,
}

impl KpoolTier {
    /// Plan block commits, tail persistence, and top-k selection for
    /// `[start_pos .. start_pos + batch)`.
    pub(super) fn new(
        g: &mut Graph,
        c: &Config,
        start_pos: usize,
        batch: usize,
        step_i32: &mut Vec<(TensorId, Vec<i32>)>,
    ) -> Self {
        let kpool = c.indexer_kpool;
        let idx_dim = c.indexer_head_size;
        let idx_nh = c.indexer_n_head;
        let end_pos = start_pos + batch;
        let first_block = start_pos / kpool;
        let end_block = end_pos / kpool;
        let n_commit = end_block - first_block;

        let tail_start = end_block * kpool;
        let persist_start = tail_start.max(start_pos);
        let persist_count = end_pos - persist_start;
        let persist_src_row = (persist_start - start_pos) as u32;
        let persist_dst_row = (persist_start % kpool) as u32;

        let ik = g.internal(f32_2d(batch, idx_dim));
        let ig = g.internal(f32_2d(batch, idx_dim));

        let commit = (n_commit > 0).then(|| {
            let mut read_idxs = Vec::with_capacity(n_commit * kpool);
            for b in first_block..end_block {
                for m in 0..kpool {
                    let p = b * kpool + m;
                    let src_row = if p >= start_pos {
                        kpool + (p - start_pos)
                    } else {
                        p % kpool
                    };
                    read_idxs.push(src_row as i32);
                }
            }
            let read_idx = g.input(TensorDesc::new(vec![read_idxs.len()], DType::I32));
            step_i32.push((read_idx, read_idxs));
            KpoolCommit {
                blocks: n_commit as u32,
                first_block: first_block as u32,
                read_idx,
                src_k: g.internal(f32d((kpool + batch) * idx_dim)),
                src_g: g.internal(f32d((kpool + batch) * idx_dim)),
                win_k: g.internal(f32d(n_commit * kpool * idx_dim)),
                win_g: g.internal(f32d(n_commit * kpool * idx_dim)),
                pooled_new: g.internal(f32_2d(n_commit, idx_dim)),
            }
        });

        let select = (end_block > 0).then(|| {
            let n_top = (c.indexer_top_k / kpool).min(end_block);
            assert!(n_top > 0, "kpool top_k must select at least one pool");
            KpoolSelect {
                n_blocks: end_block as u32,
                top_k: n_top as u32,
                q: g.internal(f32_2d(batch, idx_nh * idx_dim)),
                weights: g.internal(f32_2d(batch, idx_nh)),
                top_k_idx: g.internal(TensorDesc::new(vec![batch * n_top], DType::I32)),
                bias: g.internal(f32d(batch * end_pos)),
            }
        });

        let empty_mask = (end_block == 0 && !c.indexer_kpool_select_tail).then(|| {
            let n = batch * end_pos;
            let idx = g.input(TensorDesc::new(vec![n], DType::I32));
            step_i32.push((idx, vec![-1; n]));
            KpoolEmptyMask {
                idx,
                bias: g.internal(f32d(n)),
            }
        });

        Self {
            kpool,
            idx_dim,
            idx_nh,
            ik,
            ig,
            persist_src_row,
            persist_dst_row,
            persist_count: persist_count as u32,
            commit,
            select,
            empty_mask,
        }
    }

    /// Emit raw key/gate projections, block softmax pooling + APE commit, tail ring updates, and
    /// (once at least one pool is complete) indexer scoring and pool-to-token mask expansion.
    pub(super) fn emit(
        &self,
        g: &mut Graph,
        cx: &MixerCtx<'_>,
        ix: &IndexerW,
        qr: TensorId,
        comp_bufs: &[TensorId],
        lin: &Lin<'_>,
    ) -> Option<TensorId> {
        let &[pooled_cache, raw_k_ring, raw_g_ring] = comp_bufs else {
            panic!(
                "kpool layer binds 3 buffers (pooled cache, raw k ring, raw g ring), got \
                 {comp_bufs:?}"
            );
        };
        let (kpool, idx_dim, idx_nh) = (self.kpool as u32, self.idx_dim as u32, self.idx_nh as u32);
        let batch = cx.batch as u32;
        let kpool_gate = ix
            .pool_gate
            .expect("glm5-next full indexer missing indexer_compressor_gate");
        let kpool_ape = ix
            .pool_ape
            .expect("glm5-next full indexer missing indexer_compressor_ape");

        lin(g, cx.hn, ix.attn_k, self.ik, cx.batch, cx.ne, self.idx_dim);
        g.push(Op::LayerNorm {
            x: self.ik,
            weight: ix.k_norm,
            bias: ix
                .k_norm_b
                .expect("glm5-next full indexer missing indexer.k_norm.bias"),
            dst: self.ik,
            rows: batch,
            dim: idx_dim,
            eps: cx.c.norm_eps,
        });
        lin(g, cx.hn, kpool_gate, self.ig, cx.batch, cx.ne, self.idx_dim);

        if let Some(cm) = &self.commit {
            for (ring, cur, src) in [
                (raw_k_ring, self.ik, cm.src_k),
                (raw_g_ring, self.ig, cm.src_g),
            ] {
                g.push(Op::Copy {
                    src: ring,
                    src_off: 0,
                    dst: src,
                    dst_off: 0,
                    n: kpool * idx_dim,
                });
                g.push(Op::Copy {
                    src: cur,
                    src_off: 0,
                    dst: src,
                    dst_off: kpool * idx_dim,
                    n: batch * idx_dim,
                });
            }
            for (src, win) in [(cm.src_k, cm.win_k), (cm.src_g, cm.win_g)] {
                g.push(Op::GatherRows {
                    src,
                    idx: cm.read_idx,
                    dst: win,
                    rows: cm.blocks * kpool,
                    idx_off: 0,
                    src_stride: idx_dim,
                    src_col: 0,
                    n: idx_dim,
                    group: 1,
                    dst_group_stride: 1,
                    dst_row_off: 0,
                    fill: 0.0,
                });
            }
            g.push(Op::AddBias {
                x: cm.win_g,
                bias: kpool_ape,
                dst: cm.win_g,
                rows: cm.blocks,
                n: kpool * idx_dim,
            });
            g.push(Op::CompressPool {
                values: cm.win_k,
                scores: cm.win_g,
                dst: cm.pooled_new,
                blocks: cm.blocks,
                window: kpool,
                n_embd: idx_dim,
            });
            g.push(Op::WriteKv {
                src: cm.pooled_new,
                cache: pooled_cache,
                rows: cm.blocks,
                row_stride: idx_dim,
                pos: cm.first_block,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });
        }

        if self.persist_count > 0 {
            for (src, ring) in [(self.ik, raw_k_ring), (self.ig, raw_g_ring)] {
                g.push(Op::Copy {
                    src,
                    src_off: self.persist_src_row * idx_dim,
                    dst: ring,
                    dst_off: self.persist_dst_row * idx_dim,
                    n: self.persist_count * idx_dim,
                });
            }
        }

        let Some(sel) = self.select.as_ref() else {
            // When `end_block == 0`, every causally visible token is in the incomplete tail:
            // `select_tail = true` keeps all visible positions unmasked (`None`), while
            // `select_tail = false` masks every visible position with `-inf`.
            if let Some(em) = &self.empty_mask {
                g.push(Op::GatherRows {
                    src: cx.hn,
                    idx: em.idx,
                    dst: em.bias,
                    rows: batch * (cx.start_pos + cx.batch) as u32,
                    idx_off: 0,
                    src_stride: 1,
                    src_col: 0,
                    n: 1,
                    group: 1,
                    dst_group_stride: 1,
                    dst_row_off: 0,
                    fill: f32::NEG_INFINITY,
                });
                return Some(em.bias);
            }
            return None;
        };
        lin(
            g,
            qr,
            ix.attn_q_b,
            sel.q,
            cx.batch,
            cx.c.q_lora_rank,
            self.idx_nh * self.idx_dim,
        );
        lin(g, cx.hn, ix.proj, sel.weights, cx.batch, cx.ne, self.idx_nh);
        g.push(Op::LightningIndexer {
            q: sel.q,
            k_cache: pooled_cache,
            weights: sel.weights,
            dst: sel.top_k_idx,
            rows: batch,
            kv_len: sel.n_blocks,
            n_head: idx_nh,
            head_dim: idx_dim,
            top_k: sel.top_k,
            scale: 1.0 / ((idx_dim * idx_nh) as f32).sqrt(),
            pos: cx.start_pos as u32,
            block_ratio: kpool,
        });
        g.push(Op::TopkMask {
            idx: sel.top_k_idx,
            dst: sel.bias,
            rows: batch,
            kv_len: (cx.start_pos + cx.batch) as u32,
            top_k: sel.top_k,
            block_ratio: kpool,
            pos: cx.start_pos as u32,
            select_tail: cx.c.indexer_kpool_select_tail,
        });
        Some(sel.bias)
    }
}
