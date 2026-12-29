//! `qwen4exp` QSA lightning indexer: per-full-attention-layer raw-key tail ring, mean pooling of
//! completed blocks, `index_k_norm` + RoPE at each block's first position, `Op::LightningIndexer`
//! over the pooled cache, and `Op::TopkMask` expansion into `Op::Attention::key_bias`.
use super::attention::Lin;
use super::{MixerCtx, f32_2d, f32d};
use crate::Config;
use crate::seam::weights::QsaIndexerW;
use infr_core::graph::{Graph, Op};
use infr_core::tensor::{DType, TensorDesc, TensorId};

/// Bytes one `rows × kv_len` f32 mask buffer of a QSA layer may take in a prefill chunk.
const QSA_PREFILL_MASK_BYTES: usize = 64 << 20;

/// Maximum prefill chunk height starting at `start` so the QSA bias `[rows, start + rows]` stays
/// within [`QSA_PREFILL_MASK_BYTES`].
pub(super) fn prefill_chunk_rows(c: &Config, start: usize, max_rows: usize) -> usize {
    if !(c.qwen4exp && c.indexer_kpool > 0) {
        return max_rows;
    }
    let bytes = |rows: usize| rows * (start + rows) * std::mem::size_of::<f32>();
    let (mut lo, mut hi) = (1, max_rows.max(1));
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if bytes(mid) <= QSA_PREFILL_MASK_BYTES {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

struct QsaCommit {
    blocks: u32,
    first_block: u32,
    read_idx: TensorId,
    block_pos: TensorId,
    src_raw: TensorId,
    win_raw: TensorId,
    pooled_new: TensorId,
    member_tmp: TensorId,
    pooled_normed: TensorId,
}

struct QsaSelect {
    n_blocks: u32,
    top_k: u32,
    weights: TensorId,
    q_raw: TensorId,
    q: TensorId,
    top_k_idx: TensorId,
    bias: TensorId,
}

/// Shared per-graph state and scratch for every QSA full-attention layer.
pub(super) struct QsaTier {
    kpool: usize,
    idx_dim: usize,
    idx_nh: usize,
    k_raw: TensorId,
    persist_src_row: u32,
    persist_dst_row: u32,
    persist_count: u32,
    commit: Option<QsaCommit>,
    select: Option<QsaSelect>,
}

impl QsaTier {
    /// Plan block commits, tail persistence, and top-k selection for `[start_pos .. start_pos + batch)`.
    pub(super) fn new(
        g: &mut Graph,
        c: &Config,
        start_pos: usize,
        batch: usize,
        step_i32: &mut Vec<(TensorId, Vec<i32>)>,
        step_f32: &mut Vec<(TensorId, Vec<f32>)>,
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

        let k_raw = g.internal(f32_2d(batch, idx_dim));

        let commit = (n_commit > 0).then(|| {
            let mut read_idxs = Vec::with_capacity(n_commit * kpool);
            let mut block_pos_vals = Vec::with_capacity(n_commit);
            for b in first_block..end_block {
                block_pos_vals.push((b * kpool) as i32);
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
            let block_pos = g.input(TensorDesc::new(vec![block_pos_vals.len()], DType::I32));
            step_i32.push((block_pos, block_pos_vals));
            QsaCommit {
                blocks: n_commit as u32,
                first_block: first_block as u32,
                read_idx,
                block_pos,
                src_raw: g.internal(f32d((kpool + batch) * idx_dim)),
                win_raw: g.internal(f32d(n_commit * kpool * idx_dim)),
                pooled_new: g.internal(f32_2d(n_commit, idx_dim)),
                member_tmp: g.internal(f32_2d(n_commit, idx_dim)),
                pooled_normed: g.internal(TensorDesc::new(
                    if n_commit > 1 {
                        vec![n_commit, idx_dim]
                    } else {
                        vec![idx_dim]
                    },
                    DType::F16,
                )),
            }
        });

        let select = (end_block > 0).then(|| {
            let n_top = (c.indexer_top_k / kpool).min(end_block);
            assert!(n_top > 0, "QSA top_k must select at least one block");
            let w_vals = vec![1.0f32; batch * idx_nh];
            let weights = g.input(f32_2d(batch, idx_nh));
            step_f32.push((weights, w_vals));
            QsaSelect {
                n_blocks: end_block as u32,
                top_k: n_top as u32,
                weights,
                q_raw: g.internal(f32_2d(batch, idx_nh * idx_dim)),
                q: g.internal(f32_2d(batch, idx_nh * idx_dim)),
                top_k_idx: g.internal(TensorDesc::new(vec![batch * n_top], DType::I32)),
                bias: g.internal(f32d(batch * end_pos)),
            }
        });

        Self {
            kpool,
            idx_dim,
            idx_nh,
            k_raw,
            persist_src_row,
            persist_dst_row,
            persist_count: persist_count as u32,
            commit,
            select,
        }
    }

    /// Emit raw key projection, block pooling/norm/rope commit, tail ring update, and (once any
    /// block is complete) indexer scoring and block-to-token mask expansion.
    pub(super) fn emit(
        &self,
        g: &mut Graph,
        cx: &MixerCtx<'_>,
        qsa: &QsaIndexerW,
        comp_bufs: &[TensorId],
        lin: &Lin<'_>,
    ) -> Option<TensorId> {
        let &[pooled_cache, raw_ring] = comp_bufs else {
            panic!("QSA layer binds 2 buffers (pooled cache, raw ring), got {comp_bufs:?}");
        };
        let (kpool, idx_dim, idx_nh) = (self.kpool as u32, self.idx_dim as u32, self.idx_nh as u32);
        let batch = cx.batch as u32;
        lin(
            g,
            cx.mix_x,
            qsa.k_proj,
            self.k_raw,
            cx.batch,
            cx.ne,
            self.idx_dim,
        );

        if let Some(cm) = &self.commit {
            g.push(Op::Copy {
                src: raw_ring,
                src_off: 0,
                dst: cm.src_raw,
                dst_off: 0,
                n: kpool * idx_dim,
            });
            g.push(Op::Copy {
                src: self.k_raw,
                src_off: 0,
                dst: cm.src_raw,
                dst_off: kpool * idx_dim,
                n: batch * idx_dim,
            });
            g.push(Op::GatherRows {
                src: cm.src_raw,
                idx: cm.read_idx,
                dst: cm.win_raw,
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
            g.push(Op::CopyStrided {
                src: cm.win_raw,
                src_off: 0,
                src_stride: kpool * idx_dim,
                dst: cm.pooled_new,
                dst_off: 0,
                dst_stride: idx_dim,
                rows: cm.blocks,
                n: idx_dim,
            });
            for m in 1..kpool {
                g.push(Op::CopyStrided {
                    src: cm.win_raw,
                    src_off: m * idx_dim,
                    src_stride: kpool * idx_dim,
                    dst: cm.member_tmp,
                    dst_off: 0,
                    dst_stride: idx_dim,
                    rows: cm.blocks,
                    n: idx_dim,
                });
                g.push(Op::Add {
                    a: cm.pooled_new,
                    b: cm.member_tmp,
                    dst: cm.pooled_new,
                    n: cm.blocks * idx_dim,
                });
            }
            g.push(Op::Scale {
                x: cm.pooled_new,
                dst: cm.pooled_new,
                s: 1.0 / kpool as f32,
                n: cm.blocks * idx_dim,
            });
            g.push(Op::QkNormRope {
                x: cm.pooled_new,
                weight: qsa.k_norm,
                positions: cm.block_pos,
                dst: cm.pooled_normed,
                rows: cm.blocks,
                n_head: 1,
                head_dim: idx_dim,
                rope_dim: cx.c.rope_dim as u32,
                theta: cx.theta,
                eps: cx.eps,
                freq_factors: None,
                x_stride: 0,
                x_off: 0,
                x_head_stride: 0,
            });
            g.push(Op::WriteKv {
                src: cm.pooled_normed,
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
            g.push(Op::Copy {
                src: self.k_raw,
                src_off: self.persist_src_row * idx_dim,
                dst: raw_ring,
                dst_off: self.persist_dst_row * idx_dim,
                n: self.persist_count * idx_dim,
            });
        }

        let sel = self.select.as_ref()?;
        lin(
            g,
            cx.mix_x,
            qsa.q_proj,
            sel.q_raw,
            cx.batch,
            cx.ne,
            self.idx_nh * self.idx_dim,
        );
        g.push(Op::RmsNorm {
            x: sel.q_raw,
            weight: qsa.q_norm,
            dst: sel.q,
            rows: batch * idx_nh,
            dim: idx_dim,
            eps: cx.eps,
        });
        g.push(Op::Rope {
            x: sel.q,
            positions: cx.positions,
            dst: sel.q,
            rows: batch,
            n_head: idx_nh,
            head_dim: idx_dim,
            rope_dim: cx.c.rope_dim as u32,
            theta: cx.theta,
            freq_factors: None,
            x_stride: 0,
            x_off: 0,
            bias: None,
            neox: true,
            backward: false,
        });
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
            scale: 1.0 / (idx_dim as f32).sqrt(),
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
            select_tail: true,
        });
        Some(sel.bias)
    }
}
