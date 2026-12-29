//! `minimax-m3` MiniMax Sparse Attention (MSA) indexer: per-layer indexer K/Q projections,
//! `Op::QkNormRope`, `Op::WriteKv` into the dedicated indexer key cache, and `Op::MsaIndexer`
//! block selection.
use super::attention::Lin;
use super::{MixerCtx, f16_2d, f32_2d};
use crate::Config;
use crate::seam::weights::QsaIndexerW;
use infr_core::graph::{Graph, Op};
use infr_core::tensor::{DType, TensorDesc, TensorId};

/// Shared per-graph scratch and parameters for `minimax-m3` MSA layers.
pub(super) struct MsaTier {
    idx_dim: usize,
    idx_nh: usize,
    block_size: usize,
    local_blocks: usize,
    k_sel: u32,
    ik_raw: TensorId,
    ik: TensorId,
    iq_raw: TensorId,
    iq: TensorId,
    block_idx: TensorId,
}

impl MsaTier {
    /// Allocate shared per-graph scratch tensors for MSA indexer computation.
    pub(super) fn new(g: &mut Graph, c: &Config, start_pos: usize, batch: usize) -> Self {
        let idx_dim = c.indexer_head_size;
        let idx_nh = c.indexer_n_head;
        let block_size = c.indexer_block_size;
        let kv_len = start_pos + batch;
        let n_blk = kv_len.div_ceil(block_size);
        let k_sel = c.indexer_top_k.min(n_blk);
        Self {
            idx_dim,
            idx_nh,
            block_size,
            local_blocks: c.indexer_local_blocks,
            k_sel: k_sel as u32,
            ik_raw: g.internal(f32_2d(batch, idx_dim)),
            ik: g.internal(f16_2d(batch, idx_dim)),
            iq_raw: g.internal(f32_2d(batch, idx_nh * idx_dim)),
            iq: g.internal(f16_2d(batch, idx_nh * idx_dim)),
            block_idx: g.internal(TensorDesc::new(vec![batch * idx_nh * k_sel], DType::I32)),
        }
    }

    /// Emit indexer projections, RMSNorm + NEOX RoPE, indexer cache write, and block selection;
    /// returns `(block_idx, top_k)` for [`Op::MsaAttention`].
    #[expect(
        clippy::too_many_arguments,
        reason = "graph, mixer context, indexer weights, cache buffer, rope params, and linear helper"
    )]
    pub(super) fn emit(
        &self,
        g: &mut Graph,
        cx: &MixerCtx<'_>,
        msa: &QsaIndexerW,
        comp_bufs: &[TensorId],
        layer_ff: Option<TensorId>,
        rope_dim: usize,
        lin: &Lin<'_>,
    ) -> (TensorId, u32) {
        let &[ik_cache] = comp_bufs else {
            panic!("MSA layer binds 1 buffer (indexer K cache), got {comp_bufs:?}");
        };
        let (idx_dim, idx_nh) = (self.idx_dim as u32, self.idx_nh as u32);
        let batch = cx.batch as u32;
        lin(
            g,
            cx.mix_x,
            msa.k_proj,
            self.ik_raw,
            cx.batch,
            cx.ne,
            self.idx_dim,
        );
        g.push(Op::QkNormRope {
            x: self.ik_raw,
            weight: msa.k_norm,
            positions: cx.positions,
            dst: self.ik,
            rows: batch,
            n_head: 1,
            head_dim: idx_dim,
            rope_dim: rope_dim as u32,
            theta: cx.theta,
            eps: cx.eps,
            freq_factors: layer_ff,
            x_stride: 0,
            x_off: 0,
            x_head_stride: 0,
        });
        g.push(Op::WriteKv {
            src: self.ik,
            cache: ik_cache,
            rows: batch,
            row_stride: idx_dim,
            pos: cx.start_pos as u32,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        lin(
            g,
            cx.mix_x,
            msa.q_proj,
            self.iq_raw,
            cx.batch,
            cx.ne,
            self.idx_nh * self.idx_dim,
        );
        g.push(Op::QkNormRope {
            x: self.iq_raw,
            weight: msa.q_norm,
            positions: cx.positions,
            dst: self.iq,
            rows: batch,
            n_head: idx_nh,
            head_dim: idx_dim,
            rope_dim: rope_dim as u32,
            theta: cx.theta,
            eps: cx.eps,
            freq_factors: layer_ff,
            x_stride: 0,
            x_off: 0,
            x_head_stride: 0,
        });
        g.push(Op::MsaIndexer {
            q: self.iq,
            k_cache: ik_cache,
            dst: self.block_idx,
            rows: batch,
            kv_len: (cx.start_pos + cx.batch) as u32,
            n_head: idx_nh,
            head_dim: idx_dim,
            block_size: self.block_size as u32,
            top_k: self.k_sel,
            local_blocks: self.local_blocks as u32,
            pos: cx.start_pos as u32,
        });
        (self.block_idx, self.k_sel)
    }
}
