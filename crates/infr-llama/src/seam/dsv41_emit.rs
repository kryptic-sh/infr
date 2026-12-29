//! DeepSeek V4.1's shared compressed-KV and lightning-indexer emit, including non-overlapping
//! ratio-1/ratio-2 compression and optional two-stage candidate-block selection (`deepseek41.cpp`).

use super::dsv4_emit::Dsv4Rope;
use super::dsv4_plan::{Dsv4CompPlan, build_dsv4_comp_plan};
use super::weights::Dsv41W;
use crate::Config;
use crate::seam::Dsv4CompBuf;
use crate::seam::runner::LayerSlice;
use infr_core::graph::{CompSegment, Graph, Op};
use infr_core::tensor::{DType, TensorDesc, TensorId};

/// Per-layer visible block count `(start_pos + tokens) / ratio` when layer `l` is compressed,
/// or `0` for ratio-0 / invisible layers.
fn layer_n_vis(c: &Config, l: usize, start_pos: usize, tokens: usize) -> usize {
    (start_pos + tokens)
        .checked_div(c.layer_compress_ratio(l))
        .unwrap_or(0)
}

/// Ratio-2 non-overlapping compressor plan inputs and scratch, shared across every ratio-2 KV
/// source layer in the graph.
struct Ratio2Tier {
    plan: Dsv4CompPlan,
    blocks: u32,
    first_row: u32,
    read_idx: TensorId,
    block_pos: TensorId,
    kv_rows: TensorId,
    score_rows: TensorId,
    src_kv: TensorId,
    src_score: TensorId,
    win_kv: TensorId,
    win_score: TensorId,
    pooled: TensorId,
    pack_comp: TensorId,
    ik: TensorId,
    pack_ik: TensorId,
}

/// Ratio-1 direct-commit compressor scratch, shared across every ratio-1 KV source layer.
struct Ratio1Tier {
    block_pos: TensorId,
    pooled: TensorId,
    pack_comp: TensorId,
    ik: TensorId,
    pack_ik: TensorId,
}

/// Per-layer compressed indexer and candidate-selection state for one `deepseek41` graph.
pub struct Dsv41Tiers {
    tokens: u32,
    start_pos: u32,
    ratio1: Option<Ratio1Tier>,
    ratio2: Option<Ratio2Tier>,
    /// Shared top-k mask bias `[tokens, n_vis]` per indexer source layer (`topk_src[l] == Some(l)`).
    bias_of: Vec<Option<TensorId>>,
    /// Candidate-block selection `[tokens, cand_k]` emitted by `cand_src` when visible.
    cand_sel: Option<TensorId>,
    cand_k: u32,
    /// Shared indexer scratch reused across indexer source layers.
    ix_q: TensorId,
    ix_pack: TensorId,
    ix_w: TensorId,
    /// Pre-declared `top_k_idx` buffer per indexer source layer (`min(n_vis, indexer_top_k)`).
    topk_of: Vec<Option<(TensorId, u32)>>,
}

fn f32d(n: usize) -> TensorDesc {
    TensorDesc::new(vec![n.max(1)], DType::F32)
}

fn f32_2d(rows: usize, cols: usize) -> TensorDesc {
    let cols = cols.max(1);
    let shape = if rows > 1 {
        vec![rows, cols]
    } else {
        vec![cols]
    };
    TensorDesc::new(shape, DType::F32)
}

impl Dsv41Tiers {
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Dsv4Tiers::new with Config, position range, KV layout, and step inputs"
    )]
    pub(crate) fn new(
        g: &mut Graph,
        c: &Config,
        layers: std::ops::Range<usize>,
        start_pos: usize,
        tokens: usize,
        max_ctx: usize,
        k_fmt: DType,
        step_i32: &mut Vec<(TensorId, Vec<i32>)>,
    ) -> Self {
        let mut input_i32 = |g: &mut Graph, v: Vec<i32>| {
            let id = g.input(TensorDesc::new(vec![v.len()], DType::I32));
            step_i32.push((id, v));
            id
        };
        let hd = c.head_dim;
        let ixd = c.indexer_head_size;
        let ixh = c.indexer_n_head;
        let rd = c.rope_dim;

        let has_r1 = layers
            .clone()
            .any(|l| c.layer_compress_ratio(l) == 1 && c.dsv41_kv_src[l] == Some(l));
        let ratio1 = has_r1.then(|| {
            let pos_vec: Vec<i32> = (start_pos..start_pos + tokens).map(|p| p as i32).collect();
            Ratio1Tier {
                block_pos: input_i32(g, pos_vec),
                pooled: g.internal(f32_2d(tokens, hd)),
                pack_comp: g.internal(f32d(tokens * rd)),
                ik: g.internal(f32_2d(tokens, ixd)),
                pack_ik: g.internal(f32d(tokens * rd)),
            }
        });

        let r2_layer = layers
            .clone()
            .find(|&l| c.layer_compress_ratio(l) == 2 && c.dsv41_kv_src[l] == Some(l));
        let ratio2 = r2_layer.map(|l| {
            let bufs: Vec<Dsv4CompBuf> = crate::seam::dsv4_comp_bufs(c, l, max_ctx, k_fmt);
            let kv_size = bufs[0].elems / hd;
            let state_rows = bufs[2].elems / hd;
            let positions: Vec<i32> = (start_pos..start_pos + tokens).map(|p| p as i32).collect();
            let plan = build_dsv4_comp_plan(
                &positions,
                1,
                2,
                false,
                false,
                state_rows as u32,
                kv_size as u32,
            )
            .expect("contiguous sequence plan cannot fail");
            let blocks = plan.n_real_commits;
            let first_row = if blocks > 0 {
                let rows = &plan.state_write_idxs[..blocks];
                let f = rows[0];
                assert!(rows.iter().zip(f..).all(|(&r, w)| r == w));
                f as u32
            } else {
                0
            };
            let n_read = blocks * 2;
            let read_idx = if blocks > 0 {
                input_i32(g, plan.gather_read_idxs()[..n_read].to_vec())
            } else {
                g.internal(TensorDesc::new(vec![1], DType::I32))
            };
            let block_pos = if blocks > 0 {
                input_i32(g, plan.state_write_pos[..blocks].to_vec())
            } else {
                g.internal(TensorDesc::new(vec![1], DType::I32))
            };
            Ratio2Tier {
                plan,
                blocks: blocks as u32,
                first_row,
                read_idx,
                block_pos,
                kv_rows: g.internal(f32_2d(tokens, hd)),
                score_rows: g.internal(f32_2d(tokens, hd)),
                src_kv: g.internal(f32d((state_rows + tokens) * hd)),
                src_score: g.internal(f32d((state_rows + tokens) * hd)),
                win_kv: g.internal(f32d(blocks.max(1) * 2 * hd)),
                win_score: g.internal(f32d(blocks.max(1) * 2 * hd)),
                pooled: g.internal(f32_2d(blocks.max(1), hd)),
                pack_comp: g.internal(f32d(blocks.max(1) * rd)),
                ik: g.internal(f32_2d(blocks.max(1), ixd)),
                pack_ik: g.internal(f32d(blocks.max(1) * rd)),
            }
        });

        let mut bias_of = vec![None; c.n_layer];
        let mut topk_of = vec![None; c.n_layer];
        for l in layers.clone() {
            let n_vis = layer_n_vis(c, l, start_pos, tokens);
            if n_vis > 0 && c.dsv41_topk_src[l] == Some(l) {
                let top_k = n_vis.min(c.indexer_top_k);
                bias_of[l] = Some(g.internal(f32d(tokens * n_vis)));
                topk_of[l] = Some((
                    g.internal(TensorDesc::new(vec![tokens * top_k], DType::I32)),
                    top_k as u32,
                ));
            }
        }

        let (cand_sel, cand_k) = match c.dsv41_cand_src {
            Some(cs) => {
                let n_vis = layer_n_vis(c, cs, start_pos, tokens);
                if n_vis > 0 {
                    let n_blk = n_vis.div_ceil(c.dsv41_cand_block_size);
                    let cand_k = n_blk.min(c.dsv41_cand_topk_blocks);
                    (
                        Some(g.internal(TensorDesc::new(vec![tokens * cand_k], DType::I32))),
                        cand_k as u32,
                    )
                } else {
                    (None, 0)
                }
            }
            None => (None, 0),
        };

        Self {
            tokens: tokens as u32,
            start_pos: start_pos as u32,
            ratio1,
            ratio2,
            bias_of,
            cand_sel,
            cand_k,
            ix_q: g.internal(f32_2d(tokens, ixh * ixd)),
            ix_pack: g.internal(f32d(tokens * ixh * rd)),
            ix_w: g.internal(f32_2d(tokens, ixh)),
            topk_of,
        }
    }

    /// Emit compressor writes (when `kv_src == l`), indexer scoring/top-k/mask (when
    /// `topk_src == l`), and return the `CompSegment` for layer `l`'s `Op::Attention`.
    #[expect(
        clippy::too_many_arguments,
        reason = "layer context handles needed for shared compressor/indexer emission"
    )]
    pub(crate) fn emit(
        &self,
        g: &mut Graph,
        c: &Config,
        l: usize,
        mw: &Dsv41W,
        x: TensorId,
        qr: TensorId,
        positions: TensorId,
        comp: &LayerSlice<Vec<TensorId>>,
        rope: Dsv4Rope,
        eps: f32,
    ) -> Option<CompSegment> {
        let ratio = c.layer_compress_ratio(l);
        if ratio == 0 {
            return None;
        }
        let kv_src_l = c.dsv41_kv_src[l].expect("compressed layer has kv_src");
        let topk_src_l = c.dsv41_topk_src[l].expect("compressed layer has topk_src");
        let src_bufs = &comp[kv_src_l];
        let comp_cache = src_bufs[0];
        let ik_cache = src_bufs[1];

        if let Some(kvc) = &mw.kv_comp {
            let hd = c.head_dim as u32;
            let ixd = c.indexer_head_size as u32;
            if ratio == 1 {
                let r1 = self.ratio1.as_ref().expect("ratio-1 tier declared");
                g.push(Op::Linear {
                    x,
                    weight: kvc.kv,
                    dst: r1.pooled,
                    m: self.tokens,
                    in_f: c.n_embd as u32,
                    out_f: hd,
                    w_off: 0,
                });
                g.push(Op::RmsNorm {
                    x: r1.pooled,
                    weight: kvc.norm,
                    dst: r1.pooled,
                    rows: self.tokens,
                    dim: hd,
                    eps,
                });
                g.push(Op::Linear {
                    x: r1.pooled,
                    weight: kvc.ix_k,
                    dst: r1.ik,
                    m: self.tokens,
                    in_f: hd,
                    out_f: ixd,
                    w_off: 0,
                });
                g.push(Op::RmsNorm {
                    x: r1.ik,
                    weight: kvc.ix_k_norm,
                    dst: r1.ik,
                    rows: self.tokens,
                    dim: ixd,
                    eps,
                });
                rope.with_head_dim(ixd).tail(
                    g,
                    r1.ik,
                    r1.pack_ik,
                    self.tokens,
                    1,
                    r1.block_pos,
                    false,
                );
                g.push(Op::WriteKv {
                    src: r1.ik,
                    cache: ik_cache,
                    rows: self.tokens,
                    row_stride: ixd,
                    pos: self.start_pos,
                    src_off: 0,
                    src_stride: 0,
                    bias: None,
                });
                rope.with_head_dim(hd).tail(
                    g,
                    r1.pooled,
                    r1.pack_comp,
                    self.tokens,
                    1,
                    r1.block_pos,
                    false,
                );
                g.push(Op::WriteKv {
                    src: r1.pooled,
                    cache: comp_cache,
                    rows: self.tokens,
                    row_stride: hd,
                    pos: self.start_pos,
                    src_off: 0,
                    src_stride: 0,
                    bias: None,
                });
            } else {
                let r2 = self.ratio2.as_ref().expect("ratio-2 tier declared");
                let ring_kv = src_bufs[2];
                let ring_score = src_bufs[3];
                let gate_w = kvc.gate.expect("ratio-2 kv_src has attn_compressor_gate");
                for (weight, dst) in [(kvc.kv, r2.kv_rows), (gate_w, r2.score_rows)] {
                    g.push(Op::Linear {
                        x,
                        weight,
                        dst,
                        m: self.tokens,
                        in_f: c.n_embd as u32,
                        out_f: hd,
                        w_off: 0,
                    });
                }
                if r2.blocks > 0 {
                    let s_rows = 2u32;
                    for (ring, rows, src) in [
                        (ring_kv, r2.kv_rows, r2.src_kv),
                        (ring_score, r2.score_rows, r2.src_score),
                    ] {
                        g.push(Op::Copy {
                            src: ring,
                            src_off: 0,
                            dst: src,
                            dst_off: 0,
                            n: s_rows * hd,
                        });
                        g.push(Op::Copy {
                            src: rows,
                            src_off: 0,
                            dst: src,
                            dst_off: s_rows * hd,
                            n: self.tokens * hd,
                        });
                    }
                    let n_read = r2.blocks * 2;
                    for (src, win, fill) in [
                        (r2.src_kv, r2.win_kv, 0.0),
                        (r2.src_score, r2.win_score, f32::NEG_INFINITY),
                    ] {
                        g.push(Op::GatherRows {
                            src,
                            idx: r2.read_idx,
                            dst: win,
                            rows: n_read,
                            idx_off: 0,
                            src_stride: hd,
                            src_col: 0,
                            n: hd,
                            group: 1,
                            dst_group_stride: 1,
                            dst_row_off: 0,
                            fill,
                        });
                    }
                    g.push(Op::CompressPool {
                        values: r2.win_kv,
                        scores: r2.win_score,
                        dst: r2.pooled,
                        blocks: r2.blocks,
                        window: 2,
                        n_embd: hd,
                    });
                    g.push(Op::RmsNorm {
                        x: r2.pooled,
                        weight: kvc.norm,
                        dst: r2.pooled,
                        rows: r2.blocks,
                        dim: hd,
                        eps,
                    });
                    g.push(Op::Linear {
                        x: r2.pooled,
                        weight: kvc.ix_k,
                        dst: r2.ik,
                        m: r2.blocks,
                        in_f: hd,
                        out_f: ixd,
                        w_off: 0,
                    });
                    g.push(Op::RmsNorm {
                        x: r2.ik,
                        weight: kvc.ix_k_norm,
                        dst: r2.ik,
                        rows: r2.blocks,
                        dim: ixd,
                        eps,
                    });
                    rope.with_head_dim(ixd).tail(
                        g,
                        r2.ik,
                        r2.pack_ik,
                        r2.blocks,
                        1,
                        r2.block_pos,
                        false,
                    );
                    g.push(Op::WriteKv {
                        src: r2.ik,
                        cache: ik_cache,
                        rows: r2.blocks,
                        row_stride: ixd,
                        pos: r2.first_row,
                        src_off: 0,
                        src_stride: 0,
                        bias: None,
                    });
                    rope.with_head_dim(hd).tail(
                        g,
                        r2.pooled,
                        r2.pack_comp,
                        r2.blocks,
                        1,
                        r2.block_pos,
                        false,
                    );
                    g.push(Op::WriteKv {
                        src: r2.pooled,
                        cache: comp_cache,
                        rows: r2.blocks,
                        row_stride: hd,
                        pos: r2.first_row,
                        src_off: 0,
                        src_stride: 0,
                        bias: None,
                    });
                }
                let pairs: Vec<(u32, u32)> = r2
                    .plan
                    .state_persist_src_idxs
                    .iter()
                    .zip(&r2.plan.state_persist_dst_idxs)
                    .map(|(&s, &d)| (s as u32, d as u32))
                    .collect();
                let mut i = 0;
                while i < pairs.len() {
                    let (src0, dst0) = pairs[i];
                    let mut n = 1;
                    while i + n < pairs.len() && pairs[i + n] == (src0 + n as u32, dst0 + n as u32)
                    {
                        n += 1;
                    }
                    for (rows, ring) in [(r2.kv_rows, ring_kv), (r2.score_rows, ring_score)] {
                        g.push(Op::Copy {
                            src: rows,
                            src_off: src0 * hd,
                            dst: ring,
                            dst_off: dst0 * hd,
                            n: n as u32 * hd,
                        });
                    }
                    i += n;
                }
            }
        }

        let n_vis = layer_n_vis(c, l, self.start_pos as usize, self.tokens as usize);
        if n_vis == 0 {
            return None;
        }
        let bias = self.bias_of[topk_src_l].expect("visible topk_src declared bias");
        if let Some(ix) = &mw.ix_src {
            let (top_k_idx, top_k) = self.topk_of[l].expect("visible topk_src declared topk_of");
            let (ixh, ixd) = (c.indexer_n_head as u32, c.indexer_head_size as u32);
            g.push(Op::Linear {
                x: qr,
                weight: ix.attn_q_b,
                dst: self.ix_q,
                m: self.tokens,
                in_f: c.q_lora_rank as u32,
                out_f: ixh * ixd,
                w_off: 0,
            });
            rope.with_head_dim(ixd).tail(
                g,
                self.ix_q,
                self.ix_pack,
                self.tokens,
                ixh,
                positions,
                false,
            );
            g.push(Op::Linear {
                x,
                weight: ix.proj,
                dst: self.ix_w,
                m: self.tokens,
                in_f: c.n_embd as u32,
                out_f: ixh,
                w_off: 0,
            });
            let scale = 1.0 / ((ixd * ixh) as f32).sqrt();
            let (cand_src, cand_dst) = match c.dsv41_cand_src {
                Some(cs) if cs == l => (None, Some(self.cand_sel.expect("cand_sel declared"))),
                Some(cs) if cs < l => (Some(self.cand_sel.expect("cand_sel declared")), None),
                _ => (None, None),
            };
            if cand_src.is_some() || cand_dst.is_some() {
                g.push(Op::LightningIndexerCand {
                    q: self.ix_q,
                    k_cache: ik_cache,
                    weights: self.ix_w,
                    dst: top_k_idx,
                    cand_src,
                    cand_dst,
                    rows: self.tokens,
                    kv_len: n_vis as u32,
                    n_head: ixh,
                    head_dim: ixd,
                    top_k,
                    cand_block_size: c.dsv41_cand_block_size as u32,
                    cand_top_k: self.cand_k,
                    scale,
                    pos: self.start_pos,
                    block_ratio: ratio as u32,
                });
            } else {
                g.push(Op::LightningIndexer {
                    q: self.ix_q,
                    k_cache: ik_cache,
                    weights: self.ix_w,
                    dst: top_k_idx,
                    rows: self.tokens,
                    kv_len: n_vis as u32,
                    n_head: ixh,
                    head_dim: ixd,
                    top_k,
                    scale,
                    pos: self.start_pos,
                    block_ratio: ratio as u32,
                });
            }
            g.push(Op::TopkMask {
                idx: top_k_idx,
                dst: bias,
                rows: self.tokens,
                kv_len: n_vis as u32,
                top_k,
                block_ratio: 1,
                pos: self.start_pos,
                select_tail: false,
            });
        }

        Some(CompSegment {
            cache: comp_cache,
            len: n_vis as u32,
            ratio: ratio as u32,
            bias: Some(bias),
        })
    }
}
