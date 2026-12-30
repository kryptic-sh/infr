//! The DeepSeek V2+ MLA mixer's emit (`MixerW::Mla`), with deepseek32's / glm5-next's
//! lightning indexer.
use super::MixerCtx;
use super::attention::Lin;
use crate::Config;
use crate::seam::weights::{IndexerW, MlaW};
use infr_core::graph::{Graph, Op};
use infr_core::tensor::{DType, TensorDesc, TensorId};

/// Bytes one `rows × kv_len` f32 score/mask buffer of a lightning-indexer MLA layer (DeepSeek
/// V3.2 and siblings) may take in a prefill chunk.
pub(super) const MLA_INDEXER_PREFILL_SCORE_BYTES: usize = 64 << 20;

/// Maximum prefill chunk height starting at `start` so the lightning-indexer score and mask
/// buffers `[rows, start + rows]` each stay within [`MLA_INDEXER_PREFILL_SCORE_BYTES`], and never
/// less than one row.
pub(super) fn prefill_chunk_rows(c: &Config, start: usize, max_rows: usize) -> usize {
    if !c.has_indexer() {
        return max_rows;
    }
    let bytes = |rows: usize| rows * (start + rows) * std::mem::size_of::<f32>();
    let (mut lo, mut hi) = (1, max_rows.max(1));
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if bytes(mid) <= MLA_INDEXER_PREFILL_SCORE_BYTES {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// Shared per-graph inputs for `hy_v4_flash`'s pooled sparse indexer (`IndexPool` +
/// `IndexPoolSelect`).
#[derive(Clone, Copy)]
pub(super) struct HyV4FlashKpool {
    pub(super) pool_idxs: TensorId,
    pub(super) pool_pos: TensorId,
    pub(super) pool_mask: TensorId,
    pub(super) tail_idxs: Option<TensorId>,
    pub(super) n_pool: u32,
    pub(super) kpool: u32,
    pub(super) n_top_pool: u32,
}

impl HyV4FlashKpool {
    /// Build `pool_idxs`, `pool_pos`, `pool_mask`, and optional `tail_idxs` step inputs for
    /// single-sequence positions `[0..start_pos + batch)`.
    pub(super) fn new(
        g: &mut Graph,
        c: &Config,
        start_pos: usize,
        batch: usize,
        step_i32: &mut Vec<(TensorId, Vec<i32>)>,
        step_f32: &mut Vec<(TensorId, Vec<f32>)>,
    ) -> Self {
        let kv_len = start_pos + batch;
        let kpool = c.indexer_kpool;
        let n_pool = kv_len / kpool + 1;
        let n_complete = kv_len / kpool;
        let tail_reserve = usize::from(c.indexer_kpool_select_tail);
        let n_top_pool = n_pool.min(c.indexer_top_k / kpool - tail_reserve).max(1);

        let mut pool_idxs_vals = vec![0i32; n_pool * kpool];
        let mut pool_pos_vals = Vec::with_capacity(n_pool);
        for p in 0..n_pool {
            // Keep the trailing dummy slot on the same `kpool` stride as the complete pools;
            // `pool_mask` masks it to `-inf` for every token, and Vulkan `Op::Rope` requires a
            // uniform position step across rows.
            pool_pos_vals.push((p * kpool) as i32);
        }
        for p in 0..n_complete {
            for m in 0..kpool {
                pool_idxs_vals[p * kpool + m] = (p * kpool + m) as i32;
            }
        }
        let mut pool_mask_vals = vec![f32::NEG_INFINITY; batch * n_pool];
        for t in 0..batch {
            let group = (start_pos + t) / kpool;
            for p in 0..group {
                pool_mask_vals[t * n_pool + p] = 0.0;
            }
        }

        let pool_idxs = g.input(TensorDesc::new(vec![n_pool, kpool], DType::I32));
        step_i32.push((pool_idxs, pool_idxs_vals));
        let pool_pos = g.input(TensorDesc::new(vec![n_pool], DType::I32));
        step_i32.push((pool_pos, pool_pos_vals));
        let pool_mask = g.input(super::f32_2d(batch, n_pool));
        step_f32.push((pool_mask, pool_mask_vals));

        let tail_idxs = c.indexer_kpool_select_tail.then(|| {
            let mut vals = Vec::with_capacity(batch * kpool);
            for t in 0..batch {
                let r = start_pos + t;
                let group = r / kpool;
                for m in 0..kpool {
                    let rm = group * kpool + m;
                    vals.push(if rm <= r { rm as i32 } else { r as i32 });
                }
            }
            let id = g.input(super::row_2d(batch, kpool, DType::I32));
            step_i32.push((id, vals));
            id
        });

        Self {
            pool_idxs,
            pool_pos,
            pool_mask,
            tail_idxs,
            n_pool: n_pool as u32,
            kpool: kpool as u32,
            n_top_pool: n_top_pool as u32,
        }
    }
}

/// deepseek32's lightning-indexer scratch tensors, and how many keys it selects.
#[derive(Clone, Copy)]
pub(super) struct IndexerScratch {
    pub(super) ix_q: Option<TensorId>,
    pub(super) ix_k: Option<TensorId>,
    pub(super) ix_w: Option<TensorId>,
    pub(super) ix_topk: Option<TensorId>,
    pub(super) ix_mask: Option<TensorId>,
    pub(super) ix_top_k: usize,
}

/// The MLA attention's and the lightning indexer's scratch tensors, and the query rotary gain
/// weights (`mla_q_rope_gain`).
#[derive(Clone, Copy)]
pub(super) struct MlaScratch {
    pub(super) mla_q: Option<TensorId>,
    pub(super) mla_q_pad: Option<TensorId>,
    pub(super) mla_k16: Option<TensorId>,
    pub(super) mla_kv_cmpr: Option<TensorId>,
    pub(super) mla_rope: Option<TensorId>,
    pub(super) ix: IndexerScratch,
    pub(super) mla_q_gain: Option<TensorId>,
    pub(super) ix_q_gain: Option<TensorId>,
}

/// The scratch a key row is built in: the row itself, and the latent and rotary parts taken out
/// of it to be normed and roped.
#[derive(Clone, Copy)]
struct KvRowScratch {
    mla_k16: TensorId,
    kv_cmpr: TensorId,
    kv_rope: Option<TensorId>,
}

/// The MLA head widths, in the types the ops take.
#[derive(Clone, Copy)]
pub(super) struct MlaDims {
    pub(super) key_len: u32,
    pub(super) qk_nope: u32,
    pub(super) qk_rope: u32,
    pub(super) q_head_dim: u32,
    pub(super) qrow: u32,
    pub(super) kv_lora: u32,
    pub(super) v_hd: u32,
}

/// Emit a DeepSeek V2+ MLA layer's attention (`MixerW::Mla`), with deepseek32's / hy_v4's
/// lightning indexer, into `sub`.
pub(super) fn emit_mla(
    g: &mut Graph,
    cx: &MixerCtx<'_>,
    scratch: &MlaScratch,
    mw: &MlaW,
    lin: &Lin<'_>,
    last_key_mask: &mut Option<TensorId>,
) {
    let c = cx.c;
    let MlaScratch {
        mla_q,
        mla_q_pad,
        mla_k16,
        mla_kv_cmpr,
        mla_rope,
        ..
    } = *scratch;
    // DeepSeek V2+ MLA — absorbed form, in the graph's scratch tensors.
    let mla_q = mla_q.expect("deepseek2 model without mla_q scratch");
    let mla_k16 = mla_k16.expect("deepseek2 model without mla_k16 scratch");
    let kv_cmpr = mla_kv_cmpr.expect("deepseek2 model without mla_kv_cmpr scratch");
    let kv_rope = mla_rope;
    let key_len = (c.layer_kv_lora_rank(cx.l) + c.qk_rope_dim) as u32;
    let use_rope = !c.is_nope_layer(cx.l);
    let qk_nope = if use_rope {
        c.layer_head_k_mla(cx.l)
    } else {
        c.key_length
    } as u32;
    let qk_rope = c.qk_rope_dim as u32;
    let q_head_dim = qk_nope + qk_rope;
    let qrow = (c.layer_n_head(cx.l) as u32) * q_head_dim;
    let kv_lora = c.layer_kv_lora_rank(cx.l) as u32;
    let v_hd = c.layer_v_head_dim(cx.l) as u32;
    let dims = MlaDims {
        key_len,
        qk_nope,
        qk_rope,
        q_head_dim,
        qrow,
        kv_lora,
        v_hd,
    };

    let active_mla_q = emit_query_proj(g, cx, mw, &dims, mla_q, mla_q_pad, kv_rope, use_rope);
    let key_mask = emit_indexer(g, cx, scratch, mw, &dims, use_rope, lin, last_key_mask);
    if c.has_own_kv(cx.l) {
        let kv_row = KvRowScratch {
            mla_k16,
            kv_cmpr,
            kv_rope,
        };
        emit_kv_row(g, cx, mw, &dims, &kv_row, use_rope);
    }
    emit_mla_attention(g, cx, scratch, mw, &dims, active_mla_q, key_mask, use_rope);
}

/// Fill `kv_rope` with canonical `+0.0` (`hn + (-hn)`) so NoPE zero-padded tails never carry
/// IEEE `-0.0` sign bits from `hn * 0.0` across chunk heights.
fn emit_canonical_zero_rope(g: &mut Graph, hn: TensorId, kv_rope: TensorId, n: u32) {
    g.push(Op::Scale {
        x: hn,
        dst: kv_rope,
        s: -1.0,
        n,
    });
    g.push(Op::Add {
        a: hn,
        b: kv_rope,
        dst: kv_rope,
        n,
    });
}

/// Project the MLA query `[q_nope | rope]` of every head into `mla_q` (zero-padding the rope
/// tail on NoPE layers into `mla_q_pad` so RoPE layers keep their tighter `mla_q` buffer and
/// the MLA kernels run unchanged).
#[expect(
    clippy::too_many_arguments,
    reason = "query projection passes the layer weights, dims, and NoPE staging handles"
)]
fn emit_query_proj(
    g: &mut Graph,
    cx: &MixerCtx<'_>,
    mw: &MlaW,
    dims: &MlaDims,
    mla_q: TensorId,
    mla_q_pad: Option<TensorId>,
    kv_rope: Option<TensorId>,
    use_rope: bool,
) -> TensorId {
    let MixerCtx {
        c,
        batch,
        ne,
        eps,
        hn,
        attn,
        q,
        ..
    } = *cx;
    let MlaDims {
        qk_nope,
        qk_rope,
        q_head_dim,
        qrow,
        ..
    } = *dims;
    // Q: wq_a (opt) → RMSNorm → wq_b (or wq for lite).
    if let (Some(wq_a), Some(qan)) = (mw.wq_a, mw.q_a_norm) {
        g.push(Op::Linear {
            x: hn,
            weight: wq_a,
            dst: attn,
            m: batch as u32,
            in_f: ne as u32,
            out_f: c.q_lora_rank as u32,
            w_off: 0,
        });
        g.push(Op::RmsNorm {
            x: attn,
            weight: qan,
            dst: attn,
            rows: batch as u32,
            dim: c.q_lora_rank as u32,
            eps,
        });
        g.push(Op::Linear {
            x: attn,
            weight: mw.wq_b,
            dst: mla_q,
            m: batch as u32,
            in_f: c.q_lora_rank as u32,
            out_f: qrow,
            w_off: 0,
        });
        mla_q
    } else if use_rope {
        g.push(Op::Linear {
            x: hn,
            weight: mw.wq_b,
            dst: mla_q,
            m: batch as u32,
            in_f: ne as u32,
            out_f: qrow,
            w_off: 0,
        });
        mla_q
    } else {
        // NoPE layer: `wq` outputs `n_head * key_length` (`qk_nope == key_length`), padded with
        // `qk_rope_dim` zeros per head into `mla_q_pad` so `Op::Mla` shares one uniform layout.
        assert!(
            ne >= qk_rope as usize,
            "embedding_length {ne} must be at least qk_rope_dim {qk_rope}"
        );
        let pad_dst = mla_q_pad.expect("NoPE MLA layer without mla_q_pad scratch");
        let nh = c.layer_n_head(cx.l);
        let kv_rope =
            kv_rope.expect("NoPE MLA layer with qk_rope_dim > 0 without mla_rope scratch");
        let raw_qrow = (nh as u32) * qk_nope;
        g.push(Op::Linear {
            x: hn,
            weight: mw.wq_b,
            dst: q,
            m: batch as u32,
            in_f: ne as u32,
            out_f: raw_qrow,
            w_off: 0,
        });
        emit_canonical_zero_rope(g, hn, kv_rope, (batch as u32) * qk_rope);
        g.push(Op::CopyStrided {
            src: q,
            src_off: 0,
            src_stride: qk_nope,
            dst: pad_dst,
            dst_off: 0,
            dst_stride: q_head_dim,
            rows: (batch * nh) as u32,
            n: qk_nope,
        });
        g.push(Op::CopyStrided {
            src: kv_rope,
            src_off: 0,
            src_stride: 0,
            dst: pad_dst,
            dst_off: qk_nope,
            dst_stride: q_head_dim,
            rows: (batch * nh) as u32,
            n: qk_rope,
        });
        pad_dst
    }
}

/// Gather the trailing `qk_rope` dimensions of each `head_dim`-wide head, apply NORM RoPE, and
/// scatter them back in place (`hy_v4` indexer `[nope | rope]` layout).
#[expect(
    clippy::too_many_arguments,
    reason = "indexer trailing-tail RoPE helper across both Q and K"
)]
fn emit_tail_norm_rope(
    g: &mut Graph,
    x: TensorId,
    qk_rope: u32,
    head_dim: u32,
    n_head: u32,
    batch: usize,
    positions: TensorId,
    theta: f32,
    yarn_ff: Option<TensorId>,
) {
    let total_heads = batch as u32 * n_head;
    let rope_off = head_dim - qk_rope;
    let scratch = g.internal(super::f32_2d(total_heads as usize, qk_rope as usize));
    g.push(Op::CopyStrided {
        src: x,
        src_off: rope_off,
        src_stride: head_dim,
        dst: scratch,
        dst_off: 0,
        dst_stride: qk_rope,
        rows: total_heads,
        n: qk_rope,
    });
    g.push(Op::Rope {
        x: scratch,
        positions,
        dst: scratch,
        rows: batch as u32,
        n_head,
        head_dim: qk_rope,
        rope_dim: qk_rope,
        theta,
        freq_factors: yarn_ff,
        x_stride: 0,
        neox: false,
        backward: false,
        x_off: 0,
        bias: None,
    });
    g.push(Op::CopyStrided {
        src: scratch,
        src_off: 0,
        src_stride: qk_rope,
        dst: x,
        dst_off: rope_off,
        dst_stride: head_dim,
        rows: total_heads,
        n: qk_rope,
    });
}

/// deepseek32's / glm-dsa's / hy_v4's / mistral-large4's lightning indexer. Returns the score mask
/// that hides every key outside its top-k, `None` for a model without an indexer.
#[expect(
    clippy::too_many_arguments,
    reason = "lightning-indexer emit passes the layer's weights, dims, linear closure, and shared mask cursor"
)]
fn emit_indexer(
    g: &mut Graph,
    cx: &MixerCtx<'_>,
    scratch: &MlaScratch,
    mw: &MlaW,
    dims: &MlaDims,
    use_rope: bool,
    lin: &Lin<'_>,
    last_key_mask: &mut Option<TensorId>,
) -> Option<TensorId> {
    let MixerCtx {
        c,
        batch,
        start_pos,
        ne,
        hn,
        attn,
        sub,
        positions,
        yarn_ff,
        v_cache,
        l,
        theta,
        ..
    } = *cx;
    let ix_q_gain = scratch.ix_q_gain;
    let IndexerScratch {
        ix_q,
        ix_k,
        ix_w,
        ix_topk,
        ix_mask,
        ix_top_k,
    } = scratch.ix;
    let MlaDims { qk_rope, .. } = *dims;
    // Runs on EVERY layer, between q_a_norm and the MLA attention, and decides which
    // keys that layer's attention may see. `deepseek32.cpp`'s `// lightning indexer`
    // block, in its order: queries off the same normed low-rank `qr` that `wq_b`
    // consumes (`attn`, which `Op::Mla` only overwrites later), or on `mistral-large4`
    // off `LayerNorm(hn)` (`sub`); keys and per-head weights off the attn-normed input (`hn`).
    //
    // The mask is `None` for deepseek2, which attends every causally-eligible key.
    // The emit reads `mw.indexer`, NOT `c.deepseek32`: a V3.2 model whose indexer
    // weights were not captured therefore takes the `None` arm below and FAILS loudly,
    // instead of quietly running the deepseek2 graph over every key.
    match &mw.indexer {
        None => {
            if c.is_indexer_shared(l) {
                if c.glm5_next {
                    return *last_key_mask;
                }
                return Some(if c.hy_v4 || c.kimi_k31 {
                    last_key_mask.expect("shared indexer layer must follow a full indexer layer")
                } else {
                    ix_mask.expect("shared indexer layer without ix_mask scratch")
                });
            }
            assert!(
                !c.has_full_indexer(l),
                "full indexer layer reached the MLA emit with no lightning-indexer \
                 weights captured — running the deepseek2 graph here would attend \
                 every key instead of the indexer's top-k"
            );
            None
        }
        Some(ix) => {
            if c.glm5_next {
                let tier = cx
                    .kpool_tier
                    .expect("glm5-next full indexer layer without KpoolTier");
                let bias = tier.emit(g, cx, ix, attn, &cx.comp[l], lin);
                *last_key_mask = bias;
                return bias;
            }
            let ix_q = ix_q.expect("indexer model without ix_q scratch");
            let ix_k = ix_k.expect("indexer model without ix_k scratch");
            let ix_w = ix_w.expect("indexer model without ix_w scratch");
            let ix_mask = ix_mask.expect("indexer model without ix_mask scratch");
            let ix_nh = c.indexer_n_head as u32;
            let ix_hd = c.indexer_head_size as u32;
            let kv_len = (start_pos + batch) as u32;
            if c.hy_v4_flash {
                let kpool_tier = cx
                    .hy_v4_flash_kpool
                    .expect("hy_v4_flash indexer layer requires HyV4FlashKpool");
                return Some(emit_hy_v4_flash_pooled_indexer(
                    g, cx, ix, kpool_tier, ix_q, ix_k, ix_w, ix_mask, ix_nh, ix_hd, qk_rope, kv_len,
                ));
            }
            let ix_topk = ix_topk.expect("indexer model without ix_topk scratch");
            let neox = !(c.glm_dsa || c.mistral_large4);
            // The indexer head is `[rope | nope]` — rope FIRST, the OPPOSITE of the
            // MLA head's `[nope | rope]`. `deepseek32` requires a non-empty nope tail while
            // `glm-dsa` and `mistral-large4` allow `indexer_head_size == qk_rope_dim`.
            if c.kimi_k31 {
                // K3.1 indexer queries and keys are unroped.
            } else if c.glm_dsa || c.mistral_large4 || c.dots3note {
                assert!(
                    c.indexer_head_size >= c.qk_rope_dim,
                    "indexer head_size {} must be at least the rope width {}",
                    c.indexer_head_size,
                    c.qk_rope_dim
                );
            } else {
                assert!(
                    c.indexer_head_size > c.qk_rope_dim,
                    "deepseek32 indexer head_size {} must exceed the rope width {} — the \
                     head is [rope | nope] and there has to be a nope part",
                    c.indexer_head_size,
                    c.qk_rope_dim
                );
            }
            // indexer_k = LayerNorm(indexer_attn_k · x), rope'd (when `use_rope`), then cached.
            // ONE key row per token, shared by every indexer query head (MQA).
            g.push(Op::Linear {
                x: hn,
                weight: ix.attn_k,
                dst: ix_k,
                m: batch as u32,
                in_f: ne as u32,
                out_f: ix_hd,
                w_off: 0,
            });
            // Mean-centred LayerNorm WITH bias (`Op::LayerNorm`).
            g.push(Op::LayerNorm {
                x: ix_k,
                weight: ix.k_norm,
                bias: ix.k_norm_b.expect("LayerNorm indexer requires k_norm bias"),
                dst: ix_k,
                rows: batch as u32,
                dim: ix_hd,
                eps: c.norm_eps,
            });
            if c.hy_v4 {
                emit_tail_norm_rope(g, ix_k, qk_rope, ix_hd, 1, batch, positions, theta, yarn_ff);
            } else if use_rope && !c.kimi_k31 {
                // `deepseek32` hardcodes NEOX pairing; `glm-dsa` and `mistral-large4` override
                // `get_rope_params_indexer` to NORM (interleaved pairs).
                g.push(Op::Rope {
                    x: ix_k,
                    positions,
                    dst: ix_k,
                    rows: batch as u32,
                    n_head: 1,
                    head_dim: ix_hd,
                    rope_dim: qk_rope,
                    theta,
                    freq_factors: yarn_ff,
                    x_stride: 0,
                    neox,
                    backward: false,
                    x_off: 0,
                    bias: None,
                });
            }
            // The indexer's own KV cache — a SECOND per-token cache alongside the
            // MLA one, carried on the V side (`crate::seam::kv_row_elems`).
            // Written before the scoring reads it.
            g.push(Op::WriteKv {
                src: ix_k,
                cache: v_cache[l],
                rows: batch as u32,
                row_stride: ix_hd,
                pos: start_pos as u32,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });
            // indexer_q: on `mistral-large4`, LayerNorm(hn) → indexer_attn_q_b → SSMax;
            // elsewhere, indexer_attn_q_b · qr (`attn`).
            if let (Some(qn), Some(qnb)) = (ix.q_norm, ix.q_norm_b) {
                g.push(Op::LayerNorm {
                    x: hn,
                    weight: qn,
                    bias: qnb,
                    dst: sub,
                    rows: batch as u32,
                    dim: ne as u32,
                    eps: c.norm_eps,
                });
                g.push(Op::Linear {
                    x: sub,
                    weight: ix.attn_q_b,
                    dst: ix_q,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: ix_nh * ix_hd,
                    w_off: 0,
                });
            } else {
                g.push(Op::Linear {
                    x: attn,
                    weight: ix.attn_q_b,
                    dst: ix_q,
                    m: batch as u32,
                    in_f: c.q_lora_rank as u32,
                    out_f: ix_nh * ix_hd,
                    w_off: 0,
                });
            }
            if let (Some(ss), Some(sb)) = (ix.ssmax_s, ix.ssmax_b) {
                g.push(Op::Ssmax {
                    x: ix_q,
                    s: ss,
                    b: sb,
                    dst: ix_q,
                    rows: batch as u32,
                    n_head: ix_nh,
                    head_dim: ix_hd,
                    pos: start_pos as u32,
                });
            }
            if c.hy_v4 {
                emit_tail_norm_rope(
                    g, ix_q, qk_rope, ix_hd, ix_nh, batch, positions, theta, yarn_ff,
                );
            } else if use_rope && !c.kimi_k31 {
                g.push(Op::Rope {
                    x: ix_q,
                    positions,
                    dst: ix_q,
                    rows: batch as u32,
                    n_head: ix_nh,
                    head_dim: ix_hd,
                    rope_dim: qk_rope,
                    theta,
                    freq_factors: yarn_ff,
                    x_stride: 0,
                    neox,
                    backward: false,
                    x_off: 0,
                    bias: None,
                });
                // The YaRN magnitude the reference's rope puts on this query and on the
                // cached key, applied to the query alone (`mla_q_rope_gain`).
                if let Some(gain) = ix_q_gain {
                    g.push(Op::MulVec {
                        x: ix_q,
                        vec: gain,
                        dst: ix_q,
                        rows: batch as u32 * ix_nh,
                        n: ix_hd,
                    });
                }
            }
            // Per-head weights `w[t, h]`, UNSCALED — `Op::LightningIndexer` applies
            // the `1/sqrt(head_dim * n_head)` normaliser to the WEIGHT, which is where
            // llama.cpp folds it too ("pre-scale weights to avoid scaling operations
            // on huge indexer_score tensor").
            g.push(Op::Linear {
                x: hn,
                weight: ix.proj,
                dst: ix_w,
                m: batch as u32,
                in_f: ne as u32,
                out_f: ix_nh,
                w_off: 0,
            });
            g.push(Op::LightningIndexer {
                q: ix_q,
                k_cache: v_cache[l],
                weights: ix_w,
                dst: ix_topk,
                rows: batch as u32,
                kv_len,
                n_head: ix_nh,
                head_dim: ix_hd,
                top_k: ix_top_k as u32,
                scale: 1.0 / ((ix_hd * ix_nh) as f32).sqrt(),
                pos: start_pos as u32,
                block_ratio: 1,
            });
            // Expand the indices into the additive `-inf`-outside-top-k score mask the
            // MLA kernels add. llama.cpp materialises the same mask and runs DENSE
            // attention over the full n_kv — the FLOP saving is not taken, only the
            // numerics are faithful (docs/models/deepseek.md § "How top-k feeds attention").
            g.push(Op::TopkMask {
                idx: ix_topk,
                dst: ix_mask,
                rows: batch as u32,
                kv_len,
                top_k: ix_top_k as u32,
                block_ratio: 1,
                pos: start_pos as u32,
                select_tail: false,
            });
            *last_key_mask = Some(ix_mask);
            Some(ix_mask)
        }
    }
}

/// Project the MLA key row, norm its compressed latent and rope its `k_pe` (or zero-pad the rope
/// tail on NoPE layers), and write it to the layer's cache.
fn emit_kv_row(
    g: &mut Graph,
    cx: &MixerCtx<'_>,
    mw: &MlaW,
    dims: &MlaDims,
    kv_row: &KvRowScratch,
    use_rope: bool,
) {
    let KvRowScratch {
        mla_k16,
        kv_cmpr,
        kv_rope,
    } = *kv_row;
    let MixerCtx {
        c,
        batch,
        start_pos,
        ne,
        eps,
        hn,
        positions,
        yarn_ff,
        k_cache,
        l,
        theta,
        ..
    } = *cx;
    let MlaDims {
        key_len,
        qk_rope,
        kv_lora,
        ..
    } = *dims;
    let wkv_a_mqa = mw.wkv_a_mqa.expect("own-KV MLA layer without wkv_a_mqa");
    let kv_a_norm = mw.kv_a_norm.expect("own-KV MLA layer without kv_a_norm");
    if qk_rope == 0 {
        g.push(Op::Linear {
            x: hn,
            weight: wkv_a_mqa,
            dst: kv_cmpr,
            m: batch as u32,
            in_f: ne as u32,
            out_f: kv_lora,
            w_off: 0,
        });
        g.push(Op::RmsNorm {
            x: kv_cmpr,
            weight: kv_a_norm,
            dst: kv_cmpr,
            rows: batch as u32,
            dim: kv_lora,
            eps,
        });
        g.push(Op::WriteKv {
            src: kv_cmpr,
            cache: k_cache[l],
            rows: batch as u32,
            row_stride: kv_lora,
            pos: start_pos as u32,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        return;
    }
    let kv_rope = kv_rope.expect("MLA layer with qk_rope_dim > 0 without mla_rope scratch");
    if !use_rope {
        g.push(Op::Linear {
            x: hn,
            weight: wkv_a_mqa,
            dst: kv_cmpr,
            m: batch as u32,
            in_f: ne as u32,
            out_f: kv_lora,
            w_off: 0,
        });
        g.push(Op::RmsNorm {
            x: kv_cmpr,
            weight: kv_a_norm,
            dst: kv_cmpr,
            rows: batch as u32,
            dim: kv_lora,
            eps,
        });
        emit_canonical_zero_rope(g, hn, kv_rope, (batch as u32) * qk_rope);
        g.push(Op::CopyStrided {
            src: kv_cmpr,
            src_off: 0,
            src_stride: kv_lora,
            dst: mla_k16,
            dst_off: 0,
            dst_stride: key_len,
            rows: batch as u32,
            n: kv_lora,
        });
        g.push(Op::CopyStrided {
            src: kv_rope,
            src_off: 0,
            src_stride: 0,
            dst: mla_k16,
            dst_off: kv_lora,
            dst_stride: key_len,
            rows: batch as u32,
            n: qk_rope,
        });
        g.push(Op::WriteKv {
            src: mla_k16,
            cache: k_cache[l],
            rows: batch as u32,
            row_stride: key_len,
            pos: start_pos as u32,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        return;
    }
    // KV: wkv_a_mqa → mla_k16 (f32). Split into kv_cmpr and k_pe, norm+rope, reassemble.
    g.push(Op::Linear {
        x: hn,
        weight: wkv_a_mqa,
        dst: mla_k16,
        m: batch as u32,
        in_f: ne as u32,
        out_f: key_len,
        w_off: 0,
    });
    // Extract kv_cmpr (first kv_lora columns), norm it.
    g.push(Op::CopyStrided {
        src: mla_k16,
        src_off: 0,
        src_stride: key_len,
        dst: kv_cmpr,
        dst_off: 0,
        dst_stride: kv_lora,
        rows: batch as u32,
        n: kv_lora,
    });
    g.push(Op::RmsNorm {
        x: kv_cmpr,
        weight: kv_a_norm,
        dst: kv_cmpr,
        rows: batch as u32,
        dim: kv_lora,
        eps,
    });
    // Copy normed kv_cmpr back.
    g.push(Op::CopyStrided {
        src: kv_cmpr,
        src_off: 0,
        src_stride: kv_lora,
        dst: mla_k16,
        dst_off: 0,
        dst_stride: key_len,
        rows: batch as u32,
        n: kv_lora,
    });
    if !c.kimi_linear && !c.kimi_k3 && qk_rope > 0 {
        // Extract k_pe (last qk_rope columns), optional k_norm (`dots3note`), rope it.
        g.push(Op::CopyStrided {
            src: mla_k16,
            src_off: kv_lora,
            src_stride: key_len,
            dst: kv_rope,
            dst_off: 0,
            dst_stride: qk_rope,
            rows: batch as u32,
            n: qk_rope,
        });
        if let Some(k_norm) = mw.k_norm {
            g.push(Op::RmsNorm {
                x: kv_rope,
                weight: k_norm,
                dst: kv_rope,
                rows: batch as u32,
                dim: qk_rope,
                eps,
            });
        }
        g.push(Op::Rope {
            x: kv_rope,
            positions,
            dst: kv_rope,
            rows: batch as u32,
            n_head: 1,
            head_dim: qk_rope,
            rope_dim: qk_rope,
            theta,
            freq_factors: yarn_ff,
            x_stride: 0,
            // NORM (interleaved pairs) — DeepSeek's main rope, and NOT the NEOX one
            // `emit_indexer` hardcodes. All five DeepSeek arches report
            // `LLAMA_ROPE_TYPE_NORM` from `llama_model_rope_type`.
            neox: false,
            backward: false,
            x_off: 0,
            bias: None,
        });
        // Copy roped k_pe back.
        g.push(Op::CopyStrided {
            src: kv_rope,
            src_off: 0,
            src_stride: qk_rope,
            dst: mla_k16,
            dst_off: kv_lora,
            dst_stride: key_len,
            rows: batch as u32,
            n: qk_rope,
        });
    }
    // WriteKv.
    g.push(Op::WriteKv {
        src: mla_k16,
        cache: k_cache[l],
        rows: batch as u32,
        row_stride: key_len,
        pos: start_pos as u32,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
}

/// The scale `Op::Mla` multiplies its scores by: `mscale²` over `√q_head_dim`, with `mscale`
/// from [`crate::config::mla_score_mscale`], or plain `1 / √key_length_mla` on `mistral-large4`.
pub(super) fn mla_score_scale(c: &Config, dims: &MlaDims) -> f32 {
    if c.mistral_large4 {
        return 1.0 / (c.key_length as f32).sqrt();
    }
    let MlaDims {
        qk_nope, qk_rope, ..
    } = *dims;
    if c.kimi_linear || c.kimi_k3 || c.glm5_next || c.bailingmoe3 || c.dots3note {
        return 1.0 / ((qk_nope + qk_rope) as f32).sqrt();
    }
    // YaRN mscale² adjustment, applied as a CONSTANT — not gated on context length: the
    // interpolated frequencies soften the attention, so the score is boosted by `mscale²`. ggml's
    // rope ALSO scales the q_pe/k_pe vectors themselves; that reaches only the rotary half of the
    // score, so it cannot be folded into this whole-score scale — the `mla_q_gain` multiply in
    // `emit_mla_attention` applies it (`Config::mla_rope_magnitude`), and the kernels need only
    // the frequency divisors.
    let mscale = crate::config::mla_score_mscale(
        c.deepseek2_arch,
        c.rope_scaling_yarn,
        c.rope_yarn_ext_factor,
        c.rope_yarn_attn_factor,
        c.rope_scaling_factor,
        c.rope_yarn_log_mul,
        c.rope_attn_factor,
    );
    mscale * mscale / ((qk_nope + qk_rope) as f32).sqrt()
}

/// The MLA attention over the cached keys, and `wo` into `sub`.
#[expect(
    clippy::too_many_arguments,
    reason = "shared MLA attention emit passes the layer's handles and rope toggle"
)]
fn emit_mla_attention(
    g: &mut Graph,
    cx: &MixerCtx<'_>,
    scratch: &MlaScratch,
    mw: &MlaW,
    dims: &MlaDims,
    mla_q: TensorId,
    key_mask: Option<TensorId>,
    use_rope: bool,
) {
    let mla_q_gain = scratch.mla_q_gain;
    let MixerCtx {
        c,
        batch,
        start_pos,
        ne,
        hn,
        sub,
        attn,
        yarn_ff,
        k_cache,
        l,
        theta,
        mask,
        ..
    } = *cx;
    let MlaDims {
        qk_nope,
        qk_rope,
        q_head_dim,
        qrow,
        kv_lora,
        v_hd,
        ..
    } = *dims;
    let kv_src = c.kv_src_layer(l);
    let nh = c.layer_n_head(l);
    // MLA attention (the kernel handles q_pe rope internally).
    let mut mla_scale = mla_score_scale(c, dims);
    // ggml's rope also scales q_pe and k_pe by the YaRN magnitude; that is the query
    // rotary gain here (`mla_q_rope_gain`). Rope is linear, so scaling before the
    // kernel ropes q_pe is exact. NoPE layers run no rope, so they skip the gain.
    if use_rope
        && c.qk_rope_dim > 0
        && let Some(gain) = mla_q_gain
    {
        g.push(Op::MulVec {
            x: mla_q,
            vec: gain,
            dst: mla_q,
            rows: (batch * nh) as u32,
            n: q_head_dim,
        });
    }
    // Mistral-Large-3's attention temperature (`Config::attn_temp_scale`). The
    // reference multiplies each row of the absorbed query `[q_nope·wk_b | rope(q_pe)]`
    // by its position's factor; absorption and rope are linear in the query, so
    // scaling the query before the kernel does both gives the same scores. For a
    // single-row non-replay step (`batch == 1`), every element of the query shares
    // one scalar factor and `mla_q` has no consumer after `Op::Mla`, so we fold
    // that scalar directly into `Op::Mla::scale` instead of dispatching `Op::AttnTemp`.
    if let Some(factor) = super::attn_temp_scalar(c, start_pos, batch, g.replay_only) {
        mla_scale *= factor;
    } else if let Some(op) = super::attn_temp_op(c, mla_q, qrow, start_pos, batch, g.replay_only) {
        g.push(op);
    }
    // Mistral-Large-4's per-head SSMax scale on the query before attention.
    if let (Some(ss), Some(sb)) = (mw.attn_ssmax_s, mw.attn_ssmax_b) {
        g.push(Op::Ssmax {
            x: mla_q,
            s: ss,
            b: sb,
            dst: mla_q,
            rows: batch as u32,
            n_head: nh as u32,
            head_dim: q_head_dim,
            pos: start_pos as u32,
        });
    }
    // Scale `q_nope` before `Op::Mla` when `attn_k_b.scale` is non-1.0.
    if let Some(&s) = cx.weight_scales.get(&mw.wk_b) {
        let total_heads = (batch * nh) as u32;
        if qk_rope == 0 {
            g.push(Op::Scale {
                x: mla_q,
                dst: mla_q,
                s,
                n: total_heads * qk_nope,
            });
        } else {
            let tmp = g.internal(super::f32_2d(batch * nh, qk_nope as usize));
            g.push(Op::CopyStrided {
                src: mla_q,
                src_off: 0,
                src_stride: q_head_dim,
                dst: tmp,
                dst_off: 0,
                dst_stride: qk_nope,
                rows: total_heads,
                n: qk_nope,
            });
            g.push(Op::Scale {
                x: tmp,
                dst: tmp,
                s,
                n: total_heads * qk_nope,
            });
            g.push(Op::CopyStrided {
                src: tmp,
                src_off: 0,
                src_stride: qk_nope,
                dst: mla_q,
                dst_off: 0,
                dst_stride: q_head_dim,
                rows: total_heads,
                n: qk_nope,
            });
        }
    }
    g.push(Op::Mla {
        q: mla_q,
        k_cache: k_cache[kv_src],
        wk_b: mw.wk_b,
        wv_b: mw.wv_b,
        dst: attn,
        rows: batch as u32,
        kv_len: (start_pos + batch) as u32,
        n_head: nh as u32,
        q_head_dim,
        kv_lora_rank: kv_lora,
        qk_nope_dim: qk_nope,
        qk_rope_dim: qk_rope,
        v_head_dim: v_hd,
        scale: mla_scale,
        mask,
        pos: start_pos as u32,
        theta: if c.kimi_linear || c.kimi_k3 || c.glm5_next {
            0.0
        } else {
            theta
        },
        freq_factors: yarn_ff,
        key_bias: key_mask,
        sinks: mw.sinks,
    });
    if let Some(&s) = cx.weight_scales.get(&mw.wv_b) {
        g.push(Op::Scale {
            x: attn,
            dst: attn,
            s,
            n: (batch * nh) as u32 * v_hd,
        });
    }
    if let Some(wgate) = mw.wqkv_gate {
        let gate_dim = (nh as u32) * v_hd;
        let gate_buf = g.internal(super::f32_2d(batch, gate_dim as usize));
        g.push(Op::Linear {
            x: hn,
            weight: wgate,
            dst: gate_buf,
            m: batch as u32,
            in_f: ne as u32,
            out_f: gate_dim,
            w_off: 0,
        });
        g.push(Op::GatedAct {
            gate: gate_buf,
            up: attn,
            dst: attn,
            rows: batch as u32,
            nff: gate_dim,
            act: infr_core::graph::Activation::Sigmoid,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: None,
        });
    } else if let Some(hgate) = mw.head_gate {
        let gate_buf = g.internal(super::f32_2d(batch, nh));
        g.push(Op::Linear {
            x: hn,
            weight: hgate,
            dst: gate_buf,
            m: batch as u32,
            in_f: ne as u32,
            out_f: nh as u32,
            w_off: 0,
        });
        g.push(Op::HeadGate {
            x: attn,
            gate: gate_buf,
            dst: attn,
            rows: batch as u32,
            n_head: nh as u32,
            head_dim: v_hd,
        });
    }
    // wo projection into `sub`. The residual add is NOT emitted here: every mixer arm
    // leaves its sublayer output in `sub` and `emit_ffn_input` (in `layer`) closes the wrap
    // (`hidden += sub`, or the hyper-connection POST for V4). Pushing one here too
    // added the attention output to the residual stream TWICE on every DeepSeek2
    // layer, which cost V2-Lite's next-token distribution 0.33 probability cosine
    // against llama.cpp at a ten-token prompt. Guarded by
    // `synthetic_deepseek2_attention_enters_the_residual_once`.
    g.push(Op::Linear {
        x: attn,
        weight: mw.wo,
        dst: sub,
        m: batch as u32,
        in_f: (nh as u32) * v_hd,
        out_f: ne as u32,
        w_off: 0,
    });
}

/// Emit `hy_v4_flash`'s pooled sparse indexer (`IndexPool` + `RmsNorm` + tail RoPE +
/// `IndexPoolSelect`), returning the expanded additive key mask `[batch, kv_len]`.
#[expect(
    clippy::too_many_arguments,
    reason = "pooled indexer emit passes the layer weights, pool tier, scratch handles, and dimensions"
)]
fn emit_hy_v4_flash_pooled_indexer(
    g: &mut Graph,
    cx: &MixerCtx<'_>,
    ix: &IndexerW,
    kpool_tier: HyV4FlashKpool,
    ix_q: TensorId,
    ix_k: TensorId,
    ix_w: TensorId,
    ix_mask: TensorId,
    ix_nh: u32,
    ix_hd: u32,
    qk_rope: u32,
    kv_len: u32,
) -> TensorId {
    let MixerCtx {
        c,
        batch,
        start_pos,
        ne,
        hn,
        attn,
        positions,
        yarn_ff,
        v_cache,
        l,
        theta,
        ..
    } = *cx;
    let pool_v = ix
        .pool_value
        .expect("hy_v4_flash pooled indexer requires pool_value");
    let pool_g = ix
        .pool_gate
        .expect("hy_v4_flash pooled indexer requires pool_gate");
    let pool_ape = ix
        .pool_ape
        .expect("hy_v4_flash pooled indexer requires pool_ape");
    let pool_norm = ix
        .pool_norm
        .expect("hy_v4_flash pooled indexer requires pool_norm");

    // 1. Key projection + weight-only RMSNorm, then value & gate projections packed [v | g].
    g.push(Op::Linear {
        x: hn,
        weight: ix.attn_k,
        dst: ix_k,
        m: batch as u32,
        in_f: ne as u32,
        out_f: ix_hd,
        w_off: 0,
    });
    g.push(Op::RmsNorm {
        x: ix_k,
        weight: ix.k_norm,
        dst: ix_k,
        rows: batch as u32,
        dim: ix_hd,
        eps: c.rms_eps,
    });
    let iv = g.internal(super::f32_2d(batch, ix_hd as usize));
    let ig = g.internal(super::f32_2d(batch, ix_hd as usize));
    g.push(Op::Linear {
        x: ix_k,
        weight: pool_v,
        dst: iv,
        m: batch as u32,
        in_f: ix_hd,
        out_f: ix_hd,
        w_off: 0,
    });
    g.push(Op::Linear {
        x: ix_k,
        weight: pool_g,
        dst: ig,
        m: batch as u32,
        in_f: ix_hd,
        out_f: ix_hd,
        w_off: 0,
    });
    let packed = g.internal(super::f32_2d(batch, 2 * ix_hd as usize));
    g.push(Op::CopyStrided {
        src: iv,
        src_off: 0,
        src_stride: ix_hd,
        dst: packed,
        dst_off: 0,
        dst_stride: 2 * ix_hd,
        rows: batch as u32,
        n: ix_hd,
    });
    g.push(Op::CopyStrided {
        src: ig,
        src_off: 0,
        src_stride: ix_hd,
        dst: packed,
        dst_off: ix_hd,
        dst_stride: 2 * ix_hd,
        rows: batch as u32,
        n: ix_hd,
    });
    g.push(Op::WriteKv {
        src: packed,
        cache: v_cache[l],
        rows: batch as u32,
        row_stride: 2 * ix_hd,
        pos: start_pos as u32,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });

    // 2. Gather pools via IndexPool, norm, and tail-rope at pool_pos.
    let pooled = g.internal(super::f32_2d(kpool_tier.n_pool as usize, ix_hd as usize));
    g.push(Op::IndexPool {
        k_cache: v_cache[l],
        pool_idxs: kpool_tier.pool_idxs,
        ape: pool_ape,
        dst: pooled,
        n_pool: kpool_tier.n_pool,
        kpool: kpool_tier.kpool,
        n_embd: ix_hd,
    });
    g.push(Op::RmsNorm {
        x: pooled,
        weight: pool_norm,
        dst: pooled,
        rows: kpool_tier.n_pool,
        dim: ix_hd,
        eps: c.rms_eps,
    });
    emit_tail_norm_rope(
        g,
        pooled,
        qk_rope,
        ix_hd,
        1,
        kpool_tier.n_pool as usize,
        kpool_tier.pool_pos,
        theta,
        yarn_ff,
    );

    // 3. Query projection off attn_q_a_norm output (`attn`), tail-rope, weights, and pool select.
    g.push(Op::Linear {
        x: attn,
        weight: ix.attn_q_b,
        dst: ix_q,
        m: batch as u32,
        in_f: c.q_lora_rank as u32,
        out_f: ix_nh * ix_hd,
        w_off: 0,
    });
    emit_tail_norm_rope(
        g, ix_q, qk_rope, ix_hd, ix_nh, batch, positions, theta, yarn_ff,
    );
    g.push(Op::Linear {
        x: hn,
        weight: ix.proj,
        dst: ix_w,
        m: batch as u32,
        in_f: ne as u32,
        out_f: ix_nh,
        w_off: 0,
    });
    g.push(Op::IndexPoolSelect {
        q: ix_q,
        k_pooled: pooled,
        weights: ix_w,
        pool_mask: kpool_tier.pool_mask,
        pool_idxs: kpool_tier.pool_idxs,
        tail_idxs: kpool_tier.tail_idxs,
        dst: ix_mask,
        rows: batch as u32,
        kv_len,
        n_pool: kpool_tier.n_pool,
        kpool: kpool_tier.kpool,
        n_head: ix_nh,
        head_dim: ix_hd,
        n_top_pool: kpool_tier.n_top_pool,
        scale: 1.0 / ((ix_hd * ix_nh) as f32).sqrt(),
        pos: start_pos as u32,
    });
    ix_mask
}

#[cfg(test)]
#[path = "mla_tests.rs"]
mod tests;
