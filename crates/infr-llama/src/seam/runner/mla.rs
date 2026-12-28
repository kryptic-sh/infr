//! The DeepSeek V2+ MLA mixer's emit (`MixerW::Mla`), with deepseek32's lightning indexer.
use super::MixerCtx;
use crate::Config;
use crate::seam::weights::MlaW;
use infr_core::graph::{Graph, Op};
use infr_core::tensor::TensorId;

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
    kv_rope: TensorId,
}

/// The MLA head widths, in the types the ops take.
#[derive(Clone, Copy)]
struct MlaDims {
    key_len: u32,
    qk_nope: u32,
    qk_rope: u32,
    q_head_dim: u32,
    qrow: u32,
    kv_lora: u32,
    v_hd: u32,
}

/// Emit a DeepSeek V2+ MLA layer's attention (`MixerW::Mla`), with deepseek32's / hy_v4's
/// lightning indexer, into `sub`.
pub(super) fn emit_mla(
    g: &mut Graph,
    cx: &MixerCtx<'_>,
    scratch: &MlaScratch,
    mw: &MlaW,
    last_key_mask: &mut Option<TensorId>,
) {
    let c = cx.c;
    let MlaScratch {
        mla_q,
        mla_k16,
        mla_kv_cmpr,
        mla_rope,
        ..
    } = *scratch;
    // DeepSeek V2+ MLA — absorbed form, in the graph's scratch tensors.
    let mla_q = mla_q.expect("deepseek2 model without mla_q scratch");
    let mla_k16 = mla_k16.expect("deepseek2 model without mla_k16 scratch");
    let kv_cmpr = mla_kv_cmpr.expect("deepseek2 model without mla_kv_cmpr scratch");
    let kv_rope = mla_rope.expect("deepseek2 model without mla_rope scratch");
    let key_len = (c.kv_lora_rank + c.qk_rope_dim) as u32;
    let qk_nope = c.head_k_mla as u32;
    let qk_rope = c.qk_rope_dim as u32;
    let q_head_dim = qk_nope + qk_rope;
    let qrow = (c.n_head as u32) * q_head_dim;
    let kv_lora = c.kv_lora_rank as u32;
    let v_hd = c.v_head_dim as u32;
    let dims = MlaDims {
        key_len,
        qk_nope,
        qk_rope,
        q_head_dim,
        qrow,
        kv_lora,
        v_hd,
    };

    emit_query_proj(g, cx, mw, &dims, mla_q);
    let key_mask = emit_indexer(g, cx, scratch, mw, &dims, last_key_mask);
    let kv_row = KvRowScratch {
        mla_k16,
        kv_cmpr,
        kv_rope,
    };
    emit_kv_row(g, cx, mw, &dims, &kv_row);
    emit_mla_attention(g, cx, scratch, mw, &dims, mla_q, key_mask);
}

/// Project the MLA query `[q_nope | rope]` of every head into `mla_q`.
fn emit_query_proj(g: &mut Graph, cx: &MixerCtx<'_>, mw: &MlaW, dims: &MlaDims, mla_q: TensorId) {
    let MixerCtx {
        c,
        batch,
        ne,
        eps,
        hn,
        attn,
        ..
    } = *cx;
    let MlaDims { qrow, .. } = *dims;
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
    } else {
        g.push(Op::Linear {
            x: hn,
            weight: mw.wq_b,
            dst: mla_q,
            m: batch as u32,
            in_f: ne as u32,
            out_f: qrow,
            w_off: 0,
        });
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

/// deepseek32's / hy_v4's lightning indexer. Returns the score mask that hides every key outside
/// its top-k, `None` for a model without an indexer.
fn emit_indexer(
    g: &mut Graph,
    cx: &MixerCtx<'_>,
    scratch: &MlaScratch,
    mw: &MlaW,
    dims: &MlaDims,
    last_key_mask: &mut Option<TensorId>,
) -> Option<TensorId> {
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
    // consumes (`attn`, which `Op::Mla` only overwrites later), keys and per-head
    // weights off the attn-normed input (`hn` — llama.cpp's `cur`).
    //
    // The mask is `None` for deepseek2, which attends every causally-eligible key.
    // The emit reads `mw.indexer`, NOT `c.deepseek32`: a V3.2 model whose indexer
    // weights were not captured therefore takes the `None` arm below and FAILS loudly,
    // instead of quietly running the deepseek2 graph over every key.
    match &mw.indexer {
        None => {
            if c.has_indexer() && !c.is_indexer_full(l) {
                return Some(if c.hy_v4 {
                    last_key_mask
                        .expect("hy_v4 shared indexer layer must follow a full indexer layer")
                } else {
                    ix_mask.expect("glm-dsa shared indexer layer without ix_mask scratch")
                });
            }
            assert!(
                !c.has_indexer(),
                "full indexer layer reached the MLA emit with no lightning-indexer \
                 weights captured — running the deepseek2 graph here would attend \
                 every key instead of the indexer's top-k"
            );
            None
        }
        Some(ix) => {
            let ix_q = ix_q.expect("indexer model without ix_q scratch");
            let ix_k = ix_k.expect("indexer model without ix_k scratch");
            let ix_w = ix_w.expect("indexer model without ix_w scratch");
            let ix_topk = ix_topk.expect("indexer model without ix_topk scratch");
            let ix_mask = ix_mask.expect("indexer model without ix_mask scratch");
            let ix_nh = c.indexer_n_head as u32;
            let ix_hd = c.indexer_head_size as u32;
            let kv_len = (start_pos + batch) as u32;
            let neox = !c.glm_dsa;
            // The indexer head is `[rope | nope]` — rope FIRST, the OPPOSITE of the
            // MLA head's `[nope | rope]`. `deepseek32` requires a non-empty nope tail while
            // `glm-dsa` allows `indexer_head_size == qk_rope_dim`.
            if c.glm_dsa {
                assert!(
                    c.indexer_head_size >= c.qk_rope_dim,
                    "glm-dsa indexer head_size {} must be at least the rope width {}",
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
            // indexer_k = LayerNorm(indexer_attn_k · x), rope'd, then cached. ONE key
            // row per token, shared by every indexer query head (MQA).
            g.push(Op::Linear {
                x: hn,
                weight: ix.attn_k,
                dst: ix_k,
                m: batch as u32,
                in_f: ne as u32,
                out_f: ix_hd,
                w_off: 0,
            });
            // A real mean-centred LayerNorm WITH bias (`Op::LayerNorm`), on its own
            // hardcoded 1e-6 epsilon — not the GGUF's RMS epsilon. The only non-RMS
            // norm in the DeepSeek family.
            g.push(Op::LayerNorm {
                x: ix_k,
                weight: ix.k_norm,
                bias: ix.k_norm_b,
                dst: ix_k,
                rows: batch as u32,
                dim: ix_hd,
                eps: c.norm_eps,
            });
            if c.hy_v4 {
                emit_tail_norm_rope(g, ix_k, qk_rope, ix_hd, 1, batch, positions, theta, yarn_ff);
            } else {
                // `deepseek32` hardcodes NEOX pairing; `glm-dsa` overrides `get_rope_params_indexer`
                // to NORM (interleaved pairs).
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
            // 576-wide MLA one, carried on the V side this arch leaves unused (see
            // `crate::seam::kv_row_elems`). Written before the scoring reads it.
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
            // indexer_q = indexer_attn_q_b · qr, same `[rope | nope]` head, same NEOX
            // rope. Not cached — queries never are.
            g.push(Op::Linear {
                x: attn,
                weight: ix.attn_q_b,
                dst: ix_q,
                m: batch as u32,
                in_f: c.q_lora_rank as u32,
                out_f: ix_nh * ix_hd,
                w_off: 0,
            });
            if c.hy_v4 {
                emit_tail_norm_rope(
                    g, ix_q, qk_rope, ix_hd, ix_nh, batch, positions, theta, yarn_ff,
                );
            } else {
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
            }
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
            });
            *last_key_mask = Some(ix_mask);
            Some(ix_mask)
        }
    }
}

/// Project the MLA key row, norm its compressed latent and rope its `k_pe`, and write it to
/// the layer's cache.
fn emit_kv_row(g: &mut Graph, cx: &MixerCtx<'_>, mw: &MlaW, dims: &MlaDims, kv_row: &KvRowScratch) {
    let KvRowScratch {
        mla_k16,
        kv_cmpr,
        kv_rope,
    } = *kv_row;
    let MixerCtx {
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
    // KV: wkv_a_mqa → mla_k16 (f32). Split into kv_cmpr and k_pe, norm+rope, reassemble.
    g.push(Op::Linear {
        x: hn,
        weight: mw.wkv_a_mqa,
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
        weight: mw.kv_a_norm,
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
    // Extract k_pe (last qk_rope columns), rope it.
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
/// from [`crate::config::mla_score_mscale`].
fn mla_score_scale(c: &Config, dims: &MlaDims) -> f32 {
    let MlaDims {
        qk_nope, qk_rope, ..
    } = *dims;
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
fn emit_mla_attention(
    g: &mut Graph,
    cx: &MixerCtx<'_>,
    scratch: &MlaScratch,
    mw: &MlaW,
    dims: &MlaDims,
    mla_q: TensorId,
    key_mask: Option<TensorId>,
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
    // MLA attention (the kernel handles q_pe rope internally).
    let mla_scale = mla_score_scale(c, dims);
    // ggml's rope also scales q_pe and k_pe by the YaRN magnitude; that is the query
    // rotary gain here (`mla_q_rope_gain`). Rope is linear, so scaling before the
    // kernel ropes q_pe is exact.
    if let Some(gain) = mla_q_gain {
        g.push(Op::MulVec {
            x: mla_q,
            vec: gain,
            dst: mla_q,
            rows: (batch * c.n_head) as u32,
            n: q_head_dim,
        });
    }
    // Mistral-Large-3's attention temperature (`Config::attn_temp_scale`). The
    // reference multiplies each row of the absorbed query `[q_nope·wk_b | rope(q_pe)]`
    // by its position's factor; absorption and rope are linear in the query, so
    // scaling the query before the kernel does both gives the same scores.
    if let Some(op) = super::attn_temp_op(c, mla_q, qrow, start_pos, batch) {
        g.push(op);
    }
    g.push(Op::Mla {
        q: mla_q,
        k_cache: k_cache[l],
        wk_b: mw.wk_b,
        wv_b: mw.wv_b,
        dst: attn,
        rows: batch as u32,
        kv_len: (start_pos + batch) as u32,
        n_head: c.n_head as u32,
        q_head_dim,
        kv_lora_rank: kv_lora,
        qk_nope_dim: qk_nope,
        qk_rope_dim: qk_rope,
        v_head_dim: v_hd,
        scale: mla_scale,
        mask,
        pos: start_pos as u32,
        theta,
        freq_factors: yarn_ff,
        key_bias: key_mask,
        sinks: mw.sinks,
    });
    if let Some(wgate) = mw.wqkv_gate {
        let gate_dim = (c.n_head as u32) * v_hd;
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
        in_f: (c.n_head as u32) * v_hd,
        out_f: ne as u32,
        w_off: 0,
    });
}

#[cfg(test)]
#[path = "mla_tests.rs"]
mod tests;
