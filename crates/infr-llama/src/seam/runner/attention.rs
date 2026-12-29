//! The plain attention mixer's emit (`MixerW::Attn`): projections, rope, KV writes, the attention
//! and the output projection.
use super::handles::SharedKvHandle;
use super::{MixerCtx, f32d};
use crate::hadamard::Site;
use crate::seam::weights::{AttnW, LayerW};
use infr_core::graph::{Activation, Graph, Op};
use infr_core::tensor::{DType, TensorDesc, TensorId};

/// The plain attention mixer's scratch tensors.
#[derive(Clone, Copy)]
pub(super) struct AttnScratch {
    pub(super) qkvbuf: Option<TensorId>,
    pub(super) k: TensorId,
    pub(super) v: TensorId,
    pub(super) qg: TensorId,
    pub(super) k16: TensorId,
    pub(super) v_ones: Option<TensorId>,
    pub(super) q_positions: TensorId,
    pub(super) fuse_qkv: bool,
}

/// One plain attention layer's widths, rope and KV source.
#[derive(Clone, Copy)]
pub(super) struct AttnLayer {
    pub(super) qrow: usize,
    pub(super) kvrow: usize,
    pub(super) hd: usize,
    pub(super) nkv: usize,
    pub(super) own_kv: bool,
    pub(super) kv_src: usize,
    pub(super) nope: bool,
    pub(super) rope_dim: usize,
    pub(super) layer_ff: Option<TensorId>,
    pub(super) l2norm: Option<TensorId>,
    pub(super) scale: f32,
}

/// The graph builder's linear-layer helper, as `emit_attention` takes it.
pub(super) type Lin<'a> =
    dyn Fn(&mut Graph, TensorId, TensorId, TensorId, usize, usize, usize) + 'a;

/// Whether the Q projection bias folds into the fused Rope prologue instead of a standalone
/// `AddBias`.
fn q_bias_folded(cx: &MixerCtx<'_>, layer: &AttnLayer, aw: &AttnW, replay_only: bool) -> bool {
    cx.attn_bias_ok
        && aw.q_norm.is_none()
        && !layer.nope
        && layer.layer_ff.is_none()
        && query_temperature(cx, layer, replay_only).is_none()
}

/// The attention temperature of this batch's query rows, `mistral3`'s. It scales the projected
/// query before the rope, which the rope, being linear, carries through; the reference scales
/// the roped query. A batch that has one reads Q on its own, after its bias.
fn query_temperature(cx: &MixerCtx<'_>, layer: &AttnLayer, replay_only: bool) -> Option<Op> {
    super::attn_temp_op(
        cx.c,
        cx.q,
        layer.qrow as u32,
        cx.start_pos,
        cx.batch,
        replay_only,
    )
}

/// Whether the K projection bias folds into the fused Rope/WriteKv prologue.
fn k_bias_folded(cx: &MixerCtx<'_>, layer: &AttnLayer, aw: &AttnW) -> bool {
    cx.attn_bias_ok
        && aw.k_norm.is_none()
        && !layer.nope
        && layer.layer_ff.is_none()
        && layer.l2norm.is_none()
}

/// Emit a plain attention layer's mixer (`MixerW::Attn`): the projections, rope, the KV writes,
/// the attention and the output projection into `sub`.
#[expect(
    clippy::too_many_arguments,
    reason = "attention emit threads graph, context, scratch, layer geometry, weights, linear helper, and optional shared-KV tap"
)]
pub(super) fn emit_attention(
    g: &mut Graph,
    cx: &MixerCtx<'_>,
    scratch: &AttnScratch,
    layer: &AttnLayer,
    lw: &LayerW,
    aw: &AttnW,
    lin: &Lin<'_>,
    tap_shared_kv: bool,
    shared_kv_out: &mut Vec<SharedKvHandle>,
) {
    let key_bias = match (cx.qsa_tier, aw.qsa.as_ref()) {
        (Some(tier), Some(qsa)) => tier.emit(g, cx, qsa, &cx.comp[cx.l], lin),
        _ => None,
    };
    let msa_sel = match (cx.msa_tier, aw.qsa.as_ref()) {
        (Some(tier), Some(msa)) => Some(tier.emit(
            g,
            cx,
            msa,
            &cx.comp[cx.l],
            layer.layer_ff,
            layer.rope_dim,
            lin,
        )),
        _ => None,
    };
    emit_projections(g, cx, scratch, layer, aw, lin);
    if let Some(op) = query_temperature(cx, layer, g.replay_only) {
        g.push(op);
    }
    if layer.own_kv {
        emit_kv_write(g, cx, scratch, layer, aw, lin, tap_shared_kv, shared_kv_out);
    }
    let q_attn = emit_query_rope(g, cx, scratch, layer, aw);
    emit_attend(g, cx, layer, aw.sinks, key_bias, msa_sel, q_attn);
    emit_output(g, cx, scratch, layer, lw, aw, lin);
}

/// Whether the fused-QKV prefill buffer can feed the K/V consumers directly (strided reads, with
/// biases folded into Rope/WriteKv when the file has q/k/v biases). Q reads directly too unless a
/// batch has an attention temperature, which scales the projected query before rope: then Q is
/// copied out alone, after its bias, while K and V stay strided.
fn kv_direct(cx: &MixerCtx<'_>, scratch: &AttnScratch, layer: &AttnLayer, aw: &AttnW) -> bool {
    let AttnScratch {
        qkvbuf,
        v_ones,
        fuse_qkv,
        ..
    } = *scratch;
    let AttnLayer {
        nope,
        own_kv,
        layer_ff,
        l2norm,
        ..
    } = *layer;
    let has_bias = aw.qb.is_some() || aw.kb.is_some() || aw.vb.is_some();
    fuse_qkv
        && qkvbuf.is_some()
        && cx.attn_strided_ok
        && own_kv
        && !cx.c.attn_out_gate
        && !cx.c.full_proj_qk_norm
        && !cx.c.plamo2
        && !cx.c.zonos3
        && !nope
        && v_ones.is_none()
        && layer_ff.is_none()
        && (!has_bias
            || (cx.attn_bias_ok
                && aw.q_norm.is_none()
                && aw.k_norm.is_none()
                && (aw.kb.is_none() || l2norm.is_none())))
}

/// Whether the query can be read strided from the fused-QKV buffer: [`kv_direct`], and no
/// attention temperature in this batch (which needs the query dense).
fn q_direct(
    cx: &MixerCtx<'_>,
    scratch: &AttnScratch,
    layer: &AttnLayer,
    aw: &AttnW,
    replay_only: bool,
) -> bool {
    kv_direct(cx, scratch, layer, aw) && query_temperature(cx, layer, replay_only).is_none()
}

/// The query projection, and with fused QKV the K and V projections too (into scratch), plus
/// Qwen2's query bias when the consumer cannot fold it.
fn emit_projections(
    g: &mut Graph,
    cx: &MixerCtx<'_>,
    scratch: &AttnScratch,
    layer: &AttnLayer,
    aw: &AttnW,
    lin: &Lin<'_>,
) {
    let MixerCtx {
        c,
        batch,
        ne,
        q,
        mix_x,
        ..
    } = *cx;
    let AttnScratch {
        qkvbuf,
        k,
        v,
        qg,
        fuse_qkv,
        ..
    } = *scratch;
    let AttnLayer { qrow, kvrow, .. } = *layer;
    let direct = kv_direct(cx, scratch, layer, aw);
    if fuse_qkv && let Some(qkv) = qkvbuf {
        let stride = (qrow + 2 * kvrow) as u32;
        g.push(Op::Linear {
            x: mix_x,
            weight: aw.wq,
            dst: qkv,
            m: batch as u32,
            in_f: ne as u32,
            out_f: stride,
            w_off: 0,
        });
        if !direct {
            for (dst, off, n) in [
                (q, 0u32, qrow as u32),
                (k, qrow as u32, kvrow as u32),
                (v, (qrow + kvrow) as u32, kvrow as u32),
            ] {
                g.push(Op::CopyStrided {
                    src: qkv,
                    src_off: off,
                    src_stride: stride,
                    dst,
                    dst_off: 0,
                    dst_stride: n,
                    rows: batch as u32,
                    n,
                });
            }
        } else if query_temperature(cx, layer, g.replay_only).is_some() {
            g.push(Op::CopyStrided {
                src: qkv,
                src_off: 0,
                src_stride: stride,
                dst: q,
                dst_off: 0,
                dst_stride: qrow as u32,
                rows: batch as u32,
                n: qrow as u32,
            });
        }
    } else if fuse_qkv {
        for (dst, off, n) in [
            (q, 0usize, qrow),
            (k, qrow * ne, kvrow),
            (v, (qrow + kvrow) * ne, kvrow),
        ] {
            g.push(Op::Linear {
                x: mix_x,
                weight: aw.wq,
                dst,
                m: batch as u32,
                in_f: ne as u32,
                out_f: n as u32,
                w_off: off as u32,
            });
        }
    } else if c.attn_out_gate {
        g.push(Op::Linear {
            x: mix_x,
            weight: aw.wq,
            dst: qg,
            m: batch as u32,
            in_f: ne as u32,
            out_f: (qrow * 2) as u32,
            w_off: 0,
        });
    } else {
        lin(g, mix_x, aw.wq, q, batch, ne, qrow);
    }
    if let Some(qb) = aw.qb
        && !q_bias_folded(cx, layer, aw, g.replay_only)
    {
        g.push(Op::AddBias {
            x: q,
            bias: qb,
            dst: q,
            rows: batch as u32,
            n: qrow as u32,
        });
    }
    if c.full_proj_qk_norm
        && let Some(qn) = aw.q_norm
    {
        if c.jina_bert_v2 {
            let qnb = aw
                .q_norm_b
                .or(cx.ln_zero)
                .expect("jina-bert-v2 declares q_norm bias or ln_zero");
            g.push(Op::LayerNorm {
                x: q,
                weight: qn,
                bias: qnb,
                dst: q,
                rows: batch as u32,
                dim: qrow as u32,
                eps: c.norm_eps,
            });
        } else {
            g.push(Op::RmsNorm {
                x: q,
                weight: qn,
                dst: q,
                rows: batch as u32,
                dim: qrow as u32,
                eps: cx.eps,
            });
        }
    }
}

/// A layer that owns its KV: finish the K and V rows (projections, biases, norms, rope) and
/// write them to the layer's cache.
#[expect(
    clippy::too_many_arguments,
    reason = "KV write threads graph, context, scratch, layer geometry, weights, linear helper, and optional shared-KV tap"
)]
fn emit_kv_write(
    g: &mut Graph,
    cx: &MixerCtx<'_>,
    scratch: &AttnScratch,
    layer: &AttnLayer,
    aw: &AttnW,
    lin: &Lin<'_>,
    tap_shared_kv: bool,
    shared_kv_out: &mut Vec<SharedKvHandle>,
) {
    let MixerCtx {
        batch,
        start_pos,
        ne,
        eps,
        positions,
        k_cache,
        v_cache,
        l,
        mix_x,
        theta,
        ..
    } = *cx;
    let AttnScratch {
        qkvbuf,
        k,
        v,
        k16,
        v_ones,
        fuse_qkv,
        ..
    } = *scratch;
    let AttnLayer {
        qrow,
        kvrow,
        hd,
        nkv,
        nope,
        rope_dim,
        layer_ff,
        l2norm,
        ..
    } = *layer;
    let direct = kv_direct(cx, scratch, layer, aw);
    if !fuse_qkv {
        lin(
            g,
            mix_x,
            aw.wk
                .expect("a layer that owns its KV always loads attn_k (has_wk)"),
            k,
            batch,
            ne,
            kvrow,
        );
        match aw.wv {
            Some(wv) => lin(g, mix_x, wv, v, batch, ne, kvrow),
            None => g.push(Op::Copy {
                src: k,
                src_off: 0,
                dst: v,
                dst_off: 0,
                n: (batch * kvrow) as u32,
            }),
        }
    }
    if let Some(kb) = aw.kb
        && !k_bias_folded(cx, layer, aw)
    {
        g.push(Op::AddBias {
            x: k,
            bias: kb,
            dst: k,
            rows: batch as u32,
            n: kvrow as u32,
        });
    }
    if cx.c.full_proj_qk_norm
        && let Some(kn) = aw.k_norm
    {
        if cx.c.jina_bert_v2 {
            let knb = aw
                .k_norm_b
                .or(cx.ln_zero)
                .expect("jina-bert-v2 declares k_norm bias or ln_zero");
            g.push(Op::LayerNorm {
                x: k,
                weight: kn,
                bias: knb,
                dst: k,
                rows: batch as u32,
                dim: kvrow as u32,
                eps: cx.c.norm_eps,
            });
        } else {
            g.push(Op::RmsNorm {
                x: k,
                weight: kn,
                dst: k,
                rows: batch as u32,
                dim: kvrow as u32,
                eps,
            });
        }
    }
    let v_bias_folded = cx.attn_bias_ok && v_ones.is_none();
    if let Some(vb) = aw.vb
        && !v_bias_folded
    {
        g.push(Op::AddBias {
            x: v,
            bias: vb,
            dst: v,
            rows: batch as u32,
            n: kvrow as u32,
        });
    }
    // gemma4 weightless per-head RMSNorm on V (= x/rms) before caching. Emitted BEFORE
    // the K QkNormRope so that op stays ADJACENT to its WriteKv — the shared fusion
    // (`infr_core::fusion::plan_kv_write`) only fuses an immediately-following
    // pair, and the record-once decode path REQUIRES the K write fused (a
    // standalone f16 WriteKv has no dyn kernel). V only depends on the raw K
    // projection, so the order is free. The V WriteKv follows its norm immediately so the
    // planner fuses that pair too (Gemma4 V-norm → WriteKv).
    if let Some(ones) = v_ones {
        g.push(Op::QkNorm {
            x: v,
            weight: Some(ones),
            dst: v,
            rows: batch as u32,
            n_head: nkv as u32,
            head_dim: hd as u32,
            eps,
            x_stride: 0,
        });
        g.push(Op::WriteKv {
            src: v,
            cache: v_cache[l],
            rows: batch as u32,
            row_stride: kvrow as u32,
            pos: start_pos as u32,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
    }
    let stride = (qrow + 2 * kvrow) as u32;
    let k_src = if direct {
        qkvbuf.expect("direct QKV needs qkvbuf")
    } else {
        k
    };
    let k_x_off = if direct { qrow as u32 } else { 0 };
    let k_x_stride = if direct { stride } else { 0 };
    let k_x_head = if direct { hd as u32 } else { 0 };
    let k_write = match aw.k_norm {
        Some(kn) if cx.c.plamo2 => {
            g.push(Op::QkNorm {
                x: k,
                weight: None,
                dst: k,
                rows: batch as u32,
                n_head: nkv as u32,
                head_dim: hd as u32,
                eps,
                x_stride: 0,
            });
            g.push(Op::MulVec {
                x: k,
                vec: kn,
                dst: k,
                rows: batch as u32,
                n: kvrow as u32,
            });
            g.push(Op::Rope {
                x: k,
                positions,
                dst: k16,
                rows: batch as u32,
                n_head: nkv as u32,
                head_dim: hd as u32,
                rope_dim: rope_dim as u32,
                theta,
                freq_factors: layer_ff,
                x_stride: 0,
                x_off: 0,
                bias: None,
                neox: false,
                backward: false,
            });
            k16
        }
        Some(kn) if nope && !cx.c.full_proj_qk_norm => {
            g.push(Op::QkNorm {
                x: k,
                weight: Some(kn),
                dst: k,
                rows: batch as u32,
                n_head: nkv as u32,
                head_dim: hd as u32,
                eps,
                x_stride: 0,
            });
            k
        }
        Some(kn) if !cx.c.full_proj_qk_norm && !cx.c.post_rope_qk_norm => {
            g.push(Op::QkNormRope {
                x: k_src,
                weight: kn,
                positions,
                dst: k16,
                rows: batch as u32,
                n_head: nkv as u32,
                head_dim: hd as u32,
                rope_dim: rope_dim as u32,
                theta,
                eps,
                freq_factors: layer_ff,
                x_stride: k_x_stride,
                x_off: k_x_off,
                x_head_stride: k_x_head,
            });
            k16
        }
        _ if nope => {
            g.push(Op::Copy {
                src: k,
                src_off: 0,
                dst: k16,
                dst_off: 0,
                n: (batch * nkv * hd) as u32,
            });
            k16
        }
        None if cx.c.zonos3 => {
            g.push(Op::QkNorm {
                x: k,
                weight: None,
                dst: k,
                rows: batch as u32,
                n_head: nkv as u32,
                head_dim: hd as u32,
                eps: 1e-6,
                x_stride: 0,
            });
            g.push(Op::Rope {
                x: k,
                positions,
                dst: k16,
                rows: batch as u32,
                n_head: nkv as u32,
                head_dim: hd as u32,
                rope_dim: rope_dim as u32,
                theta,
                freq_factors: layer_ff,
                x_stride: 0,
                x_off: 0,
                bias: None,
                neox: false,
                backward: false,
            });
            k16
        }
        _ => {
            g.push(Op::Rope {
                x: k_src,
                positions,
                dst: k16,
                rows: batch as u32,
                n_head: nkv as u32,
                head_dim: hd as u32,
                rope_dim: rope_dim as u32,
                theta,
                freq_factors: layer_ff,
                x_stride: k_x_stride,
                x_off: k_x_off,
                bias: if k_bias_folded(cx, layer, aw) {
                    aw.kb
                } else {
                    None
                },
                neox: cx.c.nomic_bert || cx.c.modern_bert || cx.c.jina_bert_v3,
                backward: false,
            });
            if let Some(norm_w) = l2norm.or_else(|| aw.k_norm.filter(|_| cx.c.post_rope_qk_norm)) {
                g.push(Op::QkNorm {
                    x: k16,
                    weight: Some(norm_w),
                    dst: k16,
                    rows: batch as u32,
                    n_head: nkv as u32,
                    head_dim: hd as u32,
                    eps,
                    x_stride: 0,
                });
            }
            k16
        }
    };
    g.push(Op::WriteKv {
        src: k_write,
        cache: k_cache[l],
        rows: batch as u32,
        row_stride: kvrow as u32,
        pos: start_pos as u32,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    if v_ones.is_none() {
        let (v_src, v_off, v_stride) = if direct {
            (
                qkvbuf.expect("direct QKV needs qkvbuf"),
                (qrow + kvrow) as u32,
                stride,
            )
        } else {
            (v, 0, 0)
        };
        g.push(Op::WriteKv {
            src: v_src,
            cache: v_cache[l],
            rows: batch as u32,
            row_stride: kvrow as u32,
            pos: start_pos as u32,
            src_off: v_off,
            src_stride: v_stride,
            bias: if v_bias_folded { aw.vb } else { None },
        });
    }
    if tap_shared_kv {
        let k_dtype = if k_write == k16 {
            DType::F16
        } else {
            DType::F32
        };
        let k_tap = g.output(TensorDesc::new(vec![batch * kvrow], k_dtype));
        g.push(Op::Copy {
            src: k_write,
            src_off: 0,
            dst: k_tap,
            dst_off: 0,
            n: (batch * kvrow) as u32,
        });
        let v_tap = g.output(f32d(batch * kvrow));
        if v_ones.is_some() || !direct {
            g.push(Op::Copy {
                src: v,
                src_off: 0,
                dst: v_tap,
                dst_off: 0,
                n: (batch * kvrow) as u32,
            });
        } else {
            g.push(Op::CopyStrided {
                src: qkvbuf.expect("direct QKV needs qkvbuf"),
                src_off: (qrow + kvrow) as u32,
                src_stride: stride,
                dst: v_tap,
                dst_off: 0,
                dst_stride: kvrow as u32,
                rows: batch as u32,
                n: kvrow as u32,
            });
        }
        if v_bias_folded && let Some(vb) = aw.vb {
            g.push(Op::AddBias {
                x: v_tap,
                bias: vb,
                dst: v_tap,
                rows: batch as u32,
                n: kvrow as u32,
            });
        }
        shared_kv_out.push(SharedKvHandle {
            layer: l,
            k: k_tap,
            k_dtype,
            v: v_tap,
            kvrow,
        });
    }
}

/// Rope (and, with a q-norm, normalise) the query into the f16 scratch the attention reads.
fn emit_query_rope(
    g: &mut Graph,
    cx: &MixerCtx<'_>,
    scratch: &AttnScratch,
    layer: &AttnLayer,
    aw: &AttnW,
) -> TensorId {
    let MixerCtx {
        c,
        batch,
        nh,
        eps,
        q,
        q16,
        theta,
        ..
    } = *cx;
    let AttnScratch {
        qkvbuf,
        qg,
        q_positions,
        ..
    } = *scratch;
    let AttnLayer {
        qrow,
        kvrow,
        hd,
        nope,
        rope_dim,
        layer_ff,
        l2norm,
        ..
    } = *layer;
    let direct = q_direct(cx, scratch, layer, aw, g.replay_only);
    let stride = (qrow + 2 * kvrow) as u32;
    let (q_src, q_off, q_stride, q_head) = if direct {
        (
            qkvbuf.expect("direct QKV needs qkvbuf"),
            0u32,
            stride,
            hd as u32,
        )
    } else if c.attn_out_gate && aw.q_norm.is_some() {
        (qg, 0, (nh * 2 * hd) as u32, 0)
    } else {
        (q, 0, 0, 0)
    };
    match aw.q_norm {
        Some(qn) if c.plamo2 || c.zonos3 => {
            g.push(Op::QkNorm {
                x: q,
                weight: None,
                dst: q,
                rows: batch as u32,
                n_head: nh as u32,
                head_dim: hd as u32,
                eps: if c.zonos3 { 1e-6 } else { eps },
                x_stride: 0,
            });
            g.push(Op::MulVec {
                x: q,
                vec: qn,
                dst: q,
                rows: batch as u32,
                n: qrow as u32,
            });
            g.push(Op::Rope {
                x: q,
                positions: q_positions,
                dst: q16,
                rows: batch as u32,
                n_head: nh as u32,
                head_dim: hd as u32,
                rope_dim: rope_dim as u32,
                theta,
                freq_factors: layer_ff,
                x_stride: 0,
                x_off: 0,
                bias: None,
                neox: false,
                backward: false,
            });
            q16
        }
        Some(qn) if nope && !c.full_proj_qk_norm => {
            g.push(Op::QkNorm {
                x: q,
                weight: Some(qn),
                dst: q,
                rows: batch as u32,
                n_head: nh as u32,
                head_dim: hd as u32,
                eps,
                x_stride: 0,
            });
            g.push(Op::Copy {
                src: q,
                src_off: 0,
                dst: q16,
                dst_off: 0,
                n: (batch * nh * hd) as u32,
            });
            q16
        }
        Some(qn) if !c.full_proj_qk_norm && !c.post_rope_qk_norm => {
            g.push(Op::QkNormRope {
                x: q_src,
                weight: qn,
                positions: q_positions,
                dst: q16,
                rows: batch as u32,
                n_head: nh as u32,
                head_dim: hd as u32,
                rope_dim: rope_dim as u32,
                theta,
                eps,
                freq_factors: layer_ff,
                x_stride: q_stride,
                x_off: q_off,
                x_head_stride: q_head,
            });
            q16
        }
        _ if nope => {
            // NoPE layer (llama4 global, smollm3): Q is UNROPED — cast the raw f32
            // projection into q16 the same way `emit_kv_write` casts K (`Op::Copy`,
            // value-preserving; see its doc there). llama4's reference multiplies Q by
            // an attention-temperature scale here; it is exactly 1.0 only below
            // `Config::faithful_ctx_limit`, which is why the context is capped there.
            // smollm3's applies none.
            g.push(Op::Copy {
                src: q,
                src_off: 0,
                dst: q16,
                dst_off: 0,
                n: (batch * nh * hd) as u32,
            });
            q16
        }
        _ => {
            g.push(Op::Rope {
                x: q_src,
                positions: q_positions,
                dst: q16,
                rows: batch as u32,
                n_head: nh as u32,
                head_dim: hd as u32,
                rope_dim: rope_dim as u32,
                theta,
                freq_factors: layer_ff,
                x_stride: q_stride,
                x_off: q_off,
                bias: if q_bias_folded(cx, layer, aw, g.replay_only) {
                    aw.qb
                } else {
                    None
                },
                neox: cx.c.nomic_bert || cx.c.modern_bert || cx.c.jina_bert_v3,
                backward: false,
            });
            if let Some(norm_w) = l2norm.or_else(|| aw.q_norm.filter(|_| c.post_rope_qk_norm)) {
                g.push(Op::QkNorm {
                    x: q16,
                    weight: Some(norm_w),
                    dst: q16,
                    rows: batch as u32,
                    n_head: nh as u32,
                    head_dim: hd as u32,
                    eps,
                    x_stride: 0,
                });
            }
            q16
        }
    }
}

/// The attention of the roped query over the layer's (or its source layer's) cache, into
/// `attn`.
fn emit_attend(
    g: &mut Graph,
    cx: &MixerCtx<'_>,
    layer: &AttnLayer,
    sinks: Option<TensorId>,
    key_bias: Option<TensorId>,
    msa_sel: Option<(TensorId, u32)>,
    q_attn: TensorId,
) {
    let MixerCtx {
        batch,
        start_pos,
        nh,
        attn,
        k_cache,
        v_cache,
        ..
    } = *cx;
    let AttnLayer {
        hd,
        nkv,
        kv_src,
        scale,
        ..
    } = *layer;
    #[cfg(feature = "mutations")]
    let (attn_pos, kv_len) = crate::mutation::attention_span(cx.c, start_pos, batch);
    #[cfg(not(feature = "mutations"))]
    let (attn_pos, kv_len) = (start_pos as u32, (start_pos + batch) as u32);
    if let Some((block_idx, top_k)) = msa_sel {
        g.push(Op::MsaAttention {
            q: q_attn,
            k_cache: k_cache[kv_src],
            v_cache: v_cache[kv_src],
            block_idx,
            dst: attn,
            rows: batch as u32,
            kv_len,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale,
            block_size: cx.c.indexer_block_size as u32,
            top_k,
            pos: attn_pos,
        });
    } else {
        g.push(Op::Attention {
            q: q_attn,
            k_cache: k_cache[kv_src],
            v_cache: v_cache[kv_src],
            dst: attn,
            rows: batch as u32,
            kv_len,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale,
            mask: cx.mask,
            pos: attn_pos,
            sinks,
            key_bias,
            comp: None,
        });
    }
}

/// What follows the attention: the per-head output gates, bitnet's sub-norm and the output
/// projection into `sub`.
fn emit_output(
    g: &mut Graph,
    cx: &MixerCtx<'_>,
    scratch: &AttnScratch,
    layer: &AttnLayer,
    lw: &LayerW,
    aw: &AttnW,
    lin: &Lin<'_>,
) {
    let MixerCtx {
        c,
        batch,
        ne,
        nh,
        eps,
        hn,
        sub,
        attn,
        hadamard,
        hfold,
        head_gate,
        ..
    } = *cx;
    let AttnScratch { qg, .. } = *scratch;
    let AttnLayer { qrow, hd, .. } = *layer;
    // LFM3 / step35: one sigmoid gate per head, projected from the attention input and applied
    // to that head's output before the o-projection.
    if let Some(hg) = aw.head_gate {
        let gate = head_gate.expect("an attn_gate layer declares head_gate scratch");
        g.push(Op::Linear {
            x: hn,
            weight: hg,
            dst: gate,
            m: batch as u32,
            in_f: ne as u32,
            out_f: nh as u32,
            w_off: 0,
        });
        g.push(Op::HeadGate {
            x: attn,
            gate,
            dst: attn,
            rows: batch as u32,
            n_head: nh as u32,
            head_dim: hd as u32,
        });
    }
    // MiniCPM5-MoE / AFMoE: elementwise sigmoid output gate projected from `attn_norm` and
    // applied to the attention output BEFORE `wo` (`attn_gate.weight` `[n_embd, qrow]`).
    if let Some(wgate) = aw.wqkv_gate {
        let gate = g.internal(super::f32_2d(batch, qrow));
        lin(g, hn, wgate, gate, batch, ne, qrow);
        g.push(Op::GatedAct {
            gate,
            up: attn,
            dst: attn,
            rows: batch as u32,
            nff: qrow as u32,
            act: Activation::Sigmoid,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: None,
        });
    }
    // qwen35: per-head SIGMOID output gate applied to the attention output BEFORE the
    // o-projection (the gate stays in `qg`, interleaved with q as `attn_q` projected it).
    if c.attn_out_gate {
        g.push(Op::GatedAct {
            gate: qg, // read gate directly from interleaved q+g buffer
            up: attn,
            dst: attn,
            rows: batch as u32,
            nff: qrow as u32,
            act: Activation::Sigmoid,
            up_off: 0,
            up_stride: 0,
            gate_stride: (nh * 2 * hd) as u32, // per-row stride in qg
            gate_block_width: (2 * hd) as u32, // query+gate block per head
            swiglu_clamp: None,
        });
    }
    // bitnet SubLN: RMSNorm the concatenated-heads attention output (`attn`, width
    // `qrow` = n_head*head_dim = n_embd) BEFORE the o-projection — matches llama.cpp's
    // `build_bitnet` (`attn_sub_norm` applied to `cur` right before `build_lora_mm(wo)`).
    if let Some(asn) = lw.attn_sub_norm {
        g.push(Op::RmsNorm {
            x: attn,
            weight: asn,
            dst: attn,
            rows: batch as u32,
            dim: qrow as u32,
            eps,
        });
    }
    if c.sub_norm {
        g.push(Op::ActQuant {
            x: attn,
            dst: attn,
            rows: batch as u32,
            dim: qrow as u32,
        });
    }
    let out_x = match &hadamard {
        Some(h) if hfold(Site::MixerOut) => h.forward(g, attn, batch, qrow),
        _ => attn,
    };
    lin(g, out_x, aw.wo, sub, batch, qrow, ne);
    if let Some(bias) = aw.out_bias {
        g.push(Op::AddBias {
            x: sub,
            bias,
            dst: sub,
            rows: batch as u32,
            n: ne as u32,
        });
    }
    if c.attn_value_scale != 0.0 {
        g.push(Op::Scale {
            x: sub,
            dst: sub,
            s: c.attn_value_scale,
            n: (batch * ne) as u32,
        });
    }
}
