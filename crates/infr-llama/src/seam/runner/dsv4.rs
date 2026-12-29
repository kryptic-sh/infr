//! The DeepSeek V4 and V4.1 attention emitters (`MixerW::Dsv4` and `MixerW::Dsv41`).
use super::{LayerSlice, MixerCtx};
use crate::seam::weights::{Dsv4W, Dsv41W};
use infr_core::graph::{CompSegment, Graph, Op};
use infr_core::tensor::TensorId;

/// The DeepSeek V4 / V4.1 attention's scratch tensors.
#[derive(Clone, Copy)]
pub(super) struct Dsv4Scratch {
    pub(super) d4_qa: TensorId,
    pub(super) d4_kv: TensorId,
    pub(super) d4_rq: TensorId,
    pub(super) d4_rkv: TensorId,
    pub(super) d4_xg: TensorId,
    pub(super) d4_og: TensorId,
    pub(super) d4_oa: TensorId,
}

#[derive(Clone, Copy)]
struct Dsv4CoreW {
    sinks: TensorId,
    wq_a: TensorId,
    q_a_norm: TensorId,
    wq_b: TensorId,
    wkv: TensorId,
    wkv_norm: TensorId,
    wo_a: TensorId,
    wo_b: TensorId,
}

fn emit_dsv4_core(
    g: &mut Graph,
    cx: &MixerCtx<'_>,
    scratch: &Dsv4Scratch,
    w: Dsv4CoreW,
    qk_norm_on_q: bool,
    emit_comp: impl FnOnce(
        &mut Graph,
        TensorId,
        crate::seam::dsv4_emit::Dsv4Rope,
    ) -> Option<CompSegment>,
) {
    let MixerCtx {
        c,
        batch,
        start_pos,
        ne,
        nh,
        eps,
        hn,
        sub,
        q,
        q16,
        attn,
        positions,
        yarn_ff,
        k_cache,
        l,
        mask,
        ..
    } = *cx;
    let Dsv4Scratch {
        d4_qa,
        d4_kv,
        d4_rq,
        d4_rkv,
        d4_xg,
        d4_og,
        d4_oa,
    } = *scratch;
    let hd4 = c.head_dim as u32;
    let rd = c.rope_dim as u32;
    let qrow4 = (nh as u32) * hd4;
    let qlr = c.q_lora_rank as u32;
    let ogc = c.o_group_count as u32;
    let olr = c.o_lora_rank as u32;
    let hdg = qrow4 / ogc;
    let rope4 = crate::seam::dsv4_emit::Dsv4Rope::for_layer(c, l, yarn_ff);

    g.push(Op::Linear {
        x: hn,
        weight: w.wq_a,
        dst: d4_qa,
        m: batch as u32,
        in_f: ne as u32,
        out_f: qlr,
        w_off: 0,
    });
    g.push(Op::RmsNorm {
        x: d4_qa,
        weight: w.q_a_norm,
        dst: d4_qa,
        rows: batch as u32,
        dim: qlr,
        eps,
    });
    g.push(Op::Linear {
        x: d4_qa,
        weight: w.wq_b,
        dst: q,
        m: batch as u32,
        in_f: qlr,
        out_f: qrow4,
        w_off: 0,
    });
    if qk_norm_on_q {
        g.push(Op::QkNorm {
            x: q,
            weight: None,
            dst: q,
            rows: batch as u32,
            n_head: nh as u32,
            head_dim: hd4,
            eps,
            x_stride: 0,
        });
    }
    let rope_tail = |g: &mut Graph, x: TensorId, pack: TensorId, heads: u32, back| {
        rope4.tail(g, x, pack, batch as u32, heads, positions, back);
    };
    if rd > 0 {
        rope_tail(g, q, d4_rq, nh as u32, false);
    }

    g.push(Op::Linear {
        x: hn,
        weight: w.wkv,
        dst: d4_kv,
        m: batch as u32,
        in_f: ne as u32,
        out_f: hd4,
        w_off: 0,
    });
    g.push(Op::RmsNorm {
        x: d4_kv,
        weight: w.wkv_norm,
        dst: d4_kv,
        rows: batch as u32,
        dim: hd4,
        eps,
    });
    if rd > 0 {
        rope_tail(g, d4_kv, d4_rkv, 1, false);
    }
    g.push(Op::WriteKv {
        src: d4_kv,
        cache: k_cache[l],
        rows: batch as u32,
        row_stride: hd4,
        pos: start_pos as u32,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    let comp_seg = emit_comp(g, d4_qa, rope4);
    g.push(Op::Copy {
        src: q,
        src_off: 0,
        dst: q16,
        dst_off: 0,
        n: (batch as u32) * qrow4,
    });
    g.push(Op::Attention {
        q: q16,
        k_cache: k_cache[l],
        v_cache: k_cache[l],
        dst: attn,
        rows: batch as u32,
        kv_len: (start_pos + batch) as u32,
        n_head: nh as u32,
        n_kv: 1,
        head_dim: hd4,
        scale: 1.0 / (c.head_dim as f32).sqrt(),
        mask,
        pos: start_pos as u32,
        sinks: Some(w.sinks),
        key_bias: None,
        comp: comp_seg,
    });
    if rd > 0 {
        rope_tail(g, attn, d4_rq, nh as u32, true);
    }
    for grp in 0..ogc {
        g.push(Op::CopyStrided {
            src: attn,
            src_off: grp * hdg,
            src_stride: qrow4,
            dst: d4_xg,
            dst_off: 0,
            dst_stride: hdg,
            rows: batch as u32,
            n: hdg,
        });
        g.push(Op::Linear {
            x: d4_xg,
            weight: w.wo_a,
            dst: d4_og,
            m: batch as u32,
            in_f: hdg,
            out_f: olr,
            w_off: grp * olr * hdg,
        });
        g.push(Op::CopyStrided {
            src: d4_og,
            src_off: 0,
            src_stride: olr,
            dst: d4_oa,
            dst_off: grp * olr,
            dst_stride: ogc * olr,
            rows: batch as u32,
            n: olr,
        });
    }
    g.push(Op::Linear {
        x: d4_oa,
        weight: w.wo_b,
        dst: sub,
        m: batch as u32,
        in_f: ogc * olr,
        out_f: ne as u32,
        w_off: 0,
    });
}

/// Emit a DeepSeek V4 layer's attention (`MixerW::Dsv4`) into `sub`.
pub(super) fn emit_dsv4(
    g: &mut Graph,
    cx: &MixerCtx<'_>,
    scratch: &Dsv4Scratch,
    mw: &Dsv4W,
    dsv4_tiers: &Option<crate::seam::dsv4_emit::Dsv4Tiers>,
    comp: &LayerSlice<Vec<TensorId>>,
) {
    let core = Dsv4CoreW {
        sinks: mw.sinks,
        wq_a: mw.wq_a,
        q_a_norm: mw.q_a_norm,
        wq_b: mw.wq_b,
        wkv: mw.wkv,
        wkv_norm: mw.wkv_norm,
        wo_a: mw.wo_a,
        wo_b: mw.wo_b,
    };
    emit_dsv4_core(g, cx, scratch, core, true, |g, qr, rope4| {
        mw.comp.as_ref().and_then(|cw| {
            dsv4_tiers
                .as_ref()
                .expect("a V4 graph declares its compressed tiers")
                .emit(
                    g,
                    cx.c,
                    cw,
                    crate::seam::dsv4_emit::Dsv4LayerIn {
                        x: cx.hn,
                        qr,
                        positions: cx.positions,
                    },
                    &comp[cx.l],
                    rope4,
                    cx.eps,
                )
        })
    });
}

/// Emit a DeepSeek V4.1 layer's attention (`MixerW::Dsv41`) into `sub`.
pub(super) fn emit_dsv41(
    g: &mut Graph,
    cx: &MixerCtx<'_>,
    scratch: &Dsv4Scratch,
    mw: &Dsv41W,
    dsv41_tiers: &Option<crate::seam::dsv41_emit::Dsv41Tiers>,
    comp: &LayerSlice<Vec<TensorId>>,
) {
    let core = Dsv4CoreW {
        sinks: mw.sinks,
        wq_a: mw.wq_a,
        q_a_norm: mw.q_a_norm,
        wq_b: mw.wq_b,
        wkv: mw.wkv,
        wkv_norm: mw.wkv_norm,
        wo_a: mw.wo_a,
        wo_b: mw.wo_b,
    };
    emit_dsv4_core(g, cx, scratch, core, false, |g, qr, rope4| {
        dsv41_tiers.as_ref().and_then(|tiers| {
            tiers.emit(
                g,
                cx.c,
                cx.l,
                mw,
                cx.hn,
                qr,
                cx.positions,
                comp,
                rope4,
                cx.eps,
            )
        })
    });
}
