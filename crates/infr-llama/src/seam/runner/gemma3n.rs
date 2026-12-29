//! Google Gemma 3n (`gemma3n`): AltUp widened 4-stream residual, LAUREL low-rank residual,
//! per-layer embeddings (`n_embd_per_layer = 256`) mixed into inactive streams, and unembed collapse
//! (`altup_unembd_proj` + `Op::MatchMagnitude`).

use super::ffn::{FfnCtx, emit_ffn};
use super::layer::{LayerCtx, emit_mixer};
use super::prologue::PrologueCtx;
use super::scratch::{HcScratch, Scratch};
use super::tail::TailCtx;
use super::{MixerCtx, f32_2d};
use crate::seam::routing::RouteHandles;
use crate::seam::weights::{AltupLaurelW, LayerW};
use infr_core::graph::{Activation, Graph, Op};
use infr_core::tensor::TensorId;

/// Widen the scaled token embedding in `hidden` across the `hc_mult = 4` AltUp residual streams
/// in `hcr[0]`: stream 0 holds `hidden` verbatim, while streams `1..hc_mult` project `hidden`
/// through `altup_proj` slices and rescale each row to match `hidden`'s L2 magnitude.
pub(super) fn emit_gemma3n_widen(g: &mut Graph, cx: &PrologueCtx<'_>) {
    let PrologueCtx {
        c,
        batch,
        ne,
        hidden,
        hn,
        altup_proj,
        hc,
        ..
    } = *cx;
    let proj = altup_proj.expect("gemma3n prologue always declares altup_proj");
    let HcScratch { hcr, hcw, .. } = hc;
    g.push(Op::CopyStrided {
        src: hidden,
        src_off: 0,
        src_stride: ne as u32,
        dst: hcr[0],
        dst_off: 0,
        dst_stride: hcw as u32,
        rows: batch as u32,
        n: ne as u32,
    });
    for k in 0..(c.hc_mult - 1) {
        g.push(Op::Linear {
            x: hidden,
            weight: proj,
            dst: hn,
            m: batch as u32,
            in_f: ne as u32,
            out_f: ne as u32,
            w_off: (k * ne * ne) as u32,
        });
        g.push(Op::MatchMagnitude {
            x: hn,
            target: hidden,
            dst: hn,
            rows: batch as u32,
            dim: ne as u32,
        });
        g.push(Op::CopyStrided {
            src: hn,
            src_off: 0,
            src_stride: ne as u32,
            dst: hcr[0],
            dst_off: ((k + 1) * ne) as u32,
            dst_stride: hcw as u32,
            rows: batch as u32,
            n: ne as u32,
        });
    }
}

/// Compute `tanh(altup_router * (rmsnorm(x, altup_router_norm) / n_embd))` into `dst`.
fn emit_router_modalities(
    g: &mut Graph,
    lc: &LayerCtx<'_>,
    gw: AltupLaurelW,
    x: TensorId,
    dst: TensorId,
) {
    let LayerCtx {
        c, batch, ne, eps, ..
    } = *lc;
    let hn = lc.s.hn;
    g.push(Op::RmsNorm {
        x,
        weight: gw.router_norm,
        dst: hn,
        rows: batch as u32,
        dim: ne as u32,
        eps,
    });
    g.push(Op::Scale {
        x: hn,
        dst: hn,
        s: 1.0 / ne as f32,
        n: (batch * ne) as u32,
    });
    g.push(Op::Linear {
        x: hn,
        weight: gw.router,
        dst,
        m: batch as u32,
        in_f: ne as u32,
        out_f: c.hc_mult as u32,
        w_off: 0,
    });
    g.push(Op::Softcap {
        x: dst,
        dst,
        cap: 1.0,
        n: (batch * c.hc_mult) as u32,
    });
}

/// LAUREL residual around the normed active prediction `x`: `x + laurel_post_norm(laurel_r(laurel_l(x)))`.
fn emit_laurel(g: &mut Graph, lc: &LayerCtx<'_>, gw: AltupLaurelW, x: TensorId) -> TensorId {
    let LayerCtx {
        c, batch, ne, eps, ..
    } = *lc;
    let mid = g.internal(f32_2d(batch, c.laurel_rank));
    let out = g.internal(f32_2d(batch, ne));
    g.push(Op::Linear {
        x,
        weight: gw.laurel_l,
        dst: mid,
        m: batch as u32,
        in_f: ne as u32,
        out_f: c.laurel_rank as u32,
        w_off: 0,
    });
    g.push(Op::Linear {
        x: mid,
        weight: gw.laurel_r,
        dst: out,
        m: batch as u32,
        in_f: c.laurel_rank as u32,
        out_f: ne as u32,
        w_off: 0,
    });
    g.push(Op::RmsNorm {
        x: out,
        weight: gw.laurel_post_norm,
        dst: out,
        rows: batch as u32,
        dim: ne as u32,
        eps,
    });
    g.push(Op::Add {
        a: out,
        b: x,
        dst: out,
        n: (batch * ne) as u32,
    });
    out
}

/// Emit one Gemma 3n decoder layer over the `hc_mult = 4` stream buffer `hcr[0]`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors emit_layer's mixer/FFN/tap handles for one block"
)]
pub(super) fn emit_gemma3n_layer(
    g: &mut Graph,
    lc: &LayerCtx<'_>,
    l: usize,
    lw: &LayerW,
    lin: &super::attention::Lin<'_>,
    route_h: &mut Vec<RouteHandles>,
    last_mla_key_mask: &mut Option<TensorId>,
    cx: &MixerCtx<'_>,
    ffn: &FfnCtx<'_>,
    layer: &super::attention::AttnLayer,
) {
    let LayerCtx {
        c,
        batch,
        ne,
        npl,
        eps,
        hidden,
        per_layer_inp,
        altup_ones,
        ..
    } = *lc;
    let Scratch {
        hn, sub, plg, plp, ..
    } = *lc.s;
    let HcScratch {
        hcw,
        hcr,
        hc_pre,
        hc_post,
        hc_comb,
        ..
    } = lc.s.hc;
    let gw = lw
        .gemma3n
        .expect("gemma3n layer always declares AltupLaurelW");

    // 1. AltUp predict: `hcr[0]` -> `hcr[1]`.
    g.push(Op::CopyStrided {
        src: hcr[0],
        src_off: 0,
        src_stride: hcw as u32,
        dst: hidden,
        dst_off: 0,
        dst_stride: ne as u32,
        rows: batch as u32,
        n: ne as u32,
    });
    emit_router_modalities(g, lc, gw, hidden, hc_pre);
    g.push(Op::Linear {
        x: hc_pre,
        weight: gw.predict_coef,
        dst: hc_comb,
        m: batch as u32,
        in_f: c.hc_mult as u32,
        out_f: (c.hc_mult * c.hc_mult) as u32,
        w_off: 0,
    });
    g.push(Op::AltupPredict {
        x: hcr[0],
        coefs: hc_comb,
        dst: hcr[1],
        rows: batch as u32,
        n_altup: c.hc_mult as u32,
        n_embd: ne as u32,
    });

    // 2. Active stream (`0`) -> `hidden`, norm -> `hn`, LAUREL + self-attention -> combine.
    g.push(Op::CopyStrided {
        src: hcr[1],
        src_off: 0,
        src_stride: hcw as u32,
        dst: hidden,
        dst_off: 0,
        dst_stride: ne as u32,
        rows: batch as u32,
        n: ne as u32,
    });
    let an_w = lw.attn_norm.expect("gemma3n layer always has attn_norm");
    g.push(Op::RmsNorm {
        x: hidden,
        weight: an_w,
        dst: hn,
        rows: batch as u32,
        dim: ne as u32,
        eps,
    });
    let laurel_out = emit_laurel(g, lc, gw, hn);
    let mut unused_shared_kv = Vec::new();
    emit_mixer(
        g,
        lc,
        cx,
        layer,
        lw,
        lin,
        &mut unused_shared_kv,
        last_mla_key_mask,
    );
    g.push(Op::Add {
        a: sub,
        b: hidden,
        dst: hidden,
        n: (batch * ne) as u32,
    });
    g.push(Op::Add {
        a: hidden,
        b: laurel_out,
        dst: hidden,
        n: (batch * ne) as u32,
    });
    g.push(Op::Scale {
        x: hidden,
        dst: hidden,
        s: 1.0 / 2f32.sqrt(),
        n: (batch * ne) as u32,
    });

    // 3. FFN (with GaussianTopk sparsity on leading layers) + post-FFW norm + residual.
    let fn_w = lw.ffn_norm.expect("gemma3n layer always has ffn_norm");
    g.push(Op::RmsNorm {
        x: hidden,
        weight: fn_w,
        dst: hn,
        rows: batch as u32,
        dim: ne as u32,
        eps,
    });
    emit_ffn(g, cx, ffn, lin, route_h);
    let pf_w = lw.post_ffw.expect("gemma3n layer always has post_ffw_norm");
    g.push(Op::RmsNorm {
        x: sub,
        weight: pf_w,
        dst: sub,
        rows: batch as u32,
        dim: ne as u32,
        eps,
    });
    g.push(Op::Add {
        a: hidden,
        b: sub,
        dst: hidden,
        n: (batch * ne) as u32,
    });

    // 4. AltUp correct: `hcr[1]` + innovation * (correct_coef(modalities) + 1) -> `hcr[0]`.
    emit_router_modalities(g, lc, gw, hidden, hc_pre);
    g.push(Op::Linear {
        x: hc_pre,
        weight: gw.correct_coef,
        dst: hc_post,
        m: batch as u32,
        in_f: c.hc_mult as u32,
        out_f: c.hc_mult as u32,
        w_off: 0,
    });
    let ones = altup_ones.expect("gemma3n build always declares altup_ones");
    g.push(Op::AddBias {
        x: hc_post,
        bias: ones,
        dst: hc_post,
        rows: batch as u32,
        n: c.hc_mult as u32,
    });
    g.push(Op::CopyStrided {
        src: hcr[1],
        src_off: 0,
        src_stride: hcw as u32,
        dst: hn,
        dst_off: 0,
        dst_stride: ne as u32,
        rows: batch as u32,
        n: ne as u32,
    });
    g.push(Op::Scale {
        x: hn,
        dst: hn,
        s: -1.0,
        n: (batch * ne) as u32,
    });
    g.push(Op::Add {
        a: hidden,
        b: hn,
        dst: sub,
        n: (batch * ne) as u32,
    });
    g.push(Op::HyperConnectPostIndep {
        x: sub,
        residual: hcr[1],
        post: hc_post,
        dst: hcr[0],
        rows: batch as u32,
        hc: c.hc_mult as u32,
        n_embd: ne as u32,
    });

    // 5. Per-layer embedding mix from `corrected[:, 0, :]` into inactive streams `1..hc_mult`.
    let gate_w = lw.pl_inp_gate.expect("gemma3n declares inp_gate");
    let proj_w = lw.pl_proj.expect("gemma3n declares proj");
    let post_norm = lw.pl_post_norm.expect("gemma3n declares post_norm");
    let ipl = per_layer_inp.expect("gemma3n declares per_layer_inp");
    g.push(Op::CopyStrided {
        src: hcr[0],
        src_off: 0,
        src_stride: hcw as u32,
        dst: hidden,
        dst_off: 0,
        dst_stride: ne as u32,
        rows: batch as u32,
        n: ne as u32,
    });
    g.push(Op::MulVec {
        x: hidden,
        vec: gw.correct_scale,
        dst: hidden,
        rows: batch as u32,
        n: ne as u32,
    });
    g.push(Op::Linear {
        x: hidden,
        weight: gate_w,
        dst: plg,
        m: batch as u32,
        in_f: ne as u32,
        out_f: npl as u32,
        w_off: 0,
    });
    g.push(Op::GatedAct {
        gate: plg,
        up: ipl,
        dst: plg,
        rows: batch as u32,
        nff: npl as u32,
        act: Activation::Gelu,
        up_off: (l * npl) as u32,
        up_stride: (c.n_layer * npl) as u32,
        gate_stride: 0,
        gate_block_width: 0,
        swiglu_clamp: None,
    });
    g.push(Op::Linear {
        x: plg,
        weight: proj_w,
        dst: plp,
        m: batch as u32,
        in_f: npl as u32,
        out_f: ne as u32,
        w_off: 0,
    });
    g.push(Op::RmsNorm {
        x: plp,
        weight: post_norm,
        dst: plp,
        rows: batch as u32,
        dim: ne as u32,
        eps,
    });
    for s in 1..c.hc_mult {
        g.push(Op::CopyStrided {
            src: hcr[0],
            src_off: (s * ne) as u32,
            src_stride: hcw as u32,
            dst: hn,
            dst_off: 0,
            dst_stride: ne as u32,
            rows: batch as u32,
            n: ne as u32,
        });
        g.push(Op::Add {
            a: hn,
            b: plp,
            dst: hn,
            n: (batch * ne) as u32,
        });
        g.push(Op::CopyStrided {
            src: hn,
            src_off: 0,
            src_stride: ne as u32,
            dst: hcr[0],
            dst_off: (s * ne) as u32,
            dst_stride: hcw as u32,
            rows: batch as u32,
            n: ne as u32,
        });
    }
}

/// Collapse the `hc_mult = 4` AltUp residual streams in `hcr[0]` back into `hidden` before
/// `output_norm` via `altup_unembd_proj`, `Op::MatchMagnitude`, and mean pooling.
pub(super) fn emit_gemma3n_head(g: &mut Graph, cx: &TailCtx<'_>) {
    let TailCtx {
        c,
        batch,
        ne,
        hidden,
        hn,
        altup_unembd_proj,
        hc,
        ..
    } = *cx;
    let unembd_proj = altup_unembd_proj.expect("gemma3n tail always declares altup_unembd_proj");
    let HcScratch { hcr, hcw, .. } = hc;
    let acc = g.internal(f32_2d(batch, ne));
    let proj_tmp = g.internal(f32_2d(batch, ne));
    g.push(Op::CopyStrided {
        src: hcr[0],
        src_off: 0,
        src_stride: hcw as u32,
        dst: hidden,
        dst_off: 0,
        dst_stride: ne as u32,
        rows: batch as u32,
        n: ne as u32,
    });
    g.push(Op::Copy {
        src: hidden,
        src_off: 0,
        dst: acc,
        dst_off: 0,
        n: (batch * ne) as u32,
    });
    for k in 0..(c.hc_mult - 1) {
        g.push(Op::CopyStrided {
            src: hcr[0],
            src_off: ((k + 1) * ne) as u32,
            src_stride: hcw as u32,
            dst: hn,
            dst_off: 0,
            dst_stride: ne as u32,
            rows: batch as u32,
            n: ne as u32,
        });
        g.push(Op::Linear {
            x: hn,
            weight: unembd_proj,
            dst: proj_tmp,
            m: batch as u32,
            in_f: ne as u32,
            out_f: ne as u32,
            w_off: (k * ne * ne) as u32,
        });
        g.push(Op::MatchMagnitude {
            x: proj_tmp,
            target: hidden,
            dst: proj_tmp,
            rows: batch as u32,
            dim: ne as u32,
        });
        g.push(Op::Add {
            a: acc,
            b: proj_tmp,
            dst: acc,
            n: (batch * ne) as u32,
        });
    }
    g.push(Op::Scale {
        x: acc,
        dst: hidden,
        s: 1.0 / c.hc_mult as f32,
        n: (batch * ne) as u32,
    });
}
