//! The LFM gated short-convolution mixer's emit (`MixerW::ShortConv`).
use super::MixerCtx;
use crate::seam::weights::ShortConvW;
use infr_core::graph::{Graph, Op};

/// Emit an LFM gated short-convolution layer's mixer (`MixerW::ShortConv`) into `sub`.
pub(super) fn emit_shortconv(g: &mut Graph, cx: &MixerCtx<'_>, sw: &ShortConvW) {
    let MixerCtx {
        c,
        batch,
        ne,
        hn,
        sub,
        k_cache,
        l,
        lfm_scratch,
        ..
    } = *cx;
    // LFM gated short convolution (`build_lfm_shortconv`): in_proj to B | C | X, then
    // C ⊙ conv(B ⊙ X) with the history in `k_cache[l]`, then out_proj.
    let (bcx, conv, _) = lfm_scratch.expect("an LFM short-convolution layer declares its scratch");
    g.push(Op::Linear {
        x: hn,
        weight: sw.in_proj,
        dst: bcx,
        m: batch as u32,
        in_f: ne as u32,
        out_f: (3 * ne) as u32,
        w_off: 0,
    });
    g.push(Op::ShortConv {
        bcx,
        weight: sw.conv,
        state: k_cache[l],
        dst: conv,
        rows: batch as u32,
        channels: ne as u32,
        kernel: c.shortconv_l_cache as u32,
    });
    g.push(Op::Linear {
        x: conv,
        weight: sw.out_proj,
        dst: sub,
        m: batch as u32,
        in_f: ne as u32,
        out_f: ne as u32,
        w_off: 0,
    });
}
