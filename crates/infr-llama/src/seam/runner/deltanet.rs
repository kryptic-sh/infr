//! The gated-DeltaNet mixer's emit (`MixerW::DeltaNet`).
use super::MixerCtx;
use crate::hadamard::Site;
use crate::seam::weights::{DeltaW, KdaW};
use infr_core::graph::{Activation, Graph, Op};
use infr_core::tensor::TensorId;

/// The gated-DeltaNet mixer's scratch tensors and their widths.
#[derive(Clone, Copy)]
pub(super) struct DeltaScratch {
    pub(super) dn_qkvbuf: TensorId,
    pub(super) dn_zbuf: TensorId,
    pub(super) dn_convout: TensorId,
    pub(super) dn_qbuf: TensorId,
    pub(super) dn_kbuf: TensorId,
    pub(super) dn_vbuf: TensorId,
    pub(super) dn_bbuf: TensorId,
    pub(super) dn_abuf: TensorId,
    pub(super) dn_rank: TensorId,
    pub(super) dn_out: TensorId,
    pub(super) q35_cc: usize,
    pub(super) q35_di: usize,
    pub(super) q35_nk: usize,
    pub(super) q35_kd: usize,
    pub(super) q35_nv: usize,
    pub(super) q35_vd: usize,
    pub(super) q35_keydim: usize,
}

/// Emit a gated-DeltaNet layer's mixer (`MixerW::DeltaNet`), leaving its output in `sub`.
pub(super) fn emit_deltanet(
    g: &mut Graph,
    cx: &MixerCtx<'_>,
    scratch: &DeltaScratch,
    dw: &DeltaW,
    delta_strided_ok: bool,
    fuse_gated_rmsnorm: bool,
) {
    let MixerCtx {
        c,
        batch,
        ne,
        eps,
        hn,
        sub,
        k_cache,
        v_cache,
        l,
        mix_x,
        hadamard,
        hfold,
        ..
    } = *cx;
    let DeltaScratch {
        dn_qkvbuf,
        dn_zbuf,
        dn_convout,
        dn_qbuf,
        dn_kbuf,
        dn_vbuf,
        dn_bbuf,
        dn_abuf,
        dn_out,
        q35_cc,
        q35_di,
        q35_nk,
        q35_kd,
        q35_nv,
        q35_vd,
        q35_keydim,
        ..
    } = *scratch;
    // gated-DeltaNet linear attention (see docs/models/qwen35.md) — no KV cache; the
    // recurrent state lives in `k_cache[l]`/`v_cache[l]` (repurposed as
    // conv_state/s_state, see the matching alloc in `generate_dense_backend`).
    g.push(Op::Linear {
        x: mix_x,
        weight: dw.qkv,
        dst: dn_qkvbuf,
        m: batch as u32,
        in_f: ne as u32,
        out_f: q35_cc as u32,
        w_off: 0,
    });
    g.push(Op::Linear {
        x: mix_x,
        weight: dw.gate,
        dst: dn_zbuf,
        m: batch as u32,
        in_f: ne as u32,
        out_f: q35_di as u32,
        w_off: 0,
    });
    g.push(Op::Conv1dSilu {
        x: dn_qkvbuf,
        weight: dw.conv1d,
        bias: None,
        state: k_cache[l],
        dst: dn_convout,
        rows: batch as u32,
        channels: q35_cc as u32,
        kernel: c.ssm_d_conv as u32,
    });
    // Strided DeltaNet: when INFR_DELTA_STRIDED=1, q/k/v read from conv_out in both decode and
    // prefill, skipping 3 CopyStrided dispatches per layer. Only on a backend that honours the
    // stride (`Backend::deltanet_strided`).
    let delta_strided = delta_strided_ok;
    if !delta_strided {
        g.push(Op::CopyStrided {
            src: dn_convout,
            src_off: 0,
            src_stride: q35_cc as u32,
            dst: dn_qbuf,
            dst_off: 0,
            dst_stride: q35_keydim as u32,
            rows: batch as u32,
            n: q35_keydim as u32,
        });
        g.push(Op::CopyStrided {
            src: dn_convout,
            src_off: q35_keydim as u32,
            src_stride: q35_cc as u32,
            dst: dn_kbuf,
            dst_off: 0,
            dst_stride: q35_keydim as u32,
            rows: batch as u32,
            n: q35_keydim as u32,
        });
        g.push(Op::CopyStrided {
            src: dn_convout,
            src_off: (2 * q35_keydim) as u32,
            src_stride: q35_cc as u32,
            dst: dn_vbuf,
            dst_off: 0,
            dst_stride: (q35_nv * q35_vd) as u32,
            rows: batch as u32,
            n: (q35_nv * q35_vd) as u32,
        });
    }
    g.push(Op::Linear {
        x: hn,
        weight: dw.beta,
        dst: dn_bbuf,
        m: batch as u32,
        in_f: ne as u32,
        out_f: q35_nv as u32,
        w_off: 0,
    });
    g.push(Op::Linear {
        x: hn,
        weight: dw.alpha,
        dst: dn_abuf,
        m: batch as u32,
        in_f: ne as u32,
        out_f: q35_nv as u32,
        w_off: 0,
    });
    let (q_src, k_src, v_src) = if delta_strided {
        (dn_convout, dn_convout, dn_convout)
    } else {
        (dn_qbuf, dn_kbuf, dn_vbuf)
    };
    g.push(Op::DeltaNet {
        q: q_src,
        k: k_src,
        v: v_src,
        b: dn_bbuf,
        a: dn_abuf,
        a_coef: dw.ssm_a,
        dt_bias: dw.dt_bias,
        state: v_cache[l],
        dst: dn_out,
        rows: batch as u32,
        n_vhead: q35_nv as u32,
        n_khead: q35_nk as u32,
        head_k: q35_kd as u32,
        head_v: q35_vd as u32,
        eps: if c.qwen3next { eps } else { 1e-6 },
        grouped_heads: c.qwen3next,
        src_stride: if delta_strided { q35_cc as u32 } else { 0 },
    });
    // Gated RMSNorm per v-head: rmsnorm(out, ssm_norm) then * act(z). qwen35 uses SiLU (which
    // `Op::GatedRmsNorm` fuses into one dispatch when supported); qwen4exp uses Sigmoid.
    let gdn_gate_act = if c.qwen4exp {
        Activation::Sigmoid
    } else {
        Activation::Silu
    };
    if fuse_gated_rmsnorm && gdn_gate_act == Activation::Silu {
        g.push(Op::GatedRmsNorm {
            x: dn_out,
            weight: dw.ssm_norm,
            gate: dn_zbuf,
            dst: dn_out,
            rows: batch as u32,
            n_head: q35_nv as u32,
            head_dim: q35_vd as u32,
            eps,
        });
    } else {
        g.push(Op::QkNorm {
            x: dn_out,
            weight: Some(dw.ssm_norm),
            dst: dn_out,
            rows: batch as u32,
            n_head: q35_nv as u32,
            head_dim: q35_vd as u32,
            eps,
            x_stride: 0,
        });
        g.push(Op::GatedAct {
            gate: dn_zbuf,
            up: dn_out,
            dst: dn_out,
            rows: batch as u32,
            nff: (q35_nv * q35_vd) as u32,
            act: gdn_gate_act,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: None,
        });
    }
    let out_x = match (&hadamard, c.hadamard.as_ref().and_then(|h| h.gdn_perm)) {
        (Some(h), Some(perm)) if hfold(Site::MixerOut) => {
            h.forward_grouped(g, dn_out, batch, q35_di, perm)
        }
        (Some(h), None) if hfold(Site::MixerOut) => h.forward(g, dn_out, batch, q35_di),
        _ => dn_out,
    };
    g.push(Op::Linear {
        x: out_x,
        weight: dw.out,
        dst: sub,
        m: batch as u32,
        in_f: q35_di as u32,
        out_f: ne as u32,
        w_off: 0,
    });
    // DeltaNet's residual contribution is already in `sub` — skip the attention-only
    // code below (query/key/value projections, RoPE, Attention, o-proj) entirely.
}

/// Emit a Kimi Delta Attention (KDA) layer's mixer (`MixerW::Kda`), leaving its output in `sub`.
pub(super) fn emit_kda(
    g: &mut Graph,
    cx: &MixerCtx<'_>,
    scratch: &DeltaScratch,
    kw: &KdaW,
    delta_strided_ok: bool,
) {
    let MixerCtx {
        c,
        batch,
        ne,
        eps,
        hn,
        sub,
        k_cache,
        v_cache,
        l,
        mix_x,
        ..
    } = *cx;
    let DeltaScratch {
        dn_qkvbuf,
        dn_zbuf,
        dn_convout,
        dn_qbuf,
        dn_kbuf,
        dn_vbuf,
        dn_bbuf,
        dn_abuf,
        dn_rank,
        dn_out,
        q35_cc: kda_cc,
        q35_di: kda_di,
        q35_nk: kda_nh,
        q35_kd: kda_hd,
        ..
    } = *scratch;
    if let (Some(wk), Some(wv)) = (kw.wk, kw.wv) {
        for (weight, dst, dst_off) in [
            (kw.wq, dn_qbuf, 0usize),
            (wk, dn_kbuf, kda_di),
            (wv, dn_vbuf, 2 * kda_di),
        ] {
            g.push(Op::Linear {
                x: mix_x,
                weight,
                dst,
                m: batch as u32,
                in_f: ne as u32,
                out_f: kda_di as u32,
                w_off: 0,
            });
            g.push(Op::CopyStrided {
                src: dst,
                src_off: 0,
                src_stride: kda_di as u32,
                dst: dn_qkvbuf,
                dst_off: dst_off as u32,
                dst_stride: kda_cc as u32,
                rows: batch as u32,
                n: kda_di as u32,
            });
        }
    } else {
        g.push(Op::Linear {
            x: mix_x,
            weight: kw.wq,
            dst: dn_qkvbuf,
            m: batch as u32,
            in_f: ne as u32,
            out_f: kda_cc as u32,
            w_off: 0,
        });
    }
    g.push(Op::Conv1dSilu {
        x: dn_qkvbuf,
        weight: kw.conv1d,
        bias: None,
        state: k_cache[l],
        dst: dn_convout,
        rows: batch as u32,
        channels: kda_cc as u32,
        kernel: c.ssm_d_conv as u32,
    });
    if !delta_strided_ok {
        for (src_off, dst) in [(0usize, dn_qbuf), (kda_di, dn_kbuf), (2 * kda_di, dn_vbuf)] {
            g.push(Op::CopyStrided {
                src: dn_convout,
                src_off: src_off as u32,
                src_stride: kda_cc as u32,
                dst,
                dst_off: 0,
                dst_stride: kda_di as u32,
                rows: batch as u32,
                n: kda_di as u32,
            });
        }
    }
    // Per-key-dim decay input `a = f_b(f_a(hn))` (or direct `f_a(hn)` on `bailingmoe3`) and
    // mixing `beta = beta_proj(hn)`.
    if let Some(f_b) = kw.f_b {
        g.push(Op::Linear {
            x: hn,
            weight: kw.f_a,
            dst: dn_rank,
            m: batch as u32,
            in_f: ne as u32,
            out_f: kda_hd as u32,
            w_off: 0,
        });
        g.push(Op::Linear {
            x: dn_rank,
            weight: f_b,
            dst: dn_abuf,
            m: batch as u32,
            in_f: kda_hd as u32,
            out_f: kda_di as u32,
            w_off: 0,
        });
    } else {
        g.push(Op::Linear {
            x: hn,
            weight: kw.f_a,
            dst: dn_abuf,
            m: batch as u32,
            in_f: ne as u32,
            out_f: kda_di as u32,
            w_off: 0,
        });
    }
    g.push(Op::Linear {
        x: hn,
        weight: kw.beta,
        dst: dn_bbuf,
        m: batch as u32,
        in_f: ne as u32,
        out_f: kda_nh as u32,
        w_off: 0,
    });
    let (q_src, k_src, v_src) = if delta_strided_ok {
        (dn_convout, dn_convout, dn_convout)
    } else {
        (dn_qbuf, dn_kbuf, dn_vbuf)
    };
    g.push(Op::Kda {
        q: q_src,
        k: k_src,
        v: v_src,
        b: dn_bbuf,
        a: dn_abuf,
        a_coef: kw.ssm_a,
        dt_bias: kw.dt_bias,
        state: v_cache[l],
        dst: dn_out,
        rows: batch as u32,
        n_vhead: kda_nh as u32,
        n_khead: kda_nh as u32,
        head_k: kda_hd as u32,
        head_v: kda_hd as u32,
        eps: if c.glm5_next { 1e-6 } else { eps },
        gate_lower_bound: c.kda_gate_lower_bound,
        src_stride: if delta_strided_ok { kda_cc as u32 } else { 0 },
    });
    // Output gate `g2 = g_b(g_a(hn))` (or single full-rank `ssm_g(hn)` on `kimi-k3`), per-head
    // RMSNorm (`ssm_norm`), sigmoid gate, and `wo`.
    if let Some(g_b) = kw.g_b {
        g.push(Op::Linear {
            x: hn,
            weight: kw.g_a,
            dst: dn_rank,
            m: batch as u32,
            in_f: ne as u32,
            out_f: kda_hd as u32,
            w_off: 0,
        });
        g.push(Op::Linear {
            x: dn_rank,
            weight: g_b,
            dst: dn_zbuf,
            m: batch as u32,
            in_f: kda_hd as u32,
            out_f: kda_di as u32,
            w_off: 0,
        });
    } else {
        g.push(Op::Linear {
            x: hn,
            weight: kw.g_a,
            dst: dn_zbuf,
            m: batch as u32,
            in_f: ne as u32,
            out_f: kda_di as u32,
            w_off: 0,
        });
    }
    g.push(Op::QkNorm {
        x: dn_out,
        weight: Some(kw.ssm_norm),
        dst: dn_out,
        rows: batch as u32,
        n_head: kda_nh as u32,
        head_dim: kda_hd as u32,
        eps,
        x_stride: 0,
    });
    g.push(Op::GatedAct {
        gate: dn_zbuf,
        up: dn_out,
        dst: dn_out,
        rows: batch as u32,
        nff: kda_di as u32,
        act: Activation::Sigmoid,
        up_off: 0,
        up_stride: 0,
        gate_stride: 0,
        gate_block_width: 0,
        swiglu_clamp: None,
    });
    g.push(Op::Linear {
        x: dn_out,
        weight: kw.out,
        dst: sub,
        m: batch as u32,
        in_f: kda_di as u32,
        out_f: ne as u32,
        w_off: 0,
    });
}
