//! The Mamba-2 selective state-space mixer's emit (`MixerW::Mamba2`).
use super::{MixerCtx, f32_2d};
use crate::Config;
use crate::seam::weights::Mamba2W;
use infr_core::graph::{Activation, Graph, Op};
use infr_core::tensor::TensorId;

/// Scratch tensors and widths shared across Mamba-2 layers.
#[derive(Clone, Copy)]
pub(super) struct Mamba2Scratch {
    pub(super) in_proj: TensorId,
    pub(super) conv_in: TensorId,
    pub(super) conv_out: TensorId,
    pub(super) x: TensorId,
    pub(super) b: TensorId,
    pub(super) c: TensorId,
    pub(super) dt: TensorId,
    pub(super) y: TensorId,
    pub(super) out: Option<TensorId>,
    pub(super) d_inner: usize,
    pub(super) d_conv_in: usize,
    pub(super) n_head: usize,
    pub(super) head_dim: usize,
    pub(super) d_state: usize,
    pub(super) n_group: usize,
    pub(super) d_in_proj: usize,
}

/// Declare Mamba-2 scratch tensors for `batch` rows.
pub(super) fn declare_mamba2_scratch(g: &mut Graph, cfg: &Config, batch: usize) -> Mamba2Scratch {
    let d_inner = cfg.ssm_d_inner;
    let d_conv_in = cfg.q35_conv_channels();
    let n_head = cfg.ssm_dt_rank;
    let head_dim = cfg.mamba2_head_dim();
    let d_state = cfg.ssm_d_state;
    let n_group = cfg.ssm_n_group;
    let d_in_proj = cfg.mamba2_in_proj_dim();
    let bc_w = n_group * d_state;
    Mamba2Scratch {
        in_proj: g.internal(f32_2d(batch, d_in_proj.max(1))),
        conv_in: g.internal(f32_2d(batch, d_conv_in.max(1))),
        conv_out: g.internal(f32_2d(batch, d_conv_in.max(1))),
        x: g.internal(f32_2d(batch, d_inner.max(1))),
        b: g.internal(f32_2d(batch, bc_w.max(1))),
        c: g.internal(f32_2d(batch, bc_w.max(1))),
        dt: g.internal(f32_2d(batch, n_head.max(1))),
        y: g.internal(f32_2d(batch, d_inner.max(1))),
        out: cfg.falcon_h1.then(|| g.internal(f32_2d(batch, cfg.n_embd))),
        d_inner,
        d_conv_in,
        n_head,
        head_dim,
        d_state,
        n_group,
        d_in_proj,
    }
}

/// Emit a Mamba-2 layer's mixer (`MixerW::Mamba2` or `MixerW::AttnMamba2`), leaving its output
/// in `dst`.
pub(super) fn emit_mamba2(
    g: &mut Graph,
    cx: &MixerCtx<'_>,
    scratch: &Mamba2Scratch,
    mw: &Mamba2W,
    conv_state: TensorId,
    ssm_state: TensorId,
    dst: TensorId,
) {
    let MixerCtx {
        c: cfg,
        batch,
        ne,
        eps,
        mix_x,
        ..
    } = *cx;
    let Mamba2Scratch {
        in_proj,
        conv_in,
        conv_out,
        x,
        b,
        c,
        dt,
        y,
        out: _,
        d_inner,
        d_conv_in,
        n_head,
        head_dim,
        d_state,
        n_group,
        d_in_proj,
    } = *scratch;
    let bc_w = n_group * d_state;

    // Input projection: [batch, ne] -> [batch, 2*d_inner + 2*n_group*d_state + n_head].
    // Each row packs `[z (d_inner) | xBC (d_conv_in) | dt (n_head)]`.
    g.push(Op::Linear {
        x: mix_x,
        weight: mw.ssm_in,
        dst: in_proj,
        m: batch as u32,
        in_f: ne as u32,
        out_f: d_in_proj as u32,
        w_off: 0,
    });
    g.push(Op::CopyStrided {
        src: in_proj,
        src_off: d_inner as u32,
        src_stride: d_in_proj as u32,
        dst: conv_in,
        dst_off: 0,
        dst_stride: d_conv_in as u32,
        rows: batch as u32,
        n: d_conv_in as u32,
    });
    g.push(Op::CopyStrided {
        src: in_proj,
        src_off: (d_inner + d_conv_in) as u32,
        src_stride: d_in_proj as u32,
        dst: dt,
        dst_off: 0,
        dst_stride: n_head as u32,
        rows: batch as u32,
        n: n_head as u32,
    });

    // Causal conv1d (+ optional bias) + SiLU over `[x | B | C]`.
    g.push(Op::Conv1dSilu {
        x: conv_in,
        weight: mw.conv1d,
        bias: mw.conv1d_b,
        state: conv_state,
        dst: conv_out,
        rows: batch as u32,
        channels: d_conv_in as u32,
        kernel: cfg.ssm_d_conv as u32,
    });
    g.push(Op::CopyStrided {
        src: conv_out,
        src_off: 0,
        src_stride: d_conv_in as u32,
        dst: x,
        dst_off: 0,
        dst_stride: d_inner as u32,
        rows: batch as u32,
        n: d_inner as u32,
    });
    g.push(Op::CopyStrided {
        src: conv_out,
        src_off: d_inner as u32,
        src_stride: d_conv_in as u32,
        dst: b,
        dst_off: 0,
        dst_stride: bc_w as u32,
        rows: batch as u32,
        n: bc_w as u32,
    });
    g.push(Op::CopyStrided {
        src: conv_out,
        src_off: (d_inner + bc_w) as u32,
        src_stride: d_conv_in as u32,
        dst: c,
        dst_off: 0,
        dst_stride: bc_w as u32,
        rows: batch as u32,
        n: bc_w as u32,
    });

    // Selective scan (includes softplus(dt + dt_bias), exp(dt * A), + D * x).
    g.push(Op::Mamba2 {
        x,
        b,
        c,
        dt,
        a: mw.ssm_a,
        d: mw.ssm_d,
        dt_bias: mw.dt_bias,
        state: ssm_state,
        dst: y,
        rows: batch as u32,
        n_head: n_head as u32,
        head_dim: head_dim as u32,
        d_state: d_state as u32,
        n_group: n_group as u32,
    });

    // z-gate (`silu(z) * y`), reading `z` from `in_proj[0..d_inner]`.
    g.push(Op::GatedAct {
        gate: in_proj,
        up: y,
        dst: y,
        rows: batch as u32,
        nff: d_inner as u32,
        act: Activation::Silu,
        up_off: 0,
        up_stride: 0,
        gate_stride: d_in_proj as u32,
        gate_block_width: 0,
        swiglu_clamp: None,
    });

    // Optional grouped RMSNorm with `ssm_norm.weight` (`[d_inner / n_group, n_group]`).
    if let Some(ssm_norm) = mw.ssm_norm {
        g.push(Op::QkNorm {
            x: y,
            weight: None,
            dst: y,
            rows: batch as u32,
            n_head: n_group as u32,
            head_dim: (d_inner / n_group) as u32,
            eps,
            x_stride: 0,
        });
        g.push(Op::MulVec {
            x: y,
            vec: ssm_norm,
            dst: y,
            rows: batch as u32,
            n: d_inner as u32,
        });
    }

    g.push(Op::Linear {
        x: y,
        weight: mw.out,
        dst,
        m: batch as u32,
        in_f: d_inner as u32,
        out_f: ne as u32,
        w_off: 0,
    });
}
