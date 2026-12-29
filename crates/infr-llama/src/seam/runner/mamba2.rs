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
    pub(super) z: Option<TensorId>,
    pub(super) bcdt: Option<TensorId>,
    pub(super) dt_raw: Option<TensorId>,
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
    pub(super) dt_dim: usize,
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
    let dt_dim = cfg.plamo2_dt_dim();
    let bc_w = n_group.max(1) * d_state;
    let conv_in = g.internal(f32_2d(batch, d_conv_in.max(1)));
    let conv_out = g.internal(f32_2d(batch, d_conv_in.max(1)));
    let x = if cfg.plamo2 {
        conv_out
    } else {
        g.internal(f32_2d(batch, d_inner.max(1)))
    };
    Mamba2Scratch {
        in_proj: g.internal(f32_2d(batch, d_in_proj.max(1))),
        conv_in,
        conv_out,
        x,
        z: cfg
            .plamo2
            .then(|| g.internal(f32_2d(batch, d_inner.max(1)))),
        bcdt: cfg
            .plamo2
            .then(|| g.internal(f32_2d(batch, (2 * d_state + dt_dim).max(1)))),
        dt_raw: cfg.plamo2.then(|| g.internal(f32_2d(batch, dt_dim.max(1)))),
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
        dt_dim,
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
    if cx.c.plamo2 {
        emit_plamo2_mamba2(g, cx, scratch, mw, conv_state, ssm_state, dst);
        return;
    }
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
        ..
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

/// Emit a PLaMo-2 Mamba-2 layer (`plamo2.cpp::build_plamo2_mamba_layer`):
/// `ssm_in` interleaves `(z, x)` per head -> `conv1d_silu(x)` -> `ssm_x` -> RMS-normed
/// `(B, C, dt)` -> `ssm_dt` + `ssm_dt.bias` -> single-group `Mamba2` scan -> `silu(z) * y` ->
/// `ssm_out`.
fn emit_plamo2_mamba2(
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
        z,
        bcdt,
        dt_raw,
        b,
        c,
        dt,
        y,
        d_inner,
        n_head,
        head_dim,
        d_state,
        dt_dim,
        ..
    } = *scratch;
    let z = z.expect("plamo2 declares Mamba2Scratch::z");
    let bcdt = bcdt.expect("plamo2 declares Mamba2Scratch::bcdt");
    let dt_raw = dt_raw.expect("plamo2 declares Mamba2Scratch::dt_raw");
    let ssm_x = mw.ssm_x.expect("plamo2 loads ssm_x");
    let ssm_dt = mw.ssm_dt.expect("plamo2 loads ssm_dt");
    let ssm_dt_norm = mw.ssm_dt_norm.expect("plamo2 loads ssm_dt_norm");
    let ssm_b_norm = mw.ssm_b_norm.expect("plamo2 loads ssm_b_norm");
    let ssm_c_norm = mw.ssm_c_norm.expect("plamo2 loads ssm_c_norm");

    // 1. Input projection: [batch, ne] -> [batch, 2 * d_inner], interleaved per head as [z_h | x_h].
    g.push(Op::Linear {
        x: mix_x,
        weight: mw.ssm_in,
        dst: in_proj,
        m: batch as u32,
        in_f: ne as u32,
        out_f: (2 * d_inner) as u32,
        w_off: 0,
    });
    g.push(Op::CopyStrided {
        src: in_proj,
        src_off: 0,
        src_stride: (2 * head_dim) as u32,
        dst: z,
        dst_off: 0,
        dst_stride: head_dim as u32,
        rows: (batch * n_head) as u32,
        n: head_dim as u32,
    });
    g.push(Op::CopyStrided {
        src: in_proj,
        src_off: head_dim as u32,
        src_stride: (2 * head_dim) as u32,
        dst: conv_in,
        dst_off: 0,
        dst_stride: head_dim as u32,
        rows: (batch * n_head) as u32,
        n: head_dim as u32,
    });

    // 2. Causal conv1d + SiLU over x only (`ssm.group_count == 0` -> `d_inner` channels).
    g.push(Op::Conv1dSilu {
        x: conv_in,
        weight: mw.conv1d,
        bias: None,
        state: conv_state,
        dst: conv_out,
        rows: batch as u32,
        channels: d_inner as u32,
        kernel: cfg.ssm_d_conv as u32,
    });

    // 3. Project conv_out to [B (d_state) | C (d_state) | dt_raw (dt_dim)], split, and RMSNorm each.
    let bcdt_w = 2 * d_state + dt_dim;
    g.push(Op::Linear {
        x: conv_out,
        weight: ssm_x,
        dst: bcdt,
        m: batch as u32,
        in_f: d_inner as u32,
        out_f: bcdt_w as u32,
        w_off: 0,
    });
    for (src_off, dst_buf, w) in [
        (0usize, b, d_state),
        (d_state, c, d_state),
        (2 * d_state, dt_raw, dt_dim),
    ] {
        g.push(Op::CopyStrided {
            src: bcdt,
            src_off: src_off as u32,
            src_stride: bcdt_w as u32,
            dst: dst_buf,
            dst_off: 0,
            dst_stride: w as u32,
            rows: batch as u32,
            n: w as u32,
        });
    }
    for (buf, w_norm, dim) in [
        (b, ssm_b_norm, d_state),
        (c, ssm_c_norm, d_state),
        (dt_raw, ssm_dt_norm, dt_dim),
    ] {
        g.push(Op::RmsNorm {
            x: buf,
            weight: w_norm,
            dst: buf,
            rows: batch as u32,
            dim: dim as u32,
            eps,
        });
    }

    // 4. Time-step projection (`dt_raw -> dt`) and selective scan (`n_group = 1` shares B/C across heads;
    //    `Op::Mamba2` folds `dt + dt_bias` before softplus and adds `x * D`).
    g.push(Op::Linear {
        x: dt_raw,
        weight: ssm_dt,
        dst: dt,
        m: batch as u32,
        in_f: dt_dim as u32,
        out_f: n_head as u32,
        w_off: 0,
    });
    g.push(Op::Mamba2 {
        x: conv_out,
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
        n_group: 1,
    });

    // 5. z-gate (`silu(z) * y`) and output projection.
    g.push(Op::GatedAct {
        gate: z,
        up: y,
        dst: y,
        rows: batch as u32,
        nff: d_inner as u32,
        act: Activation::Silu,
        up_off: 0,
        up_stride: 0,
        gate_stride: 0,
        gate_block_width: 0,
        swiglu_clamp: None,
    });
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
