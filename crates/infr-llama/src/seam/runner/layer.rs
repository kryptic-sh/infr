//! One layer of the stack: its input norm and mixer, the residual and FFN around it, and
//! gemma4-E2B's per-layer input.
use super::attention::{AttnLayer, AttnScratch, Lin, emit_attention};
use super::deltanet::{emit_deltanet, emit_kda};
use super::dsv4::{emit_dsv4, emit_dsv41};
use super::ffn::{FfnCtx, emit_ffn};
use super::handles::SharedKvHandle;
use super::mamba2::emit_mamba2;
use super::mla::{HyV4FlashKpool, MlaScratch, emit_mla};
use super::scratch::{HcScratch, Scratch};
use super::shortconv::emit_shortconv;
use super::{LayerSlice, MixerCtx};
use crate::Config;
use crate::hadamard::{HadamardOps, Site};
use crate::seam::dsv4_emit::Dsv4Tiers;
use crate::seam::dsv41_emit::Dsv41Tiers;
use crate::seam::routing::{RouteAsk, RouteHandles};
use crate::seam::weights::{Dsv41EngramW, HcTriple, LayerW, MixerW, Qwen4HcMixW, Qwen4PleW};
use infr_core::graph::{Activation, AttnMask, Graph, HyperGates, Op};
use infr_core::tensor::TensorId;

/// What the layers of one graph read: the model, what the build is for, the scratch, the graph's
/// inputs and the weights all layers share.
#[derive(Clone, Copy)]
pub(super) struct LayerCtx<'a> {
    pub(super) c: &'a Config,
    pub(super) ne: usize,
    pub(super) npl: usize,
    pub(super) gemma4: bool,
    pub(super) act: Activation,
    pub(super) fuse_qkv: bool,
    pub(super) has_disk_wqkv: &'a [bool],
    pub(super) delta_strided_ok: bool,
    pub(super) attn_strided_ok: bool,
    pub(super) attn_bias_ok: bool,
    pub(super) fuse_gated_rmsnorm: bool,
    pub(super) out_scale: &'a [Option<f32>],
    pub(super) dec_out_scale: &'a [Option<f32>],
    pub(super) route_ask: Option<RouteAsk>,
    pub(super) batch: usize,
    pub(super) start_pos: usize,
    pub(super) denoise: bool,
    pub(super) eps: f32,
    pub(super) s: &'a Scratch,
    pub(super) hidden: TensorId,
    pub(super) positions: TensorId,
    pub(super) rope_freqs: Option<TensorId>,
    pub(super) yarn_ff: Option<TensorId>,
    pub(super) tok_ids: Option<TensorId>,
    pub(super) k_cache: &'a LayerSlice<TensorId>,
    pub(super) v_cache: &'a LayerSlice<TensorId>,
    pub(super) comp: &'a LayerSlice<Vec<TensorId>>,
    pub(super) dsv4_tiers: &'a Option<Dsv4Tiers>,
    pub(super) dsv41_tiers: &'a Option<Dsv41Tiers>,
    pub(super) qsa_tier: Option<&'a super::qsa::QsaTier>,
    pub(super) msa_tier: Option<&'a super::msa::MsaTier>,
    pub(super) hy_v4_flash_kpool: Option<HyV4FlashKpool>,
    pub(super) kpool_tier: Option<&'a super::kpool::KpoolTier>,
    pub(super) q_positions: TensorId,
    pub(super) per_layer_inp: Option<TensorId>,
    pub(super) q4_ple_in: Option<TensorId>,
    pub(super) q4_ple_state: Option<TensorId>,
    pub(super) dsv41_engram_in: Option<TensorId>,
    pub(super) hy_v4_flash_engram_valid_in: Option<TensorId>,
    pub(super) v_ones: Option<TensorId>,
    pub(super) qk_ones: Option<TensorId>,
    pub(super) hc_ones: Option<TensorId>,
    pub(super) router_ones: Option<TensorId>,
    pub(super) altup_ones: Option<TensorId>,
    pub(super) engram_lookup_ones: Option<TensorId>,
    pub(super) ln_zero: Option<TensorId>,
    pub(super) mla_q_gain: Option<TensorId>,
    pub(super) ix_q_gain: Option<TensorId>,
    pub(super) hadamard: &'a Option<HadamardOps>,
    pub(super) shared_kv_tap: &'a [usize],
    pub(super) weight_scales: &'a std::collections::HashMap<TensorId, f32>,
}

// DeepSeek V4 hyper-connection WRAP-PRE: everything between the widened residual `res` and
// the single `[batch, n_embd]` vector `dst` a sublayer consumes.
//
//   normed = rmsnorm(res flattened to hc_mult*n_embd)     (weightless — `hc_ones`)
//   mixes  = normed · triple.fn                            [(2+hc)*hc]
//   (pre, post, comb) = HyperConnectMix(mixes, scale, base)
//   dst    = Σ_h res[·, h, ·] * pre[·, h]
//
// `post`/`comb` stay in `hc_post`/`hc_comb` for the matching `Op::HyperConnectPost` that
// closes this wrap. The two wraps of a layer are strictly sequential (attention's Post runs
// before the FFN's Mix overwrites them), which is what lets one pair of buffers serve both.
fn hc_compute_mix(
    g: &mut Graph,
    lc: &LayerCtx<'_>,
    t: &HcTriple,
    res: TensorId,
    pre_dst: TensorId,
) {
    let LayerCtx {
        c,
        batch,
        eps,
        hc_ones,
        ..
    } = *lc;
    let HcScratch {
        hcw,
        hc_normed,
        hc_mixes,
        hc_post,
        hc_comb,
        ..
    } = lc.s.hc;
    let ones = hc_ones.expect("HC build always declares hc_ones");
    g.push(Op::RmsNorm {
        x: res,
        weight: ones,
        dst: hc_normed,
        rows: batch as u32,
        dim: hcw as u32,
        eps,
    });
    if c.is_hy_v4_core() {
        g.push(Op::Linear {
            x: hc_normed,
            weight: t.w_fn,
            dst: hc_mixes,
            m: batch as u32,
            in_f: hcw as u32,
            out_f: (2 * c.hc_mult) as u32,
            w_off: 0,
        });
        g.push(Op::HyperConnectMixIndep {
            mixes: hc_mixes,
            scale: t.scale,
            base: t.base,
            pre: pre_dst,
            post: hc_post,
            rows: batch as u32,
            hc: c.hc_mult as u32,
            eps: c.hc_eps,
            magnitude: c.hc_magnitude,
        });
    } else {
        g.push(Op::Linear {
            x: hc_normed,
            weight: t.w_fn,
            dst: hc_mixes,
            m: batch as u32,
            in_f: hcw as u32,
            out_f: ((2 + c.hc_mult) * c.hc_mult) as u32,
            w_off: 0,
        });
        g.push(Op::HyperConnectMix {
            mixes: hc_mixes,
            scale: t.scale,
            base: t.base,
            pre: pre_dst,
            gates: Some(HyperGates {
                post: hc_post,
                comb: hc_comb,
            }),
            rows: batch as u32,
            hc: c.hc_mult as u32,
            eps: c.hc_eps,
            n_iter: c.hc_sinkhorn_iters as u32,
        });
    }
}

fn hc_wrap_pre(g: &mut Graph, lc: &LayerCtx<'_>, t: &HcTriple, res: TensorId, dst: TensorId) {
    let LayerCtx { c, ne, batch, .. } = *lc;
    let hc_pre = lc.s.hc.hc_pre;
    hc_compute_mix(g, lc, t, res, hc_pre);
    g.push(Op::HyperConnectPre {
        x: res,
        weights: hc_pre,
        dst,
        rows: batch as u32,
        hc: c.hc_mult as u32,
        n_embd: ne as u32,
    });
}

/// `qwen4exp` elementwise hyper-connection mixer: per-stream RMSNorm scaled by `w.norm`,
/// low-rank `silu((w.down @ xn) / hc)` -> `w.up`, gated mean over streams into `dst`, and (when
/// `with_inject`) `(w.inject @ xn) / hc` into `hc.hc_inject`.
#[expect(
    clippy::too_many_arguments,
    reason = "hyper-connection mixer weights, scratch, and source/dest handles"
)]
pub(super) fn emit_q4_hc_mix(
    g: &mut Graph,
    c: &Config,
    batch: usize,
    ne: usize,
    eps: f32,
    ones: TensorId,
    hc: HcScratch,
    w: Qwen4HcMixW,
    res: TensorId,
    dst: TensorId,
    with_inject: bool,
) {
    let hc_mult = c.hc_mult as u32;
    let hc_lr = c.hc_low_rank as u32;
    let hcw = hc.hcw as u32;
    g.push(Op::RmsNorm {
        x: res,
        weight: ones,
        dst: hc.hc_normed,
        rows: (batch * c.hc_mult) as u32,
        dim: ne as u32,
        eps,
    });
    g.push(Op::MulVec {
        x: hc.hc_normed,
        vec: w.norm,
        dst: hc.hc_normed,
        rows: batch as u32,
        n: hcw,
    });
    g.push(Op::Linear {
        x: hc.hc_normed,
        weight: w.down,
        dst: hc.hc_lo,
        m: batch as u32,
        in_f: hcw,
        out_f: hc_lr,
        w_off: 0,
    });
    g.push(Op::Scale {
        x: hc.hc_lo,
        dst: hc.hc_lo,
        s: 1.0 / c.hc_mult as f32,
        n: (batch * c.hc_low_rank) as u32,
    });
    g.push(Op::Silu {
        x: hc.hc_lo,
        dst: hc.hc_lo,
        n: (batch * c.hc_low_rank) as u32,
    });
    g.push(Op::Linear {
        x: hc.hc_lo,
        weight: w.up,
        dst: hc.hc_gate,
        m: batch as u32,
        in_f: hc_lr,
        out_f: hcw,
        w_off: 0,
    });
    g.push(Op::HyperConnectPreGated {
        x: hc.hc_normed,
        gate: hc.hc_gate,
        dst,
        rows: batch as u32,
        hc: hc_mult,
        n_embd: ne as u32,
    });
    if with_inject && let Some(w_inj) = w.inject {
        g.push(Op::Linear {
            x: hc.hc_normed,
            weight: w_inj,
            dst: hc.hc_inject,
            m: batch as u32,
            in_f: hcw,
            out_f: hc_mult,
            w_off: 0,
        });
        g.push(Op::Scale {
            x: hc.hc_inject,
            dst: hc.hc_inject,
            s: 1.0 / c.hc_mult as f32,
            n: (batch * c.hc_mult) as u32,
        });
    }
}

/// `qwen4exp` per-layer n-gram hash embedding module: key/value projections of the host-gathered
/// hash rows, per-stream RMSNorm + signed-sqrt sigmoid gate + broadcast multiply, per-stream
/// RMSNorm + dilated depthwise causal conv1d + SiLU, and residual `hidden + gated + conv_out`.
fn emit_q4_ple(g: &mut Graph, lc: &LayerCtx<'_>, pw: Qwen4PleW, lin: &Lin<'_>) {
    let LayerCtx {
        c,
        batch,
        ne,
        eps,
        hc_ones,
        q4_ple_in,
        q4_ple_state,
        ..
    } = *lc;
    let ple = c
        .qwen4_ple
        .as_ref()
        .expect("emit_q4_ple requires Config::qwen4_ple");
    let emb = q4_ple_in.expect("qwen4exp PLE layer always declares q4_ple_in");
    let state = q4_ple_state.expect("qwen4exp PLE layer always declares q4_ple_state");
    let ones = hc_ones.expect("qwen4exp build always declares hc_ones");
    let hc = c.hc_mult;
    let hcw = hc * ne;
    let hcr0 = lc.s.hc.hcr[0];
    let eff_k = (ple.conv_kernel - 1) * ple.ngram_size + 1;

    let ple_k = g.internal(super::f32_2d(batch, hcw));
    let ple_v = g.internal(super::f32_2d(batch, ne));
    lin(g, emb, pw.key, ple_k, batch, ne, hcw);
    lin(g, emb, pw.value, ple_v, batch, ne, ne);

    let ple_kn = g.internal(super::f32_2d(batch, hcw));
    g.push(Op::RmsNorm {
        x: ple_k,
        weight: ones,
        dst: ple_kn,
        rows: (batch * hc) as u32,
        dim: ne as u32,
        eps,
    });
    g.push(Op::MulVec {
        x: ple_kn,
        vec: pw.norm_key,
        dst: ple_kn,
        rows: batch as u32,
        n: hcw as u32,
    });

    let ple_qn = g.internal(super::f32_2d(batch, hcw));
    g.push(Op::RmsNorm {
        x: hcr0,
        weight: ones,
        dst: ple_qn,
        rows: (batch * hc) as u32,
        dim: ne as u32,
        eps,
    });
    g.push(Op::MulVec {
        x: ple_qn,
        vec: pw.norm_query,
        dst: ple_qn,
        rows: batch as u32,
        n: hcw as u32,
    });

    let ple_gated = g.internal(super::f32_2d(batch, hcw));
    g.push(Op::PleGate {
        key: ple_kn,
        query: ple_qn,
        value: ple_v,
        hc_scale: None,
        valid: None,
        dst: ple_gated,
        rows: batch as u32,
        hc: hc as u32,
        n_embd: ne as u32,
        copysign: false,
    });

    let ple_normed = g.internal(super::f32_2d(batch, hcw));
    g.push(Op::RmsNorm {
        x: ple_gated,
        weight: ones,
        dst: ple_normed,
        rows: (batch * hc) as u32,
        dim: ne as u32,
        eps,
    });
    g.push(Op::MulVec {
        x: ple_normed,
        vec: pw.norm_conv,
        dst: ple_normed,
        rows: batch as u32,
        n: hcw as u32,
    });

    let ple_conv_out = g.internal(super::f32_2d(batch, hcw));
    g.push(Op::Conv1dSilu {
        x: ple_normed,
        weight: pw.conv1d,
        bias: None,
        state,
        dst: ple_conv_out,
        rows: batch as u32,
        channels: hcw as u32,
        kernel: eff_k as u32,
    });

    g.push(Op::Add {
        a: ple_gated,
        b: ple_conv_out,
        dst: ple_gated,
        n: (batch * hcw) as u32,
    });
    g.push(Op::Add {
        a: hcr0,
        b: ple_gated,
        dst: hcr0,
        n: (batch * hcw) as u32,
    });
}

/// `deepseek41` and `hy_v4_flash` Engram n-gram hash embedding module.
///
/// `deepseek41` projects raw buckets directly into `[key, value]` with `c.rms_eps`;
/// `hy_v4_flash` first normalizes and scales bucket rows by `engram_lookup_norm`, adds
/// `engram_kv_b` to `[key, value]`, normalizes `value` by `engram_pre_gamma`, adds
/// `engram_hc_scale` inside `Op::PleGate`, masks dead tokens via `valid`, and uses fp32 machine
/// epsilon (`HY_V4_FLASH_ENGRAM_EPS = 1.1920929e-7`).
fn emit_dsv41_engram(g: &mut Graph, lc: &LayerCtx<'_>, e: usize, ew: Dsv41EngramW, lin: &Lin<'_>) {
    const HY_V4_FLASH_ENGRAM_EPS: f32 = 1.192_092_9e-7;
    let LayerCtx {
        c,
        batch,
        ne,
        eps,
        hc_ones,
        engram_lookup_ones,
        dsv41_engram_in,
        hy_v4_flash_engram_valid_in,
        ..
    } = *lc;
    let engram = c
        .dsv41_engram
        .as_ref()
        .expect("emit_dsv41_engram requires Config::dsv41_engram");
    let engram_in = dsv41_engram_in.expect("Engram layer declares dsv41_engram_in");
    let ones = hc_ones.expect("Engram build declares hc_ones");
    let hc = c.hc_mult;
    let hcw = hc * ne;
    let hcr0 = lc.s.hc.hcr[0];
    let row_w = engram.row_width();
    let engram_eps = if c.hy_v4_flash {
        HY_V4_FLASH_ENGRAM_EPS
    } else {
        eps
    };
    let rows = if engram.layers.len() == 1 {
        engram_in
    } else {
        let r = g.internal(super::f32_2d(batch, row_w));
        g.push(Op::Copy {
            src: engram_in,
            src_off: (e * batch * row_w) as u32,
            dst: r,
            dst_off: 0,
            n: (batch * row_w) as u32,
        });
        r
    };
    let proj_in = if let Some(lookup_norm) = ew.lookup_norm {
        let lookup_ones = engram_lookup_ones.expect("hy_v4_flash Engram declares lookup_ones");
        let r_norm = g.internal(super::f32_2d(batch, row_w));
        g.push(Op::RmsNorm {
            x: rows,
            weight: lookup_ones,
            dst: r_norm,
            rows: (batch * engram.head_count) as u32,
            dim: engram.head_dim as u32,
            eps: engram_eps,
        });
        g.push(Op::MulVec {
            x: r_norm,
            vec: lookup_norm,
            dst: r_norm,
            rows: batch as u32,
            n: row_w as u32,
        });
        r_norm
    } else {
        rows
    };
    let kv = g.internal(super::f32_2d(batch, (hc + 1) * ne));
    lin(g, proj_in, ew.kv, kv, batch, row_w, (hc + 1) * ne);
    if let Some(kv_b) = ew.kv_b {
        g.push(Op::AddBias {
            x: kv,
            bias: kv_b,
            dst: kv,
            rows: batch as u32,
            n: ((hc + 1) * ne) as u32,
        });
    }
    let key = g.internal(super::f32_2d(batch, hcw));
    let val = g.internal(super::f32_2d(batch, ne));
    g.push(Op::CopyStrided {
        src: kv,
        src_off: 0,
        src_stride: ((hc + 1) * ne) as u32,
        dst: key,
        dst_off: 0,
        dst_stride: hcw as u32,
        rows: batch as u32,
        n: hcw as u32,
    });
    g.push(Op::CopyStrided {
        src: kv,
        src_off: hcw as u32,
        src_stride: ((hc + 1) * ne) as u32,
        dst: val,
        dst_off: 0,
        dst_stride: ne as u32,
        rows: batch as u32,
        n: ne as u32,
    });
    let kn = g.internal(super::f32_2d(batch, hcw));
    g.push(Op::RmsNorm {
        x: key,
        weight: ones,
        dst: kn,
        rows: (batch * hc) as u32,
        dim: ne as u32,
        eps: engram_eps,
    });
    let xn = g.internal(super::f32_2d(batch, hcw));
    g.push(Op::RmsNorm {
        x: hcr0,
        weight: ones,
        dst: xn,
        rows: (batch * hc) as u32,
        dim: ne as u32,
        eps: engram_eps,
    });
    g.push(Op::MulVec {
        x: xn,
        vec: ew.gate,
        dst: xn,
        rows: batch as u32,
        n: hcw as u32,
    });
    let signal = if let Some(pre_gamma) = ew.pre_gamma {
        let sig = g.internal(super::f32_2d(batch, ne));
        g.push(Op::RmsNorm {
            x: val,
            weight: pre_gamma,
            dst: sig,
            rows: batch as u32,
            dim: ne as u32,
            eps: engram_eps,
        });
        sig
    } else {
        val
    };
    let gated = g.internal(super::f32_2d(batch, hcw));
    g.push(Op::PleGate {
        key: kn,
        query: xn,
        value: signal,
        hc_scale: ew.hc_scale,
        valid: if c.hy_v4_flash {
            hy_v4_flash_engram_valid_in
        } else {
            None
        },
        dst: gated,
        rows: batch as u32,
        hc: hc as u32,
        n_embd: ne as u32,
        copysign: true,
    });
    g.push(Op::Add {
        a: hcr0,
        b: gated,
        dst: hcr0,
        n: (batch * hcw) as u32,
    });
}

/// Emit layer `l`.
#[expect(
    clippy::too_many_arguments,
    reason = "layer emit threads graph, context, index, weights, linear helper, routing handles, shared-KV handles, and MLA mask"
)]
pub(super) fn emit_layer(
    g: &mut Graph,
    lc: &LayerCtx<'_>,
    l: usize,
    lw: &LayerW,
    lin: &Lin<'_>,
    route_h: &mut Vec<RouteHandles>,
    shared_kv_out: &mut Vec<SharedKvHandle>,
    last_mla_key_mask: &mut Option<TensorId>,
) {
    let LayerCtx {
        c,
        ne,
        act,
        out_scale,
        dec_out_scale,
        route_ask,
        batch,
        start_pos,
        denoise,
        eps,
        hidden,
        positions,
        yarn_ff,
        tok_ids,
        k_cache,
        v_cache,
        comp,
        hadamard,
        ..
    } = *lc;
    let Scratch {
        hn,
        q,
        q16,
        attn,
        hc: HcScratch { hcr, .. },
        gbuf,
        ubuf,
        gubuf,
        actbuf,
        sub,
        d_out,
        router_tmp,
        moe_in,
        moe_out,
        moe_latent,
        shexp_gate,
        lfm_scratch,
        head_gate,
        ..
    } = *lc.s;
    let nh = c.layer_n_head(l);
    let nff_l = c.layer_n_ff(l);
    if c.gemma3n {
        let (layer, mask) = layer_attention(lc, l);
        let theta = c.layer_rope_theta(l);
        let hfold = |_site: Site| false;
        let cx = MixerCtx {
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
            v_cache,
            comp,
            l,
            mix_x: hn,
            theta,
            mask,
            hadamard,
            hfold: &hfold,
            lfm_scratch,
            qsa_tier: lc.qsa_tier,
            msa_tier: lc.msa_tier,
            hy_v4_flash_kpool: lc.hy_v4_flash_kpool,
            kpool_tier: lc.kpool_tier,
            head_gate,
            ln_zero: lc.ln_zero,
            attn_strided_ok: lc.attn_strided_ok,
            attn_bias_ok: lc.attn_bias_ok,
            weight_scales: lc.weight_scales,
        };
        let ffn = FfnCtx {
            lw,
            nff_l,
            act,
            hidden,
            gubuf,
            gbuf,
            ubuf,
            actbuf,
            d_out,
            router_tmp,
            router_ones: lc.router_ones,
            moe_in,
            moe_out,
            moe_latent,
            shexp_gate,
            tok_ids,
            route_ask,
            clamp_exp: None,
            clamp_shexp: None,
        };
        super::gemma3n::emit_gemma3n_layer(
            g,
            lc,
            l,
            lw,
            lin,
            route_h,
            last_mla_key_mask,
            &cx,
            &ffn,
            &layer,
        );
        return;
    }
    if let Some(pw) = lw.q4_ple {
        emit_q4_ple(g, lc, pw, lin);
    }
    if let (Some(engram), Some(ew)) = (c.dsv41_engram.as_ref(), lw.dsv41_engram) {
        let e = engram
            .engram_index(l)
            .expect("dsv41_engram layer index must match config");
        emit_dsv41_engram(g, lc, e, ew, lin);
    }
    let theta = c.layer_rope_theta(l); // gemma dual-rope (SWA 1e4 / full 1e6); uniform else
    let (layer, mask) = layer_attention(lc, l);
    // DeepSeek V4's, GLM5-Next's, and step35's per-layer SwiGLU clamps: `swiglu_clamp_exp[il]`
    // on the ROUTED experts and `swiglu_clamp_shexp[il]` on the shared/dense one. V4 / GLM5-Next
    // clamp pre-SiLU (`swiglu_clamp`) while step35 clamps post-SiLU (`swiglu_clamp_post`).
    let (clamp_exp, clamp_shexp) = if c.deepseek4 || c.glm5_next {
        (
            infr_core::graph::swiglu_clamp(c.swiglu_clamp_exp[l]),
            infr_core::graph::swiglu_clamp(c.swiglu_clamp_shexp[l]),
        )
    } else if c.step35 {
        (
            infr_core::graph::swiglu_clamp_post(c.swiglu_clamp_exp[l]),
            infr_core::graph::swiglu_clamp_post(c.swiglu_clamp_shexp[l]),
        )
    } else if c.is_hy_v4_core() {
        (
            c.swiglu_clamp_exp
                .get(l)
                .copied()
                .and_then(infr_core::graph::swiglu_clamp),
            None,
        )
    } else {
        (None, None)
    };
    // attn input norm. DeepSeek V4 reads the widened residual through its attention
    // hyper-connection wrap instead of reading `hidden` directly: the wrap collapses the
    // `hc_mult` streams into `hn`, and `attn_norm` then normalises that.
    let attn_in = if let Some(hcl) = &lw.hc {
        if c.deepseek41 {
            // Single-pass mHC: layer 0 collapses stream 0 directly; later layers collapse with
            // `hc_pre_prev` produced by the previous layer's FFN. `attn_mix` computes into
            // `(hc_pre, hc_post, hc_comb)` for this attention's post and the FFN's pre.
            if l == 0 {
                g.push(Op::CopyStrided {
                    src: hcr[0],
                    src_off: 0,
                    src_stride: lc.s.hc.hcw as u32,
                    dst: hn,
                    dst_off: 0,
                    dst_stride: ne as u32,
                    rows: batch as u32,
                    n: ne as u32,
                });
            } else {
                g.push(Op::HyperConnectPre {
                    x: hcr[0],
                    weights: lc.s.hc.hc_pre_prev,
                    dst: hn,
                    rows: batch as u32,
                    hc: c.hc_mult as u32,
                    n_embd: ne as u32,
                });
            }
            hc_compute_mix(g, lc, &hcl.attn, hcr[0], lc.s.hc.hc_pre);
        } else {
            hc_wrap_pre(g, lc, &hcl.attn, hcr[0], hn);
        }
        hn
    } else if let Some((attn_hc, _)) = lw.q4_hc {
        let ones = lc.hc_ones.expect("qwen4exp build always declares hc_ones");
        emit_q4_hc_mix(
            g, c, batch, ne, eps, ones, lc.s.hc, attn_hc, hcr[0], hn, true,
        );
        hn
    } else if c.attn_res_block_size > 0 {
        let res_bs = c.attn_res_block_size;
        let res_bank = lc.s.res_bank.expect("attn_res build declares res_bank");
        let res_cur = lc.s.res_cur.expect("attn_res build declares res_cur");
        let n_ckpt = l.div_ceil(res_bs);
        let mixed = if n_ckpt > 0 {
            let score_w = lw
                .attn_res_score
                .expect("attn_res layer has attn_res_score");
            g.push(Op::AttnRes {
                bank: res_bank,
                cur: hidden,
                score_w,
                dst: res_cur,
                rows: batch as u32,
                n_ckpt: n_ckpt as u32,
                n_embd: ne as u32,
                eps,
            });
            res_cur
        } else {
            hidden
        };
        if l.is_multiple_of(res_bs) {
            g.push(Op::Copy {
                src: hidden,
                src_off: 0,
                dst: res_bank,
                dst_off: ((l / res_bs) * batch * ne) as u32,
                n: (batch * ne) as u32,
            });
        }
        mixed
    } else if c.zonos3 {
        let res_bank = lc.s.res_bank.expect("zonos3 build declares res_bank");
        let res_cur = lc.s.res_cur.expect("zonos3 build declares res_cur");
        let attn_in = if l > 0 {
            let score_w = lw.attn_res_score.expect("zonos3 layer has attn_res_score");
            g.push(Op::AttnRes {
                bank: res_bank,
                cur: hidden,
                score_w,
                dst: res_cur,
                rows: batch as u32,
                n_ckpt: (2 * l) as u32,
                n_embd: ne as u32,
                eps,
            });
            res_cur
        } else {
            hidden
        };
        g.push(Op::Copy {
            src: hidden,
            src_off: 0,
            dst: res_bank,
            dst_off: ((2 * l) * batch * ne) as u32,
            n: (batch * ne) as u32,
        });
        attn_in
    } else {
        hidden
    };
    if let Some(an) = lw.attn_norm {
        if c.layer_norm {
            let bias = lw
                .attn_norm_b
                .or(lc.ln_zero)
                .expect("layer_norm build always declares attn_norm.bias or ln_zero");
            g.push(Op::LayerNorm {
                x: attn_in,
                weight: an,
                bias,
                dst: hn,
                rows: batch as u32,
                dim: ne as u32,
                eps: c.norm_eps,
            });
        } else {
            g.push(Op::RmsNorm {
                x: attn_in,
                weight: an,
                dst: hn,
                rows: batch as u32,
                dim: ne as u32,
                eps,
            });
        }
    }
    if c.sub_norm {
        g.push(Op::ActQuant {
            x: hn,
            dst: hn,
            rows: batch as u32,
            dim: ne as u32,
        });
    }
    // Prism `prism.hadamard`: a folded weight reads its input transformed. The mixer's
    // input projections share one transformed copy of `hn`; DeltaNet's alpha/beta, never
    // folded, read `hn` itself.
    let hfold = |site| c.hadamard.as_ref().is_some_and(|h| h.folded(l, site));
    let mixer_inp = if lw.attn_norm.is_some()
        || lw.hc.is_some()
        || lw.q4_hc.is_some()
        || c.attn_res_block_size > 0
        || c.zonos3
    {
        hn
    } else {
        attn_in
    };
    let mix_x = match hadamard {
        Some(h) if hfold(Site::MixerIn) => h.forward(g, mixer_inp, batch, ne),
        _ => mixer_inp,
    };
    let cx = MixerCtx {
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
        v_cache,
        comp,
        l,
        mix_x,
        theta,
        mask,
        hadamard,
        hfold: &hfold,
        lfm_scratch,
        qsa_tier: lc.qsa_tier,
        msa_tier: lc.msa_tier,
        hy_v4_flash_kpool: lc.hy_v4_flash_kpool,
        kpool_tier: lc.kpool_tier,
        head_gate,
        ln_zero: lc.ln_zero,
        attn_strided_ok: lc.attn_strided_ok,
        attn_bias_ok: lc.attn_bias_ok,
        weight_scales: lc.weight_scales,
    };
    let ffn = FfnCtx {
        lw,
        nff_l,
        act,
        hidden,
        gubuf,
        gbuf,
        ubuf,
        actbuf,
        d_out,
        router_tmp,
        router_ones: lc.router_ones,
        moe_in,
        moe_out,
        moe_latent,
        shexp_gate,
        tok_ids,
        route_ask,
        clamp_exp,
        clamp_shexp,
    };
    if c.nemotron_h {
        // Each `nemotron_h` / `nemotron_h_moe` block runs a single sublayer behind `attn_norm`.
        if matches!(lw.mixer, MixerW::None) {
            emit_ffn(g, &cx, &ffn, lin, route_h);
        } else {
            emit_mixer(
                g,
                lc,
                &cx,
                &layer,
                lw,
                lin,
                shared_kv_out,
                last_mla_key_mask,
            );
        }
        g.push(Op::Add {
            a: hidden,
            b: sub,
            dst: hidden,
            n: (batch * ne) as u32,
        });
        return;
    }
    if c.cohere2 {
        // Cohere2 / Cohere2-MoE: parallel attention + FFN sharing `hn = norm(hidden)`:
        // `hidden = ffn(hn) + hidden + attn(hn)` (`cohere2.cpp` / `cohere2moe.cpp`).
        emit_mixer(
            g,
            lc,
            &cx,
            &layer,
            lw,
            lin,
            shared_kv_out,
            last_mla_key_mask,
        );
        let par_attn = lc.s.par_attn.expect("cohere2 declares Scratch::par_attn");
        g.push(Op::Copy {
            src: sub,
            src_off: 0,
            dst: par_attn,
            dst_off: 0,
            n: (batch * ne) as u32,
        });
        emit_ffn(g, &cx, &ffn, lin, route_h);
        g.push(Op::Add {
            a: sub,
            b: hidden,
            dst: hidden,
            n: (batch * ne) as u32,
        });
        g.push(Op::Add {
            a: hidden,
            b: par_attn,
            dst: hidden,
            n: (batch * ne) as u32,
        });
        return;
    }
    if c.is_bert_encoder() {
        // Post-norm BERT encoder (`nomic-bert*`, `jina-bert-v2`, `jina-bert-v3`):
        // attention residual -> LayerNorm(attn_output_norm) [-> +inpL -> LayerNorm(attn_norm_2)]
        // -> FFN -> FFN residual -> LayerNorm(layer_output_norm).
        emit_mixer(
            g,
            lc,
            &cx,
            &layer,
            lw,
            lin,
            shared_kv_out,
            last_mla_key_mask,
        );
        if let (Some(n2), Some(n2b)) = (lw.post_attn_2, lw.post_attn_2_b) {
            // Keep `hidden` (`inpL`) intact so `attn_norm_2` can re-add the original layer input.
            g.push(Op::Add {
                a: hidden,
                b: sub,
                dst: sub,
                n: (batch * ne) as u32,
            });
            g.push(Op::LayerNorm {
                x: sub,
                weight: lw
                    .post_attn
                    .expect("encoder layer always declares attn_output_norm.weight"),
                bias: lw
                    .post_attn_b
                    .expect("encoder layer always declares attn_output_norm.bias"),
                dst: hn,
                rows: batch as u32,
                dim: ne as u32,
                eps: c.norm_eps,
            });
            g.push(Op::Add {
                a: hn,
                b: hidden,
                dst: hn,
                n: (batch * ne) as u32,
            });
            g.push(Op::LayerNorm {
                x: hn,
                weight: n2,
                bias: n2b,
                dst: hn,
                rows: batch as u32,
                dim: ne as u32,
                eps: c.norm_eps,
            });
        } else {
            g.push(Op::Add {
                a: hidden,
                b: sub,
                dst: hidden,
                n: (batch * ne) as u32,
            });
            g.push(Op::LayerNorm {
                x: hidden,
                weight: lw
                    .post_attn
                    .expect("encoder layer always declares attn_output_norm.weight"),
                bias: lw
                    .post_attn_b
                    .expect("encoder layer always declares attn_output_norm.bias"),
                dst: hn,
                rows: batch as u32,
                dim: ne as u32,
                eps: c.norm_eps,
            });
        }
        emit_ffn(g, &cx, &ffn, lin, route_h);
        g.push(Op::Add {
            a: hn,
            b: sub,
            dst: hidden,
            n: (batch * ne) as u32,
        });
        g.push(Op::LayerNorm {
            x: hidden,
            weight: lw
                .post_ffw
                .expect("encoder layer always declares layer_output_norm.weight"),
            bias: lw
                .post_ffw_b
                .expect("encoder layer always declares layer_output_norm.bias"),
            dst: hidden,
            rows: batch as u32,
            dim: ne as u32,
            eps: c.norm_eps,
        });
        return;
    }
    emit_mixer(
        g,
        lc,
        &cx,
        &layer,
        lw,
        lin,
        shared_kv_out,
        last_mla_key_mask,
    );
    emit_ffn_input(g, lc, l, lw);
    emit_ffn(g, &cx, &ffn, lin, route_h);
    // gemma4: scale the whole layer output by the per-layer scalar before the next layer.
    // DiffusionGemma denoise reads the DECODER scalar (`layer_output_scale`) instead of
    // the encoder one baked into `out_scale` for every other diffusion-gemma phase (the
    // causal prompt prefill) - see docs/models/diffusion-gemma.md.
    let layer_scale = if denoise {
        dec_out_scale[l]
    } else {
        out_scale[l]
    };
    // A per-layer input mix or a per-layer scalar sits between the post-FFN RmsNorm and the
    // next layer's norm, which blocks the shared `Add + RmsNorm` fusion. In that case fuse the
    // gemma `post_ffw` norm and the FFN residual `Add` into one `Op::RmsNormAdd` instead, and
    // let the last `RmsNormAdd` of the layer absorb `layer_scale` (otherwise the split
    // RmsNorm + Add is kept so the shared fusion still folds the Add into the next norm).
    let mixes_per_layer = per_layer_mix_active(lc, lw);
    let post_ffw_scale =
        (lw.post_ffw.is_some() && lw.hc.is_none() && (mixes_per_layer || layer_scale.is_some()))
            .then(|| {
                if mixes_per_layer {
                    1.0
                } else {
                    layer_scale.unwrap_or(1.0)
                }
            });
    emit_ffn_residual(g, lc, lw, post_ffw_scale);
    let mut remaining_scale = layer_scale;
    if post_ffw_scale.is_some() && !mixes_per_layer {
        remaining_scale = None;
    }
    let fold_per_layer = remaining_scale.filter(|_| mixes_per_layer);
    if emit_per_layer_mix(g, lc, l, lw, fold_per_layer.unwrap_or(1.0)) && fold_per_layer.is_some() {
        remaining_scale = None;
    }
    if let Some(s) = remaining_scale {
        g.push(Op::Scale {
            x: hidden,
            dst: hidden,
            s,
            n: (batch * ne) as u32,
        });
    }
}

/// Whether layer `l` of `lc` carries gemma4 E2B's per-layer input mix (all its weights present and
/// the prologue's `per_layer_inp` built).
fn per_layer_mix_active(lc: &LayerCtx<'_>, lw: &LayerW) -> bool {
    lw.pl_inp_gate.is_some()
        && lw.pl_proj.is_some()
        && lw.pl_post_norm.is_some()
        && lc.per_layer_inp.is_some()
}

/// What layer `l`'s attention is built with: its widths, rope and KV source, and its mask.
pub(super) fn layer_attention(lc: &LayerCtx<'_>, l: usize) -> (AttnLayer, AttnMask) {
    let LayerCtx {
        c,
        gemma4,
        start_pos,
        denoise,
        rope_freqs,
        qk_ones,
        ..
    } = *lc;
    // Per-layer dims (gemma4 SWA vs full; step35 per-layer head counts and partial RoPE).
    let nh = c.layer_n_head(l);
    let hd = c.layer_head_dim(l);
    let nkv = c.layer_n_kv(l);
    let kvrow = nkv * hd;
    let qrow = nh * hd;
    let rope_dim = c.layer_rope_dim(l);
    // EVERY deepseek4 layer is sliding-window (`set_swa_pattern(0)`) — never `Causal`.
    let swa = c.is_swa_layer(l);
    // NoPE layers (llama4 iRoPE's global layers, smollm3's) skip rope entirely; llama4's
    // rope (local) layers apply a weightless per-head L2-norm to Q/K AFTER rope
    // (`Llama4TextL2Norm`). `l2norm` is the ones-vector handle on llama4 rope layers,
    // `None` on NoPE layers and every other model.
    let nope = c.is_nope_layer(l);
    let l2norm = if nope { None } else { qk_ones };
    // DiffusionGemma canvas denoise (docs/models/diffusion-gemma.md): every canvas query attends
    // the SAME fixed bidirectional range `[lo, kv_len)` — `lo = 0` on full-attention
    // layers (every prompt + canvas key visible), `lo = max(0, P-(n_swa-1))` on SWA
    // layers (only the last `n_swa-1` prompt positions, but every canvas key — canvas
    // keys live in `[P, kv_len)` ⊆ `[lo, kv_len)` on both layer types since `lo <= P`).
    // `start_pos` IS `P` here (the denoise batch starts right after the cached prompt).
    let mask = if denoise {
        let lo = if swa {
            start_pos.saturating_sub(c.swa_window.saturating_sub(1))
        } else {
            0
        };
        AttnMask::Canvas { lo }
    } else if c.non_causal && swa {
        if c.dflash {
            AttnMask::BidirectionalLeftWindow(c.swa_window)
        } else {
            AttnMask::BidirectionalSwa(c.swa_window)
        }
    } else if c.non_causal {
        if c.jina_bert_v2 {
            AttnMask::BidirectionalAlibi {
                max_bias_bits: c.max_alibi_bias.to_bits(),
            }
        } else if c.modern_bert && swa {
            AttnMask::BidirectionalSwa(c.swa_window)
        } else {
            AttnMask::Canvas { lo: 0 }
        }
    } else if swa {
        AttnMask::SlidingWindow(c.swa_window)
    } else {
        AttnMask::Causal
    };
    #[cfg(feature = "mutations")]
    let mask = crate::mutation::attention_mask(c, mask);
    // gemma4: attn scale 1.0 (QK-norm controls magnitude); Granite uses `attention.scale` when
    // non-zero; everyone else 1/√hd. A YaRN file's rope magnitude reaches the score as
    // `yarn_score_gain_for` (1 without YaRN, and on a NoPE layer, which ropes nothing).
    let scale = if gemma4 || c.gemma3n {
        1.0
    } else if c.attention_scale != 0.0 {
        c.attention_scale * c.yarn_score_gain_for(l)
    } else {
        1.0 / (hd as f32).sqrt() * c.yarn_score_gain_for(l)
    };
    // gemma4 proportional-RoPE, LFM3's `rope_freqs` and step35's `rope_freqs` apply only on
    // full-attention layers (each loader sets `factors = nullptr` on SWA layers); llama's,
    // llama4's and mistral3's factors apply on every layer that ropes (a NoPE layer emits no rope
    // at all). `rope_freqs` is `None` for every other arch (see `session_stable`).
    // gemma3's `linear` divisor is the same kind of per-layer input: global layers only.
    let layer_ff = if ((gemma4 || c.gemma4_assistant || c.lfm3 || c.step35) && swa)
        || (c.linear_rope_divisors().is_some() && !c.layer_linear_rope(l))
    {
        None
    } else {
        rope_freqs
    };
    // gemma4 E2B KV-layer sharing: shared layers compute Q only and attend to an earlier
    // layer's cache. `own_kv`/`kv_src` are `true`/`l` for every layer of a non-sharing model.
    let layer = AttnLayer {
        qrow,
        kvrow,
        hd,
        nkv,
        own_kv: c.has_own_kv(l),
        kv_src: c.kv_src_layer(l),
        nope,
        rope_dim,
        layer_ff,
        l2norm,
        scale,
    };
    (layer, mask)
}

/// Between the mixer and the FFN: add the mixer's output to the residual stream (for
/// DeepSeek V4 the hyper-connection POST and the FFN's own wrap) and leave the FFN's normed
/// input in `hn`.
fn emit_ffn_input(g: &mut Graph, lc: &LayerCtx<'_>, l: usize, lw: &LayerW) {
    let LayerCtx {
        c,
        ne,
        batch,
        eps,
        hidden,
        ..
    } = *lc;
    let Scratch { hn, sub, .. } = *lc.s;
    let HcScratch {
        hcr,
        hc_post,
        hc_comb,
        hc_inject,
        ..
    } = lc.s.hc;
    // DeepSeek V4: `x = x + f(x)` is replaced by the hyper-connection POST, which writes
    // the sublayer output back across ALL `hc_mult` streams while mixing them among
    // themselves. It cannot run in place — every output element reads every `src` stream of
    // `residual` — so the widened stream ping-pongs `hcr[0] -> hcr[1]` here and
    // `hcr[1] -> hcr[0]` at the FFN tail (`emit_ffn_residual`), returning to `hcr[0]` at
    // each layer boundary. The FFN's own wrap then collapses the NEW stream into `hn`.
    if let Some(hcl) = &lw.hc {
        if c.is_hy_v4_core() {
            g.push(Op::HyperConnectPostIndep {
                x: sub,
                residual: hcr[0],
                post: hc_post,
                dst: hcr[1],
                rows: batch as u32,
                hc: c.hc_mult as u32,
                n_embd: ne as u32,
            });
        } else {
            g.push(Op::HyperConnectPost {
                x: sub,
                residual: hcr[0],
                post: hc_post,
                comb: hc_comb,
                dst: hcr[1],
                rows: batch as u32,
                hc: c.hc_mult as u32,
                n_embd: ne as u32,
            });
        }
        if c.deepseek41 {
            // Single-pass mHC: collapse FFN input using attention's `hc_pre`, then compute FFN's
            // own mix into `hc_pre_prev` for the next layer (or head).
            g.push(Op::HyperConnectPre {
                x: hcr[1],
                weights: lc.s.hc.hc_pre,
                dst: hn,
                rows: batch as u32,
                hc: c.hc_mult as u32,
                n_embd: ne as u32,
            });
            hc_compute_mix(g, lc, &hcl.ffn, hcr[1], lc.s.hc.hc_pre_prev);
        } else {
            hc_wrap_pre(g, lc, &hcl.ffn, hcr[1], hn);
        }
        let fn_w = lw.ffn_norm.expect("HC layer always has ffn_norm");
        g.push(Op::RmsNorm {
            x: hn,
            weight: fn_w,
            dst: hn,
            rows: batch as u32,
            dim: ne as u32,
            eps,
        });
    } else if let Some((_, ffn_hc)) = lw.q4_hc {
        g.push(Op::HyperConnectPostGated {
            x: sub,
            residual: hcr[0],
            inject: hc_inject,
            dst: hcr[1],
            rows: batch as u32,
            hc: c.hc_mult as u32,
            n_embd: ne as u32,
        });
        let ones = lc.hc_ones.expect("qwen4exp build always declares hc_ones");
        emit_q4_hc_mix(
            g, c, batch, ne, eps, ones, lc.s.hc, ffn_hc, hcr[1], hn, true,
        );
    } else if c.attn_res_block_size > 0 {
        let res_bs = c.attn_res_block_size;
        let res_bank = lc.s.res_bank.expect("attn_res build declares res_bank");
        let res_cur = lc.s.res_cur.expect("attn_res build declares res_cur");
        if l.is_multiple_of(res_bs) {
            g.push(Op::Copy {
                src: sub,
                src_off: 0,
                dst: hidden,
                dst_off: 0,
                n: (batch * ne) as u32,
            });
        } else {
            g.push(Op::Add {
                a: hidden,
                b: sub,
                dst: hidden,
                n: (batch * ne) as u32,
            });
        }
        let ffn_ckpt = l / res_bs + 1;
        let score_w = lw.ffn_res_score.expect("attn_res layer has ffn_res_score");
        g.push(Op::AttnRes {
            bank: res_bank,
            cur: hidden,
            score_w,
            dst: res_cur,
            rows: batch as u32,
            n_ckpt: ffn_ckpt as u32,
            n_embd: ne as u32,
            eps,
        });
        let fn_w = lw.ffn_norm.expect("attn_res layer always has ffn_norm");
        g.push(Op::RmsNorm {
            x: res_cur,
            weight: fn_w,
            dst: hn,
            rows: batch as u32,
            dim: ne as u32,
            eps,
        });
    } else if c.zonos3 {
        let res_bank = lc.s.res_bank.expect("zonos3 build declares res_bank");
        let res_cur = lc.s.res_cur.expect("zonos3 build declares res_cur");
        let score_w = lw.ffn_res_score.expect("zonos3 layer has ffn_res_score");
        g.push(Op::AttnRes {
            bank: res_bank,
            cur: sub,
            score_w,
            dst: res_cur,
            rows: batch as u32,
            n_ckpt: (2 * l + 1) as u32,
            n_embd: ne as u32,
            eps,
        });
        g.push(Op::Copy {
            src: sub,
            src_off: 0,
            dst: res_bank,
            dst_off: ((2 * l + 1) * batch * ne) as u32,
            n: (batch * ne) as u32,
        });
        let fn_w = lw.ffn_norm.expect("zonos3 layer always has ffn_norm");
        g.push(Op::RmsNorm {
            x: res_cur,
            weight: fn_w,
            dst: hn,
            rows: batch as u32,
            dim: ne as u32,
            eps,
        });
    } else {
        #[cfg(feature = "mutations")]
        let keep_residual = crate::mutation::keeps_attn_residual(c, l);
        #[cfg(not(feature = "mutations"))]
        let keep_residual = true;
        if keep_residual {
            if c.residual_scale != 0.0 {
                g.push(Op::Scale {
                    x: sub,
                    dst: sub,
                    s: c.residual_scale,
                    n: (batch * ne) as u32,
                });
            }
            g.push(Op::Add {
                a: hidden,
                b: sub,
                dst: hidden,
                n: (batch * ne) as u32,
            });
        }
        // ffn
        let fn_w = lw.ffn_norm.expect("non-qwen4exp layer always has ffn_norm");
        if c.layer_norm {
            let bias = lw
                .ffn_norm_b
                .or(lc.ln_zero)
                .expect("layer_norm build always declares ffn_norm.bias or ln_zero");
            g.push(Op::LayerNorm {
                x: hidden,
                weight: fn_w,
                bias,
                dst: hn,
                rows: batch as u32,
                dim: ne as u32,
                eps: c.norm_eps,
            });
        } else {
            g.push(Op::RmsNorm {
                x: hidden,
                weight: fn_w,
                dst: hn,
                rows: batch as u32,
                dim: ne as u32,
                eps,
            });
        }
    }
    if c.sub_norm {
        g.push(Op::ActQuant {
            x: hn,
            dst: hn,
            rows: batch as u32,
            dim: ne as u32,
        });
    }
}

/// After the FFN: gemma's post-FFN norm and the second residual add (for DeepSeek V4 the POST
/// that closes the FFN's wrap).
fn emit_ffn_residual(g: &mut Graph, lc: &LayerCtx<'_>, lw: &LayerW, post_ffw_scale: Option<f32>) {
    let LayerCtx {
        c,
        ne,
        batch,
        eps,
        hidden,
        ..
    } = *lc;
    let sub = lc.s.sub;
    let HcScratch {
        hcr,
        hc_post,
        hc_comb,
        hc_inject,
        ..
    } = lc.s.hc;
    if let Some(pf) = lw.post_ffw {
        if let Some(scale) = post_ffw_scale {
            // fused post_ffw norm + FFN residual Add: hidden = (hidden + rmsnorm(sub) * pf) * scale
            g.push(Op::RmsNormAdd {
                x: sub,
                weight: pf,
                dst: hidden,
                rows: batch as u32,
                dim: ne as u32,
                eps,
                scale,
            });
            return;
        }
        g.push(Op::RmsNorm {
            x: sub,
            weight: pf,
            dst: sub,
            rows: batch as u32,
            dim: ne as u32,
            eps,
        });
    }
    if lw.hc.is_some() {
        // Close the FFN wrap, ping-ponging back to `hcr[0]` — the stream the NEXT layer's
        // attention wrap (and, after the last layer, the model head) reads.
        if c.is_hy_v4_core() {
            g.push(Op::HyperConnectPostIndep {
                x: sub,
                residual: hcr[1],
                post: hc_post,
                dst: hcr[0],
                rows: batch as u32,
                hc: c.hc_mult as u32,
                n_embd: ne as u32,
            });
        } else {
            g.push(Op::HyperConnectPost {
                x: sub,
                residual: hcr[1],
                post: hc_post,
                comb: hc_comb,
                dst: hcr[0],
                rows: batch as u32,
                hc: c.hc_mult as u32,
                n_embd: ne as u32,
            });
        }
    } else if lw.q4_hc.is_some() {
        g.push(Op::HyperConnectPostGated {
            x: sub,
            residual: hcr[1],
            inject: hc_inject,
            dst: hcr[0],
            rows: batch as u32,
            hc: c.hc_mult as u32,
            n_embd: ne as u32,
        });
    } else if c.zonos3 {
        g.push(Op::Copy {
            src: sub,
            src_off: 0,
            dst: hidden,
            dst_off: 0,
            n: (batch * ne) as u32,
        });
    } else {
        if c.residual_scale != 0.0 {
            g.push(Op::Scale {
                x: sub,
                dst: sub,
                s: c.residual_scale,
                n: (batch * ne) as u32,
            });
        }
        g.push(Op::Add {
            a: hidden,
            b: sub,
            dst: hidden,
            n: (batch * ne) as u32,
        });
    }
}

/// gemma4 E2B per-layer input embedding (gemma3n): mix layer `l`'s input vector into `hidden`
/// after the FFN residual. `g = gelu(inp_gate·hidden) * inp_per_layer[l]`,
/// `p = post_norm(proj·g)`, `hidden += p`.
fn emit_per_layer_mix(g: &mut Graph, lc: &LayerCtx<'_>, l: usize, lw: &LayerW, scale: f32) -> bool {
    let LayerCtx {
        c,
        ne,
        npl,
        batch,
        eps,
        hidden,
        per_layer_inp,
        ..
    } = *lc;
    let Scratch { plg, plp, .. } = *lc.s;
    if let (Some(gate_w), Some(proj_w), Some(post_norm), Some(ipl)) =
        (lw.pl_inp_gate, lw.pl_proj, lw.pl_post_norm, per_layer_inp)
    {
        g.push(Op::Linear {
            x: hidden,
            weight: gate_w,
            dst: plg,
            m: batch as u32,
            in_f: ne as u32,
            out_f: npl as u32,
            w_off: 0,
        });
        // gelu(plg) * ipl[r, l*npl .. l*npl+npl] — read the layer-l slice directly from
        // the [batch, n_layer*npl] buffer via per-row stride, without a CopyStrided dispatch.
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
        // fused RMSNorm + Add: hidden = (hidden + rmsnorm(plp, post_norm)) * scale
        g.push(Op::RmsNormAdd {
            x: plp,
            weight: post_norm,
            dst: hidden,
            rows: batch as u32,
            dim: ne as u32,
            eps,
            scale,
        });
        return true;
    }
    false
}

/// The layer's mixer by kind, into `sub`, and gemma's post-attention norm on it.
#[expect(
    clippy::too_many_arguments,
    reason = "mixer emit threads graph, layer/mixer contexts, attention geometry, weights, linear helper, shared-KV handles, and MLA mask"
)]
pub(super) fn emit_mixer(
    g: &mut Graph,
    lc: &LayerCtx<'_>,
    cx: &MixerCtx<'_>,
    layer: &AttnLayer,
    lw: &LayerW,
    lin: &Lin<'_>,
    shared_kv_out: &mut Vec<SharedKvHandle>,
    last_mla_key_mask: &mut Option<TensorId>,
) {
    let LayerCtx {
        ne,
        fuse_qkv,
        has_disk_wqkv,
        delta_strided_ok,
        fuse_gated_rmsnorm,
        batch,
        eps,
        comp,
        dsv4_tiers,
        dsv41_tiers,
        q_positions,
        v_ones,
        mla_q_gain,
        ix_q_gain,
        ..
    } = *lc;
    let Scratch {
        k,
        v,
        k16,
        mla_q,
        mla_q_pad,
        mla_k16,
        mla_kv_cmpr,
        mla_rope,
        d4,
        ix,
        qkvbuf,
        sub,
        qg,
        dn,
        m2,
        ..
    } = *lc.s;
    if let MixerW::DeltaNet(dw) = &lw.mixer {
        emit_deltanet(g, cx, &dn, dw, delta_strided_ok, fuse_gated_rmsnorm);
    } else if let MixerW::Kda(kw) = &lw.mixer {
        emit_kda(g, cx, &dn, kw, delta_strided_ok);
    } else if let MixerW::Mamba2(mw) = &lw.mixer {
        let scratch = m2.expect("Mamba2 layer declares Mamba2Scratch");
        emit_mamba2(g, cx, &scratch, mw, cx.k_cache[cx.l], cx.v_cache[cx.l], sub);
    } else if let MixerW::AttnMamba2(aw, mw) = &lw.mixer {
        let layer_v_ones = if cx.c.dflash && aw.wv.is_some() {
            None
        } else {
            v_ones
        };
        let scratch = AttnScratch {
            qkvbuf,
            k,
            v,
            qg,
            k16,
            v_ones: layer_v_ones,
            q_positions,
            fuse_qkv: fuse_qkv || has_disk_wqkv[cx.l],
        };
        emit_attention(
            g,
            cx,
            &scratch,
            layer,
            lw,
            aw,
            lin,
            lc.shared_kv_tap.contains(&cx.l),
            shared_kv_out,
        );
        let m2_scratch = m2.expect("Mamba2 layer declares Mamba2Scratch");
        let m2_out = m2_scratch
            .out
            .expect("AttnMamba2 layer declares Mamba2Scratch::out");
        emit_mamba2(g, cx, &m2_scratch, mw, comp[cx.l][0], comp[cx.l][1], m2_out);
        g.push(Op::Add {
            a: sub,
            b: m2_out,
            dst: sub,
            n: (batch * ne) as u32,
        });
    } else if let MixerW::ShortConv(sw) = &lw.mixer {
        emit_shortconv(g, cx, sw);
    } else if let MixerW::Dsv4(mw) = &lw.mixer {
        emit_dsv4(g, cx, &d4, mw, dsv4_tiers, comp);
    } else if let MixerW::Dsv41(mw) = &lw.mixer {
        emit_dsv41(g, cx, &d4, mw, dsv41_tiers, comp);
    } else if let MixerW::Mla(mw) = &lw.mixer {
        let scratch = MlaScratch {
            mla_q,
            mla_q_pad,
            mla_k16,
            mla_kv_cmpr,
            mla_rope,
            ix,
            mla_q_gain,
            ix_q_gain,
        };
        emit_mla(g, cx, &scratch, mw, lin, last_mla_key_mask);
    } else {
        let MixerW::Attn(aw) = &lw.mixer else {
            unreachable!("every other mixer is handled above")
        };
        let layer_v_ones = if cx.c.dflash && aw.wv.is_some() {
            None
        } else {
            v_ones
        };
        let scratch = AttnScratch {
            qkvbuf,
            k,
            v,
            qg,
            k16,
            v_ones: layer_v_ones,
            q_positions,
            fuse_qkv: fuse_qkv || has_disk_wqkv[cx.l],
        };
        emit_attention(
            g,
            cx,
            &scratch,
            layer,
            lw,
            aw,
            lin,
            lc.shared_kv_tap.contains(&cx.l),
            shared_kv_out,
        );
    } // else (MixerW::Attn) — matches the `if let MixerW::DeltaNet` above
    // gemma sandwich: post-attention norm on the sublayer output BEFORE the residual add.
    // Post-norm BERT encoders (`nomic-bert`) store `attn_output_norm.weight` in `lw.post_attn`
    // and apply `Op::LayerNorm` AFTER the residual add instead.
    if let Some(pa) = lw.post_attn
        && !cx.c.is_bert_encoder()
    {
        g.push(Op::RmsNorm {
            x: sub,
            weight: pa,
            dst: sub,
            rows: batch as u32,
            dim: ne as u32,
            eps,
        });
    }
}
