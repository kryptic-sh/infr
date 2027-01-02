//! A layer's FFN emit (`FfnW`): the dense gate/up/down, the routed expert bank with its shared
//! expert, and DiffusionGemma's dense-plus-experts block.
use super::MixerCtx;
use super::attention::Lin;
use crate::hadamard::Site;
use crate::seam::routing::{RouteAsk, RouteHandles, emit_route};
use crate::seam::weights::{FfnW, LayerW, MoeSharedW};
use infr_core::graph::{Activation, Graph, Op, SwigluClamp};
use infr_core::tensor::{DType, TensorDesc, TensorId};

/// What one layer's FFN reads beyond [`MixerCtx`]: its weights and widths, the scratch tensors
/// and, for the experts, the token ids and the routing tap.
#[derive(Clone, Copy)]
pub(super) struct FfnCtx<'a> {
    pub(super) lw: &'a LayerW,
    pub(super) nff_l: usize,
    pub(super) act: Activation,
    pub(super) hidden: TensorId,
    pub(super) gubuf: TensorId,
    pub(super) gbuf: TensorId,
    pub(super) ubuf: TensorId,
    pub(super) actbuf: TensorId,
    pub(super) d_out: TensorId,
    pub(super) router_tmp: TensorId,
    pub(super) router_ones: Option<TensorId>,
    pub(super) moe_in: TensorId,
    pub(super) moe_out: TensorId,
    pub(super) moe_latent: Option<TensorId>,
    pub(super) shexp_gate: TensorId,
    pub(super) tok_ids: Option<TensorId>,
    pub(super) route_ask: Option<RouteAsk>,
    pub(super) clamp_exp: Option<SwigluClamp>,
    pub(super) clamp_shexp: Option<SwigluClamp>,
}

/// Emit a layer's FFN from the normed `hn` into `sub`.
pub(super) fn emit_ffn(
    g: &mut Graph,
    cx: &MixerCtx<'_>,
    f: &FfnCtx<'_>,
    lin: &Lin<'_>,
    route_h: &mut Vec<RouteHandles>,
) {
    let MixerCtx {
        batch,
        ne,
        hn,
        hadamard,
        hfold,
        ..
    } = *cx;
    // Prism `prism.hadamard`: the FFN's folded projections read their inputs transformed.
    let ffn_x = match hadamard {
        Some(h) if hfold(Site::FfnIn) => h.forward(g, hn, batch, ne),
        _ => hn,
    };
    match f.lw.ffn {
        FfnW::None => {}
        FfnW::DenseFused { .. }
        | FfnW::Dense { .. }
        | FfnW::DenseReluSquared { .. }
        | FfnW::DenseXielu { .. }
        | FfnW::DenseGelu { .. } => emit_dense(g, cx, f, ffn_x, lin),
        FfnW::Moe { .. } => emit_moe(g, cx, f, lin, route_h),
        FfnW::DiffusionMoe { .. } => emit_diffusion_moe(g, cx, f, route_h),
    }
}

/// The dense gate/up/down FFN, gate and up fused into one projection or apart.
fn emit_dense(g: &mut Graph, cx: &MixerCtx<'_>, f: &FfnCtx<'_>, ffn_x: TensorId, lin: &Lin<'_>) {
    let MixerCtx {
        c,
        batch,
        ne,
        eps,
        sub,
        hadamard,
        hfold,
        ..
    } = *cx;
    let FfnCtx {
        lw,
        nff_l,
        act,
        gubuf,
        gbuf,
        ubuf,
        actbuf,
        clamp_shexp,
        ..
    } = *f;
    let down_x = |g: &mut Graph| match hadamard {
        Some(h) if hfold(Site::FfnDown) => h.forward(g, actbuf, batch, nff_l),
        _ => actbuf,
    };
    match lw.ffn {
        FfnW::DenseFused {
            wgu,
            wdown,
            gu_b,
            down_b,
        } => {
            g.push(Op::Linear {
                x: ffn_x,
                weight: wgu,
                dst: gubuf,
                m: batch as u32,
                in_f: ne as u32,
                out_f: (2 * nff_l) as u32,
                w_off: 0,
            });
            if let Some(bias) = gu_b {
                g.push(Op::AddBias {
                    x: gubuf,
                    bias,
                    dst: gubuf,
                    rows: batch as u32,
                    n: (2 * nff_l) as u32,
                });
            }
            g.push(Op::GatedActFused {
                gu: gubuf,
                dst: actbuf,
                rows: batch as u32,
                nff: nff_l as u32,
                act,
                swiglu_clamp: clamp_shexp,
            });
            // bitnet SubLN: RMSNorm the FFN intermediate (`actbuf`, width `nff_l`) BEFORE
            // the down projection — matches llama.cpp `build_bitnet`'s `ffn_sub_norm`.
            if let Some(fsn) = lw.ffn_sub_norm {
                g.push(Op::RmsNorm {
                    x: actbuf,
                    weight: fsn,
                    dst: actbuf,
                    rows: batch as u32,
                    dim: nff_l as u32,
                    eps,
                });
            }
            if c.sub_norm {
                g.push(Op::ActQuant {
                    x: actbuf,
                    dst: actbuf,
                    rows: batch as u32,
                    dim: nff_l as u32,
                });
            }
            let down_in = down_x(g);
            g.push(Op::Linear {
                x: down_in,
                weight: wdown,
                dst: sub,
                m: batch as u32,
                in_f: nff_l as u32,
                out_f: ne as u32,
                w_off: 0,
            });
            if let Some(bias) = down_b {
                g.push(Op::AddBias {
                    x: sub,
                    bias,
                    dst: sub,
                    rows: batch as u32,
                    n: ne as u32,
                });
            }
        }
        FfnW::Dense {
            wgate,
            wup,
            wdown,
            gate_b,
            up_b,
            down_b,
        } => {
            debug_assert_ne!(
                gbuf, ubuf,
                "separate gate and up would overwrite each other"
            );
            lin(g, ffn_x, wgate, gbuf, batch, ne, nff_l);
            if let Some(bias) = gate_b {
                g.push(Op::AddBias {
                    x: gbuf,
                    bias,
                    dst: gbuf,
                    rows: batch as u32,
                    n: nff_l as u32,
                });
            }
            if c.gemma3n && cx.l < c.n_layer_sparsity {
                g.push(Op::GaussianTopk {
                    x: gbuf,
                    dst: gbuf,
                    rows: batch as u32,
                    dim: nff_l as u32,
                    std_mul: c.sparsity_std_mul,
                });
            }
            lin(g, ffn_x, wup, ubuf, batch, ne, nff_l);
            if let Some(bias) = up_b {
                g.push(Op::AddBias {
                    x: ubuf,
                    bias,
                    dst: ubuf,
                    rows: batch as u32,
                    n: nff_l as u32,
                });
            }
            g.push(Op::GatedAct {
                gate: gbuf,
                up: ubuf,
                dst: actbuf,
                rows: batch as u32,
                nff: nff_l as u32,
                act,
                up_off: 0,
                up_stride: 0,
                gate_stride: 0,
                gate_block_width: 0,
                swiglu_clamp: clamp_shexp,
            });
            // bitnet SubLN: RMSNorm the FFN intermediate BEFORE the down projection (see the
            // `FfnW::DenseFused` arm above; same `ffn_sub_norm` from llama.cpp `build_bitnet`).
            if let Some(fsn) = lw.ffn_sub_norm {
                g.push(Op::RmsNorm {
                    x: actbuf,
                    weight: fsn,
                    dst: actbuf,
                    rows: batch as u32,
                    dim: nff_l as u32,
                    eps,
                });
            }
            if c.sub_norm {
                g.push(Op::ActQuant {
                    x: actbuf,
                    dst: actbuf,
                    rows: batch as u32,
                    dim: nff_l as u32,
                });
            }
            let down_in = down_x(g);
            lin(g, down_in, wdown, sub, batch, nff_l, ne);
            if let Some(bias) = down_b {
                g.push(Op::AddBias {
                    x: sub,
                    bias,
                    dst: sub,
                    rows: batch as u32,
                    n: ne as u32,
                });
            }
        }
        FfnW::DenseReluSquared {
            wup,
            wdown,
            up_b,
            down_b,
        } => {
            lin(g, ffn_x, wup, ubuf, batch, ne, nff_l);
            if let Some(bias) = up_b {
                g.push(Op::AddBias {
                    x: ubuf,
                    bias,
                    dst: ubuf,
                    rows: batch as u32,
                    n: nff_l as u32,
                });
            }
            g.push(Op::ReluSquared {
                x: ubuf,
                dst: actbuf,
                n: (batch * nff_l) as u32,
            });
            lin(g, actbuf, wdown, sub, batch, nff_l, ne);
            if let Some(bias) = down_b {
                g.push(Op::AddBias {
                    x: sub,
                    bias,
                    dst: sub,
                    rows: batch as u32,
                    n: ne as u32,
                });
            }
        }
        FfnW::DenseXielu { wup, wdown } => {
            let (alpha_n, alpha_p, beta, xielu_eps) = cx.c.xielu_params(cx.l);
            lin(g, ffn_x, wup, ubuf, batch, ne, nff_l);
            g.push(Op::Xielu {
                x: ubuf,
                dst: actbuf,
                n: (batch * nff_l) as u32,
                alpha_n,
                alpha_p,
                beta,
                eps: xielu_eps,
            });
            lin(g, actbuf, wdown, sub, batch, nff_l, ne);
        }
        FfnW::DenseGelu {
            wup,
            wdown,
            up_b,
            down_b,
        } => {
            lin(g, ffn_x, wup, ubuf, batch, ne, nff_l);
            if let Some(bias) = up_b {
                g.push(Op::AddBias {
                    x: ubuf,
                    bias,
                    dst: ubuf,
                    rows: batch as u32,
                    n: nff_l as u32,
                });
            }
            g.push(Op::Gelu {
                x: ubuf,
                dst: actbuf,
                n: (batch * nff_l) as u32,
            });
            lin(g, actbuf, wdown, sub, batch, nff_l, ne);
            if let Some(bias) = down_b {
                g.push(Op::AddBias {
                    x: sub,
                    bias,
                    dst: sub,
                    rows: batch as u32,
                    n: ne as u32,
                });
            }
        }
        _ => unreachable!("the other FFNs have their own emit"),
    }
}

/// The routed expert bank and, where the layer has one, its shared expert.
fn emit_moe(
    g: &mut Graph,
    cx: &MixerCtx<'_>,
    f: &FfnCtx<'_>,
    lin: &Lin<'_>,
    route_h: &mut Vec<RouteHandles>,
) {
    let MixerCtx {
        c,
        batch,
        ne,
        eps,
        hn,
        sub,
        l,
        ..
    } = *cx;
    let FfnCtx {
        lw,
        act,
        gbuf,
        ubuf,
        actbuf,
        d_out,
        moe_in,
        moe_out,
        moe_latent,
        shexp_gate,
        tok_ids,
        route_ask,
        clamp_exp,
        clamp_shexp,
        ..
    } = *f;
    let FfnW::Moe {
        router,
        gate_exps,
        up_exps,
        fused_gate_up,
        ungated,
        down_exps,
        in_scale,
        down_scale,
        latent_down,
        latent_norm,
        latent_up,
        exp_probs_b,
        tid2eid,
        shexp,
        bias,
    } = lw.ffn
    else {
        unreachable!("the other FFNs have their own emit")
    };
    let mc = c.moe.expect("moe layer without MoeConfig");
    let moe_ne = c.moe_n_embd();
    // With a shared expert or latent up-projection, the routed branch lands in `moe_out`
    // rather than writing `sub` directly.
    let moe_dst = if shexp.is_some() || latent_up.is_some() {
        moe_out
    } else {
        sub
    };
    // DeepSeek V4 hash routing: this layer's experts are the token's row of
    // `ffn_gate_tid2eid`, not the router's top-k. `Op::GatherI32` reads that row
    // out of the I32 table by TOKEN ID — llama.cpp's
    // `ggml_get_rows(layer.ffn_gate_tid2eid, inp_tokens)` — into the
    // `[batch, n_used]` selection `Op::MoeFfn::expert_ids` consumes. `exp_probs_b`
    // is `None` on such a layer by construction (the file carries one tensor or the
    // other), which is also what the op requires: a bias only ranks a selection
    // nothing is ranking here.
    let expert_ids = tid2eid.map(|table| {
        let ids = tok_ids.expect("a hash-routed layer declares the token-id input (hash_gather)");
        let sel = g.internal(TensorDesc::new(vec![batch, mc.n_used], DType::I32));
        g.push(Op::GatherI32 {
            ids,
            table,
            dst: sel,
            rows: batch as u32,
            ne: mc.n_used as u32,
        });
        sel
    });
    let router_x = if c.zonos3 {
        let ones = f
            .router_ones
            .expect("zonos3 MoE build always declares router_ones");
        g.push(Op::RmsNorm {
            x: hn,
            weight: ones,
            dst: f.router_tmp,
            rows: batch as u32,
            dim: ne as u32,
            eps: cx.eps,
        });
        f.router_tmp
    } else {
        hn
    };
    let router_x = if let Some(&s) = cx.weight_scales.get(&router) {
        g.push(Op::Scale {
            x: router_x,
            dst: f.router_tmp,
            s,
            n: (batch * ne) as u32,
        });
        f.router_tmp
    } else {
        router_x
    };
    // The teacher-forced harness (`RouteTap`): read the router's own selection
    // back and, on a forced run, take the reference's in its place. A selection
    // that is supplied leaves the bias and the groups nothing to rank, which is
    // also what the op requires then.
    let forced = match (route_ask, expert_ids) {
        (Some(ask), None) => emit_route(
            g,
            ask,
            route_h,
            l,
            batch,
            ne,
            &mc,
            router_x,
            router,
            exp_probs_b,
            bias.map(|b| b.router),
        ),
        _ => None,
    };
    let (expert_ids, exp_probs_b, groups) = match forced {
        Some(ids) => (Some(ids), None, (0, 0)),
        None => (
            expert_ids,
            exp_probs_b,
            (mc.n_expert_groups, mc.n_expert_groups_used),
        ),
    };
    let moe_in_x = if let Some(ld) = latent_down {
        let lat = moe_latent.expect("latent MoE declares moe_latent scratch");
        lin(g, hn, ld, lat, batch, ne, moe_ne);
        lat
    } else {
        hn
    };
    g.push(Op::MoeFfn {
        x: moe_in_x,
        router_x,
        router,
        gate_exps,
        up_exps,
        down_exps,
        in_scale,
        down_scale,
        fused_gate_up,
        ungated,
        router_ne: if latent_down.is_some() { ne as u32 } else { 0 },
        dst: moe_dst,
        ne: moe_ne as u32,
        n_expert: mc.n_expert as u32,
        n_used: mc.n_used as u32,
        n_ff_exp: mc.n_ff_exp as u32,
        scale: mc.scale,
        act, // qwen3moe/qwen35moe/llama4: SwiGLU (act == Silu); nemotron_h_moe: ReluSquared
        gating: mc.gating,
        norm_w: mc.norm_w,
        weight_before: mc.weight_before,
        ep_band: None, // set per-rank by ExpertParallelBackend's lowering
        exp_probs_b,
        // Unlike `exp_probs_b`, kept on a forced selection too: it moves the weights, not only
        // the choice.
        router_b: bias.map(|b| b.router),
        gate_exps_b: bias.map(|b| b.gate),
        up_exps_b: bias.map(|b| b.up),
        down_exps_b: bias.map(|b| b.down),
        n_expert_groups: groups.0,
        n_expert_groups_used: groups.1,
        swiglu_clamp: clamp_exp,
        // `Some` on a DeepSeek V4 hash-routed layer (see the gather above) and on
        // a teacher-forced run's supplied selection; `None` everywhere else, which
        // is the router's own top-k.
        expert_ids,
    });
    if let Some(ln) = latent_norm {
        g.push(Op::RmsNorm {
            x: moe_dst,
            weight: ln,
            dst: moe_dst,
            rows: batch as u32,
            dim: moe_ne as u32,
            eps,
        });
    }
    let routed_out = if let Some(lu) = latent_up {
        let proj_dst = if shexp.is_some() { moe_in } else { sub };
        lin(g, moe_dst, lu, proj_dst, batch, moe_ne, ne);
        proj_dst
    } else {
        moe_dst
    };
    if let Some(shexp) = shexp {
        // Shared expert (qwen35moe / llama4): a dense SwiGLU FFN on the SAME input
        // (`hn`) as the routed bank, summed with the routed output. Width is
        // `shexp_ff` — NOT `nff_l` (llama4's dense `feed_forward_length` is WIDER
        // than a shared expert; qwen35moe's `nff_l` happens to equal `shexp_ff`).
        // `gbuf` is sized for the fused `[batch, 2*sff]` gate|up output when this shared
        // expert's gate/up are fused (see `scratch::declare_scratch`), and to `nff >= sff`
        // otherwise.
        let sff = c.shexp_ff as u32;
        let gate_inp = match shexp {
            MoeSharedW::Fused { gate_inp, .. } | MoeSharedW::Split { gate_inp, .. } => gate_inp,
            MoeSharedW::Ungated { .. } => None,
        };
        // qwen35moe only: per-token sigmoid gate logit (`Op::Linear` out_f=1).
        // llama4's shared expert has no gate — it's summed in plain (`gate: None`).
        if let Some(gi) = gate_inp {
            g.push(Op::Linear {
                x: hn,
                weight: gi,
                dst: shexp_gate,
                m: batch as u32,
                in_f: ne as u32,
                out_f: 1,
                w_off: 0,
            });
        }
        let wdown = match shexp {
            MoeSharedW::Fused { wgu, wdown, .. } => {
                // One wide [ne -> 2*sff] projection + GatedActFused, the shared-expert twin
                // of `FfnW::DenseFused`.
                g.push(Op::Linear {
                    x: hn,
                    weight: wgu,
                    dst: gbuf,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: 2 * sff,
                    w_off: 0,
                });
                g.push(Op::GatedActFused {
                    gu: gbuf,
                    dst: actbuf,
                    rows: batch as u32,
                    nff: sff,
                    act,
                    swiglu_clamp: clamp_shexp,
                });
                wdown
            }
            MoeSharedW::Split {
                wgate, wup, wdown, ..
            } => {
                debug_assert_ne!(
                    gbuf, ubuf,
                    "separate gate and up would overwrite each other"
                );
                g.push(Op::Linear {
                    x: hn,
                    weight: wgate,
                    dst: gbuf,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: sff,
                    w_off: 0,
                });
                g.push(Op::Linear {
                    x: hn,
                    weight: wup,
                    dst: ubuf,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: sff,
                    w_off: 0,
                });
                g.push(Op::GatedAct {
                    gate: gbuf,
                    up: ubuf,
                    dst: actbuf,
                    rows: batch as u32,
                    nff: sff,
                    act,
                    up_off: 0,
                    up_stride: 0,
                    gate_stride: 0,
                    gate_block_width: 0,
                    swiglu_clamp: clamp_shexp,
                });
                wdown
            }
            MoeSharedW::Ungated { wup, wdown } => {
                g.push(Op::Linear {
                    x: hn,
                    weight: wup,
                    dst: ubuf,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: sff,
                    w_off: 0,
                });
                g.push(Op::ReluSquared {
                    x: ubuf,
                    dst: actbuf,
                    n: batch as u32 * sff,
                });
                wdown
            }
        };
        g.push(Op::Linear {
            x: actbuf,
            weight: wdown,
            dst: d_out,
            m: batch as u32,
            in_f: sff,
            out_f: ne as u32,
            w_off: 0,
        });
        // qwen35moe: `moe_out + sigmoid(gate) · shexp`; llama4 / nemotron_h_moe: plain `routed_out + shexp`.
        g.push(Op::MoeSharedExpertAdd {
            moe: routed_out,
            shexp: d_out,
            gate: gate_inp.map(|_| shexp_gate),
            dst: sub,
            rows: batch as u32,
            n: ne as u32,
        });
        // `cohere2moe.cpp`: averages routed MoE and shared expert outputs (`0.5 * (moe + shexp)`).
        if c.cohere2 {
            g.push(Op::Scale {
                x: sub,
                dst: sub,
                s: 0.5,
                n: (batch * ne) as u32,
            });
        }
    }
}

/// DiffusionGemma's layer: the dense FFN and the experts, each with its own norms, summed.
fn emit_diffusion_moe(
    g: &mut Graph,
    cx: &MixerCtx<'_>,
    f: &FfnCtx<'_>,
    route_h: &mut Vec<RouteHandles>,
) {
    let MixerCtx {
        c,
        batch,
        ne,
        eps,
        hn,
        sub,
        l,
        ..
    } = *cx;
    let FfnCtx {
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
        moe_in,
        moe_out,
        route_ask,
        ..
    } = *f;
    let FfnW::DiffusionMoe {
        d_gate,
        d_up,
        fused_gu,
        d_down,
        d_post_norm,
        m_pre_norm,
        router,
        router_scale,
        gate_up_exps,
        down_exps,
        down_scale,
        in_scale,
        m_post_norm,
    } = lw.ffn
    else {
        unreachable!("the other FFNs have their own emit")
    };
    let mc = c.moe.expect("diffusion-gemma layer without MoeConfig");
    // Dense branch (the "shared expert"): GELU-par gate/up/down on `hn` (already
    // ffn_norm(attn_out) from `emit_layer`), then its own post-norm. `act` is Gelu here —
    // gemma implies it (see where `generate_dense_backend_bound` picks `act`). `fused_gu`: one wide
    // [ne -> 2*nff] GEMM + `GatedActFused` instead of two n_ff=2112 GEMMs that
    // clear no warp-tile gate on their own (see `fuse_gu`'s definition comment).
    if fused_gu {
        g.push(Op::Linear {
            x: hn,
            weight: d_gate,
            dst: gubuf,
            m: batch as u32,
            in_f: ne as u32,
            out_f: (2 * nff_l) as u32,
            w_off: 0,
        });
        g.push(Op::GatedActFused {
            gu: gubuf,
            dst: actbuf,
            rows: batch as u32,
            nff: nff_l as u32,
            act,
            swiglu_clamp: None,
        });
    } else {
        debug_assert_ne!(
            gbuf, ubuf,
            "separate gate and up would overwrite each other"
        );
        g.push(Op::Linear {
            x: hn,
            weight: d_gate,
            dst: gbuf,
            m: batch as u32,
            in_f: ne as u32,
            out_f: nff_l as u32,
            w_off: 0,
        });
        g.push(Op::Linear {
            x: hn,
            weight: d_up,
            dst: ubuf,
            m: batch as u32,
            in_f: ne as u32,
            out_f: nff_l as u32,
            w_off: 0,
        });
        g.push(Op::GatedAct {
            gate: gbuf,
            up: ubuf,
            dst: actbuf,
            rows: batch as u32,
            nff: nff_l as u32,
            act,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: None,
        });
    }
    g.push(Op::Linear {
        x: actbuf,
        weight: d_down,
        dst: d_out,
        m: batch as u32,
        in_f: nff_l as u32,
        out_f: ne as u32,
        w_off: 0,
    });
    g.push(Op::RmsNorm {
        x: d_out,
        weight: d_post_norm,
        dst: d_out,
        rows: batch as u32,
        dim: ne as u32,
        eps,
    });
    // Router's OWN input: rmsnorm(attn_out, ffn_gate_inp.scale) — reads the UNNORMED
    // post-attention residual `hidden`, NOT `hn` (neither FFN branch's normed input).
    // `router_scale` is pre-scaled by `1/sqrt(ne)` at load (see `upload_dual_moe`), so
    // the old `RmsNorm(ones) -> Scale(1/sqrt(ne)) -> MulVec(router_scale)` chain
    // collapses to this one RmsNorm.
    g.push(Op::RmsNorm {
        x: hidden,
        weight: router_scale,
        dst: router_tmp,
        rows: batch as u32,
        dim: ne as u32,
        eps,
    });
    // MoE branch input: pre_ffw_norm_2(attn_out) — also reads `hidden`, a THIRD
    // independent normalization of the same residual.
    g.push(Op::RmsNorm {
        x: hidden,
        weight: m_pre_norm,
        dst: moe_in,
        rows: batch as u32,
        dim: ne as u32,
        eps,
    });
    // The router's own top-k, unless a teacher-forced run supplies the selection
    // (`RouteTap`).
    let forced = route_ask.and_then(|ask| {
        emit_route(
            g, ask, route_h, l, batch, ne, &mc, router_tmp, router, None, None,
        )
    });
    g.push(Op::MoeFfn {
        x: moe_in,
        router_x: router_tmp,
        router,
        gate_exps: gate_up_exps,
        up_exps: gate_up_exps, // fused: same handle as gate_exps, never read
        down_exps,
        in_scale,
        down_scale: Some(down_scale),
        fused_gate_up: true,
        ungated: false,
        router_ne: 0,
        dst: moe_out,
        ne: ne as u32,
        n_expert: mc.n_expert as u32,
        n_used: mc.n_used as u32,
        n_ff_exp: mc.n_ff_exp as u32,
        scale: mc.scale,
        act,
        gating: mc.gating,
        norm_w: mc.norm_w,
        weight_before: mc.weight_before,
        ep_band: None, // diffusion-gemma is not an EP arch (Vulkan single-device)
        exp_probs_b: None,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        swiglu_clamp: None,
        expert_ids: forced,
    });
    g.push(Op::RmsNorm {
        x: moe_out,
        weight: m_post_norm,
        dst: moe_out,
        rows: batch as u32,
        dim: ne as u32,
        eps,
    });
    // out = post_ffw_norm(dense + moe) + attn_out — the sum lands in `sub`; the
    // shared `post_ffw_norm` (`lw.post_ffw`, generic in `layer`) and residual add are
    // the SAME code every gemma layer already runs.
    g.push(Op::Add {
        a: d_out,
        b: moe_out,
        dst: sub,
        n: (batch * ne) as u32,
    });
}
