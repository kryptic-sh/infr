//! The graph's prologue: what turns the token ids into the layer stack's input.
use super::scratch::HcScratch;
use super::weight_order::SelfCond;
use super::{f32_2d, f32d};
use crate::Config;
use crate::hadamard::HadamardOps;
use infr_core::graph::{Activation, Graph, Op};
use infr_core::tensor::TensorId;

/// What the prologue of one graph reads: the input handles, the embedding and canvas weights and
/// the widened stream it fills.
pub(super) struct PrologueCtx<'a> {
    pub(super) c: &'a Config,
    pub(super) batch: usize,
    pub(super) l_first: usize,
    pub(super) ne: usize,
    pub(super) nff: usize,
    pub(super) npl: usize,
    pub(super) eps: f32,
    pub(super) hidden: TensorId,
    pub(super) hn: TensorId,
    pub(super) positions: TensorId,
    pub(super) kokoro_tok_in: Option<TensorId>,
    pub(super) tok_ids: Option<TensorId>,
    pub(super) w_embd: Option<TensorId>,
    pub(super) pos_embd: Option<TensorId>,
    pub(super) tok_norm: Option<TensorId>,
    pub(super) tok_norm_b: Option<TensorId>,
    pub(super) tok_embd_proj: Option<TensorId>,
    pub(super) tok_embd_proj_b: Option<TensorId>,
    pub(super) tok_type_b: Option<TensorId>,
    pub(super) ln_zero: Option<TensorId>,
    pub(super) pl_gathered: bool,
    pub(super) w_ple: Option<TensorId>,
    pub(super) pl_tok_in: Option<TensorId>,
    pub(super) hadamard: &'a Option<HadamardOps>,
    pub(super) mp_w: Option<TensorId>,
    pub(super) pn_w: Option<TensorId>,
    pub(super) gpu_sc: Option<bool>,
    pub(super) sparse_sc: bool,
    /// The dense in-graph self-conditioning runs as one `Op::SoftmaxLinear` (see
    /// `BuildArgs::sc_fused`), normalised by `sc_max`/`sc_z`.
    pub(super) sc_fused: bool,
    pub(super) sc_logits_in: Option<TensorId>,
    pub(super) sc_max: Option<TensorId>,
    pub(super) sc_z: Option<TensorId>,
    pub(super) sc_dropped: Option<TensorId>,
    pub(super) self_cond: &'a SelfCond,
    pub(super) temp_inv_id: Option<TensorId>,
    pub(super) router_ones: Option<TensorId>,
    pub(super) altup_proj: Option<TensorId>,
    pub(super) hc: HcScratch,
}

/// Emit the prologue ops and return gemma4-E2B's `per_layer_inp`.
pub(super) fn emit_prologue(g: &mut Graph, cx: &PrologueCtx<'_>) -> Option<TensorId> {
    let PrologueCtx {
        c,
        batch,
        l_first,
        ne,
        npl,
        hidden,
        tok_ids,
        w_embd,
        pl_gathered,
        w_ple,
        pl_tok_in,
        hadamard,
        gpu_sc,
        ..
    } = *cx;
    // Everything from here to the layer loop is the PROLOGUE: it produces the layer stack's
    // input from the token ids, so it belongs to the span that starts at layer 0. A later span
    // reads the residual stream the earlier one left in the bound `hidden` buffer instead.
    let prologue = l_first == 0;
    // GPU embed gather: materialize `hidden` from the token ids ON the device — the first op
    // of the graph, so every consumer below is unchanged. Bakes Gemma's sqrt(n_embd) / Granite's
    // embedding_scale.
    if let (Some(ids), Some(tbl), true) = (tok_ids, w_embd, prologue) {
        g.push(Op::EmbedGather {
            ids,
            table: tbl,
            dst: hidden,
            rows: batch as u32,
            ne: ne as u32,
            scale: if c.dflash && cx.tok_norm.is_some() {
                1.0
            } else {
                c.embed_scale()
            },
        });
    }
    // gemma4-E2B: the per-layer token rows from the resident table — same gather, same ids,
    // scale = sqrt(npl) (mirrors the host `e2b_ipl_rows`).
    if pl_gathered
        && prologue
        && let (Some(ids), Some(tbl), Some(dst)) = (tok_ids, w_ple, pl_tok_in)
    {
        g.push(Op::EmbedGather {
            ids,
            table: tbl,
            dst,
            rows: batch as u32,
            ne: (c.n_layer * npl) as u32,
            scale: (npl as f32).sqrt(),
        });
    }
    // Prism `prism.hadamard` version 2: `token_embd` holds latent rows, so the looked-up rows
    // (gathered here or on the host) take the inverse transform before the first layer.
    if let Some(h) = hadamard.as_ref().filter(|h| prologue && h.latent_embd) {
        h.inverse(g, hidden, hidden, batch, ne);
    }

    if c.kokoro && prologue {
        let tok_in = cx
            .kokoro_tok_in
            .expect("kokoro prologue always declares kokoro_tok_in");
        let pos_embd = cx
            .pos_embd
            .expect("kokoro prologue always declares position_embd.weight");
        let tn = cx
            .tok_norm
            .expect("kokoro prologue always declares token_embd_norm.weight");
        let tnb = cx
            .tok_norm_b
            .expect("kokoro prologue always declares token_embd_norm.bias");
        let proj = cx
            .tok_embd_proj
            .expect("kokoro prologue always declares token_embd_proj.weight");
        let proj_b = cx
            .tok_embd_proj_b
            .expect("kokoro prologue always declares token_embd_proj.bias");
        let n_tok = c.n_embd_tok;
        let pos_out = g.internal(f32_2d(batch, n_tok));
        let embd_sum = g.internal(f32_2d(batch, n_tok));
        let normed = g.internal(f32_2d(batch, n_tok));
        g.push(Op::EmbedGather {
            ids: cx.positions,
            table: pos_embd,
            dst: pos_out,
            rows: batch as u32,
            ne: n_tok as u32,
            scale: 1.0,
        });
        g.push(Op::Add {
            a: tok_in,
            b: pos_out,
            dst: embd_sum,
            n: (batch * n_tok) as u32,
        });
        g.push(Op::LayerNorm {
            x: embd_sum,
            weight: tn,
            bias: tnb,
            dst: normed,
            rows: batch as u32,
            dim: n_tok as u32,
            eps: c.norm_eps,
        });
        g.push(Op::Linear {
            x: normed,
            weight: proj,
            dst: hidden,
            m: batch as u32,
            in_f: n_tok as u32,
            out_f: ne as u32,
            w_off: 0,
        });
        g.push(Op::AddBias {
            x: hidden,
            bias: proj_b,
            dst: hidden,
            rows: batch as u32,
            n: ne as u32,
        });
    } else if c.is_non_causal_encoder() && prologue {
        if let Some(tb) = cx.tok_type_b {
            g.push(Op::AddBias {
                x: hidden,
                bias: tb,
                dst: hidden,
                rows: batch as u32,
                n: ne as u32,
            });
        }
        let tn = cx
            .tok_norm
            .expect("encoder prologue always declares token_embd_norm.weight");
        let tnb = cx
            .tok_norm_b
            .or(cx.ln_zero)
            .expect("encoder prologue always declares token_embd_norm bias or ln_zero");
        g.push(Op::LayerNorm {
            x: hidden,
            weight: tn,
            bias: tnb,
            dst: hidden,
            rows: batch as u32,
            dim: ne as u32,
            eps: c.norm_eps,
        });
    }

    if c.dflash
        && prologue
        && let Some(tn) = cx.tok_norm
    {
        g.push(Op::RmsNorm {
            x: hidden,
            weight: tn,
            dst: hidden,
            rows: batch as u32,
            dim: ne as u32,
            eps: cx.eps,
        });
        if c.embedding_scale != 0.0 {
            g.push(Op::Scale {
                x: hidden,
                dst: hidden,
                s: c.embedding_scale,
                n: (batch * ne) as u32,
            });
        }
    }

    if c.zonos3 && prologue {
        let ones = cx
            .router_ones
            .expect("zonos3 prologue always declares router_ones");
        g.push(Op::RmsNorm {
            x: hidden,
            weight: ones,
            dst: hidden,
            rows: batch as u32,
            dim: ne as u32,
            eps: cx.eps,
        });
    }

    let per_layer_inp = emit_per_layer_input(g, cx);
    if let (Some(sc_on), true) = (gpu_sc, prologue) {
        emit_canvas_embed(g, cx, sc_on);
    }
    if (c.deepseek4 || c.qwen4exp || c.is_hy_v4_core() || c.glm5_next) && prologue {
        emit_hc_widen(g, cx);
    }
    if c.gemma3n && prologue {
        super::gemma3n::emit_gemma3n_widen(g, cx);
    }

    per_layer_inp
}

/// gemma4 E2B: compute the full per-(token,layer) input vector `per_layer_inp`
/// (`[batch, n_layer*npl]`) that the layer loop consumes, on the GPU. `None` for every other
/// model.
fn emit_per_layer_input(g: &mut Graph, cx: &PrologueCtx<'_>) -> Option<TensorId> {
    let PrologueCtx {
        c,
        batch,
        ne,
        npl,
        eps,
        hidden,
        pl_tok_in,
        mp_w,
        pn_w,
        ..
    } = *cx;
    // Matches llama.cpp's split (host: gather+dequant the per-layer token embedding row; GPU:
    // the model_proj GEMV + RMSNorm + combine). `hidden` here is already the scaled token
    // embedding (`emb = token_embd[tok] * embed_scale`), so it is the `emb` that `model_proj` dots
    // against.
    if let (Some(mp_w), Some(pn_w)) = (mp_w, pn_w) {
        let nlnpl = c.n_layer * npl;
        let acc = g.internal(f32_2d(batch, nlnpl));
        g.push(Op::Linear {
            x: hidden,
            weight: mp_w,
            dst: acc,
            m: batch as u32,
            in_f: ne as u32,
            out_f: nlnpl as u32,
            w_off: 0,
        });
        g.push(Op::Scale {
            x: acc,
            dst: acc,
            s: 1.0 / (ne as f32).sqrt(),
            n: (batch * nlnpl) as u32,
        });
        let normed = g.internal(f32d(batch * nlnpl));
        g.push(Op::RmsNorm {
            x: acc,
            weight: pn_w,
            dst: normed,
            rows: (batch * c.n_layer) as u32,
            dim: npl as u32,
            eps,
        });
        if let Some(pl_tok_in) = pl_tok_in {
            let ipl = g.internal(f32d(batch * nlnpl));
            g.push(Op::Add {
                a: normed,
                b: pl_tok_in,
                dst: ipl,
                n: (batch * nlnpl) as u32,
            });
            g.push(Op::Scale {
                x: ipl,
                dst: ipl,
                s: 1.0 / 2f32.sqrt(),
                n: (batch * nlnpl) as u32,
            });
            Some(ipl)
        } else {
            Some(normed)
        }
    } else {
        None
    }
}

/// DiffusionGemma's in-graph canvas embedding: with `sc_on` the self-conditioning subgraph, and
/// always the weightless post-norm, both into `hidden`.
fn emit_canvas_embed(g: &mut Graph, cx: &PrologueCtx<'_>, sc_on: bool) {
    let PrologueCtx {
        c,
        batch,
        ne,
        nff,
        eps,
        hidden,
        sparse_sc,
        sc_fused,
        sc_logits_in,
        sc_max,
        sc_z,
        sc_dropped,
        self_cond,
        temp_inv_id,
        router_ones,
        ..
    } = *cx;
    let SelfCond {
        pre_norm,
        gate,
        up,
        down,
        embt,
    } = *self_cond;
    // Ported from the reference's `dg_canvas_embed` in diffusion-gemma.cpp, for speed: the
    // host path computes this on the CPU every step. `hidden` at this point holds ONLY the raw
    // scaled canvas embedding (`embed(tok)·√n_embd`, no SC add, no norm — the host caller
    // uploads exactly that instead of the fully-baked residual). Runs BEFORE the layer
    // loop, which reads/mutates `hidden` in place exactly as every other caller's — no change
    // needed there.
    if sc_on {
        let sc_logits_in = sc_logits_in.expect("gpu_sc(true) plan always declares sc_logits_in");
        let sc_embt = embt.expect("gpu_sc(true) plan always declares sc_embt_id");
        let (sc_pre_norm_id, sc_gate_id, sc_up_id, sc_down_id) = (
            pre_norm.expect("diffusion-gemma always declares sc_pre_norm_id"),
            gate.expect("diffusion-gemma always declares sc_gate_id"),
            up.expect("diffusion-gemma always declares sc_up_id"),
            down.expect("diffusion-gemma always declares sc_down_id"),
        );
        let vocab = c.vocab;
        // `soft`: `[batch, ne]`, the self-conditioning soft-embed before the `√n_embd` scale.
        let soft = g.internal(f32_2d(batch, ne));
        if sparse_sc {
            // EXPERIMENTAL (`kernels.exp_sparse_sc`): keep each row's top-K probabilities under
            // the full-row softmax and gather only those K embedding rows from the row-major f16
            // table bound to `sc_embt`; `sc_dropped` receives the row dropped mass (the bound's
            // multiplier, reported per step).
            g.push(Op::ExpSparseSoft {
                x: sc_logits_in,
                table: sc_embt,
                dst: soft,
                dst_dropped: sc_dropped,
                scale: 1.0,
                scale_buf: temp_inv_id,
                rows: batch as u32,
                vocab: vocab as u32,
                ne: ne as u32,
                k: infr_core::sparse_sc::sparse_sc_k(vocab) as u32,
            });
        } else if sc_fused {
            // One `Op::SoftmaxLinear`: the softmax `exp(x · temp_inv − max) / z` applied to the
            // `sc_embT` GEMM's operand as it loads it, normalised by the previous step's sampler
            // statistics (`Op::EbSample`'s row max and Z — the same row at the same temperature,
            // since `denoise_block` runs a step's self-conditioning at the previous step's sampler
            // temperature). Neither the `[rows, vocab]` probability matrix nor an `Op::Softmax`
            // pass over the logits exists.
            let (sc_max, sc_z) = (
                sc_max.expect("a fused SC plan declares sc_max"),
                sc_z.expect("a fused SC plan declares sc_z"),
            );
            g.push(Op::SoftmaxLinear {
                x: sc_logits_in,
                weight: sc_embt,
                max: sc_max,
                z: sc_z,
                dst: soft,
                scale: 1.0,
                scale_buf: temp_inv_id,
                rows: batch as u32,
                vocab: vocab as u32,
                ne: ne as u32,
            });
        } else {
            // probs = softmax(sc_logits * scale). `dyn_sc_scale`: `scale_buf` reads temp_inv
            // from a device buffer per step (Vulkan) — `scale: 1.0` below is then ignored.
            // Otherwise temp_inv was already applied on the host, so `scale: 1.0` is the real
            // value (see `sc_logits_in`'s doc / Metal's path).
            let probs = g.internal(f32d(batch * vocab));
            g.push(Op::Softmax {
                x: sc_logits_in,
                dst: probs,
                rows: batch as u32,
                dim: vocab as u32,
                scale: 1.0,
                scale_buf: temp_inv_id,
            });
            // soft = (probs @ sc_embT) * sqrt(n_embd) — sc_embT is [n_embd, n_vocab]
            // (Op::Linear's `weight: [out_f, in_f]` convention), so this is exactly the
            // reference's `ggml_mul_mat(sc_embT, probs)`.
            g.push(Op::Linear {
                x: probs,
                weight: sc_embt,
                dst: soft,
                m: batch as u32,
                in_f: vocab as u32,
                out_f: ne as u32,
                w_off: 0,
            });
        }
        g.push(Op::Scale {
            x: soft,
            dst: soft,
            s: (ne as f32).sqrt(),
            n: (batch * ne) as u32,
        });
        // sc_pre_norm: a NORMAL (weighted) rmsnorm — unlike the canvas embedding's
        // weightless one below.
        let sc_normed = g.internal(f32_2d(batch, ne));
        g.push(Op::RmsNorm {
            x: soft,
            weight: sc_pre_norm_id,
            dst: sc_normed,
            rows: batch as u32,
            dim: ne as u32,
            eps,
        });
        // Gated-GELU MLP: down(gelu_tanh(gate·normed) * (up·normed)).
        let sc_g = g.internal(f32_2d(batch, nff));
        let sc_u = g.internal(f32_2d(batch, nff));
        g.push(Op::Linear {
            x: sc_normed,
            weight: sc_gate_id,
            dst: sc_g,
            m: batch as u32,
            in_f: ne as u32,
            out_f: nff as u32,
            w_off: 0,
        });
        g.push(Op::Linear {
            x: sc_normed,
            weight: sc_up_id,
            dst: sc_u,
            m: batch as u32,
            in_f: ne as u32,
            out_f: nff as u32,
            w_off: 0,
        });
        let sc_act = g.internal(f32_2d(batch, nff));
        g.push(Op::GatedAct {
            gate: sc_g,
            up: sc_u,
            dst: sc_act,
            rows: batch as u32,
            nff: nff as u32,
            act: Activation::Gelu,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: None,
        });
        let sc_sig = g.internal(f32_2d(batch, ne));
        g.push(Op::Linear {
            x: sc_act,
            weight: sc_down_id,
            dst: sc_sig,
            m: batch as u32,
            in_f: nff as u32,
            out_f: ne as u32,
            w_off: 0,
        });
        g.push(Op::Add {
            a: hidden,
            b: sc_sig,
            dst: hidden,
            n: (batch * ne) as u32,
        });
    }
    // weightless canvas-embed post-norm (no scale weight — matches `dg_canvas_embed`
    // exactly). Reuses `router_ones` (the same ne-wide ones vector diffusion-gemma
    // already declares for the MoE router's weightless norm) instead of a new weight.
    let ones = router_ones.expect("diffusion-gemma gpu_sc build always declares router_ones");
    g.push(Op::RmsNorm {
        x: hidden,
        weight: ones,
        dst: hidden,
        rows: batch as u32,
        dim: ne as u32,
        eps,
    });
}

/// DeepSeek V4: WIDEN the embedding into the `hc_mult` parallel residual streams the layer
/// stack carries. Every stream starts as a copy of `hidden`; the model head collapses them
/// back into `hidden` after the last layer.
fn emit_hc_widen(g: &mut Graph, cx: &PrologueCtx<'_>) {
    let PrologueCtx {
        c,
        batch,
        ne,
        hidden,
        hc,
        ..
    } = *cx;
    let HcScratch { hcr, hcw, .. } = hc;
    // Replicating the input across streams matches the reference: llama.cpp's graph prologue
    // `ggml_repeat_4d`s the token embedding to `[n_embd, hc, n_tokens]` (`hc_init`;
    // `docs/models/deepseek-v4.md` § "The ratio-0 layer emit"). It is also what the
    // hyper-connections formulation calls for and what makes the head's collapse a partition of
    // unity at depth 0. Part of the prologue: a span past layer 0 reads the stream an earlier
    // span left in `hcr[0]`.
    for h in 0..c.hc_mult {
        g.push(Op::CopyStrided {
            src: hidden,
            src_off: 0,
            src_stride: ne as u32,
            dst: hcr[0],
            dst_off: (h * ne) as u32,
            dst_stride: hcw as u32,
            rows: batch as u32,
            n: ne as u32,
        });
    }
}
