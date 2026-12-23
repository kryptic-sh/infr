//! The graph's prologue: what turns the token ids into the layer stack's input.
use crate::hadamard::HadamardOps;
use crate::Config;
use infr_core::graph::{Activation, Graph, Op};
use infr_core::tensor::{DType, TensorDesc, TensorId};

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
    pub(super) gemma: bool,
    pub(super) hidden: TensorId,
    pub(super) tok_ids: Option<TensorId>,
    pub(super) w_embd: Option<TensorId>,
    pub(super) pl_gathered: bool,
    pub(super) w_ple: Option<TensorId>,
    pub(super) pl_tok_in: Option<TensorId>,
    pub(super) hadamard: &'a Option<HadamardOps>,
    pub(super) mp_w: Option<TensorId>,
    pub(super) pn_w: Option<TensorId>,
    pub(super) gpu_sc: Option<bool>,
    pub(super) sc_logits_in: Option<TensorId>,
    pub(super) sc_embt_id: Option<TensorId>,
    pub(super) sc_pre_norm_id: Option<TensorId>,
    pub(super) sc_gate_id: Option<TensorId>,
    pub(super) sc_up_id: Option<TensorId>,
    pub(super) sc_down_id: Option<TensorId>,
    pub(super) temp_inv_id: Option<TensorId>,
    pub(super) router_ones: Option<TensorId>,
    pub(super) hcr: [TensorId; 2],
    pub(super) hcw: usize,
}

/// Emit the prologue ops and return gemma4-E2B's `per_layer_inp`.
pub(super) fn emit_prologue(g: &mut Graph, cx: &PrologueCtx<'_>) -> Option<TensorId> {
    let PrologueCtx {
        c,
        batch,
        l_first,
        ne,
        nff,
        npl,
        eps,
        gemma,
        hidden,
        tok_ids,
        w_embd,
        pl_gathered,
        w_ple,
        pl_tok_in,
        hadamard,
        mp_w,
        pn_w,
        gpu_sc,
        sc_logits_in,
        sc_embt_id,
        sc_pre_norm_id,
        sc_gate_id,
        sc_up_id,
        sc_down_id,
        temp_inv_id,
        router_ones,
        hcr,
        hcw,
    } = *cx;
    let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
    // Everything from here to the layer loop is the PROLOGUE: it produces the layer stack's
    // input from the token ids, so it belongs to the span that starts at layer 0. A later span
    // reads the residual stream the earlier one left in the bound `hidden` buffer instead.
    let prologue = l_first == 0;
    // GPU embed gather: materialize `hidden` from the token ids ON the device — the first op
    // of the graph, so every consumer below is unchanged. Bakes Gemma's sqrt(n_embd) scale.
    if let (Some(ids), Some(tbl), true) = (tok_ids, w_embd, prologue) {
        g.push(Op::EmbedGather {
            ids,
            table: tbl,
            dst: hidden,
            rows: batch as u32,
            ne: ne as u32,
            scale: if gemma { (ne as f32).sqrt() } else { 1.0 },
        });
    }
    // gemma4-E2B: the per-layer token rows from the resident table — same gather, same ids,
    // scale = sqrt(npl) (mirrors the host `e2b_ipl_rows`).
    if pl_gathered && prologue {
        if let (Some(ids), Some(tbl), Some(dst)) = (tok_ids, w_ple, pl_tok_in) {
            g.push(Op::EmbedGather {
                ids,
                table: tbl,
                dst,
                rows: batch as u32,
                ne: (c.n_layer * npl) as u32,
                scale: (npl as f32).sqrt(),
            });
        }
    }
    // Prism `prism.hadamard` version 2: `token_embd` holds latent rows, so the looked-up rows
    // (gathered here or on the host) take the inverse transform before the first layer.
    if let Some(h) = hadamard.as_ref().filter(|h| prologue && h.latent_embd) {
        h.inverse(g, hidden, hidden, batch, ne);
    }

    // gemma4 E2B prologue: compute the full per-(token,layer) input vector `per_layer_inp`
    // ([batch, n_layer*npl]) that the layer loop below consumes, on the GPU — matches
    // llama.cpp's split (host: gather+dequant the per-layer token embedding row; GPU: the
    // model_proj GEMV + RMSNorm + combine). `hidden` here is already the scaled token
    // embedding (`emb = token_embd[tok] * embed_scale`), so it IS the `emb` the host version
    // used to dot against `model_proj`.
    let per_layer_inp = if let (Some(mp_w), Some(pn_w), Some(pl_tok_in)) = (mp_w, pn_w, pl_tok_in) {
        let nlnpl = c.n_layer * npl;
        let acc = g.internal(f32d(batch * nlnpl));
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
        None
    };

    // Phase-B perf: DiffusionGemma in-graph canvas embedding (ported from the reference's
    // `dg_canvas_embed` in diffusion-gemma.cpp — see docs/models/diffusion-gemma.md's Phase-B).
    // `hidden` at this point holds ONLY the raw scaled canvas embedding
    // (`embed(tok)·√n_embd`, no SC add, no norm — the host caller uploads exactly that
    // instead of the Phase-A fully-baked residual). Runs BEFORE the layer loop below, which
    // reads/mutates `hidden` in place exactly as every other caller's — no change needed
    // there.
    if let (Some(sc_on), true) = (gpu_sc, prologue) {
        if sc_on {
            let sc_logits_in =
                sc_logits_in.expect("gpu_sc(true) plan always declares sc_logits_in");
            let sc_embt = sc_embt_id.expect("gpu_sc(true) plan always declares sc_embt_id");
            let (sc_pre_norm_id, sc_gate_id, sc_up_id, sc_down_id) = (
                sc_pre_norm_id.expect("diffusion-gemma always declares sc_pre_norm_id"),
                sc_gate_id.expect("diffusion-gemma always declares sc_gate_id"),
                sc_up_id.expect("diffusion-gemma always declares sc_up_id"),
                sc_down_id.expect("diffusion-gemma always declares sc_down_id"),
            );
            let vocab = c.vocab;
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
            let soft = g.internal(f32d(batch * ne));
            g.push(Op::Linear {
                x: probs,
                weight: sc_embt,
                dst: soft,
                m: batch as u32,
                in_f: vocab as u32,
                out_f: ne as u32,
                w_off: 0,
            });
            g.push(Op::Scale {
                x: soft,
                dst: soft,
                s: (ne as f32).sqrt(),
                n: (batch * ne) as u32,
            });
            // sc_pre_norm: a NORMAL (weighted) rmsnorm — unlike the canvas embedding's
            // weightless one below.
            let sc_normed = g.internal(f32d(batch * ne));
            g.push(Op::RmsNorm {
                x: soft,
                weight: sc_pre_norm_id,
                dst: sc_normed,
                rows: batch as u32,
                dim: ne as u32,
                eps,
            });
            // Gated-GELU MLP: down(gelu_tanh(gate·normed) * (up·normed)).
            let sc_g = g.internal(f32d(batch * nff));
            let sc_u = g.internal(f32d(batch * nff));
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
            let sc_act = g.internal(f32d(batch * nff));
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
            let sc_sig = g.internal(f32d(batch * ne));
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

    // DeepSeek V4: WIDEN the embedding into the `hc_mult` parallel residual streams the layer
    // stack carries. Every stream starts as a copy of `hidden`; the model head collapses them
    // back into `hidden` after the last layer.
    //
    // Replicating the input across streams matches the reference: llama.cpp's graph prologue
    // `ggml_repeat_4d`s the token embedding to `[n_embd, hc, n_tokens]` (`hc_init`;
    // `docs/models/deepseek-v4.md` § "The ratio-0 layer emit"). It is also what the
    // hyper-connections formulation calls for and what makes the head's collapse a partition of
    // unity at depth 0. Part of the prologue: a span past layer 0 reads the stream an earlier
    // span left in `hcr[0]`.
    if c.deepseek4 && prologue {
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

    per_layer_inp
}
