//! The DeepSeek V4 attention's emit (`MixerW::Dsv4`).
use super::{LayerSlice, MixerCtx};
use crate::seam::weights::Dsv4W;
use infr_core::graph::{Graph, Op};
use infr_core::tensor::TensorId;

/// The DeepSeek V4 attention's scratch tensors.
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

/// Emit a DeepSeek V4 layer's attention (`MixerW::Dsv4`) into `sub`.
pub(super) fn emit_dsv4(
    g: &mut Graph,
    cx: &MixerCtx<'_>,
    scratch: &Dsv4Scratch,
    mw: &Dsv4W,
    dsv4_tiers: &Option<crate::seam::dsv4_emit::Dsv4Tiers>,
    comp: &LayerSlice<Vec<TensorId>>,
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
    // ── DeepSeek V4 attention ─────────────────────────────────────────────────────
    // `docs/models/deepseek-v4.md` § "`compress_ratio` is the master per-layer switch".
    // A ratio-0 layer is pure sliding window; a ratio-128 (HCA) layer adds its
    // compressor between the raw cache write and the attention, and attends its
    // compressed cache beside the raw window; a ratio-4 (CSA) layer adds two
    // compressors and the lightning indexer, and attends the CSA rows the indexer
    // keeps.
    let hd4 = c.head_dim as u32; // MQA: one KV head of this width serves every q head
    let rd = c.rope_dim as u32;
    let qrow4 = (nh as u32) * hd4;
    let qlr = c.q_lora_rank as u32;
    let ogc = c.o_group_count as u32;
    let olr = c.o_lora_rank as u32;
    let hdg = qrow4 / ogc;
    // Ratio-0 layers rope PLAIN: `deepseek4.cpp` passes `freq_scale = 1`,
    // `ext_factor = 0` and both betas 0 there, so there is no YaRN ramp and no mscale
    // — only the compressed tiers use `compress_rope_theta` with YaRN, on every rope
    // of the layer (`Dsv4Rope::for_layer`). Either way the `backward` de-rope below is
    // an exact inverse of the forward rope (`Op::Rope::backward`'s doc: ggml's
    // forward-then-back scales by mscale², and V4 cancels mscale to 1 at every one of
    // its rope call sites).
    let rope4 = crate::seam::dsv4_emit::Dsv4Rope::for_layer(c, l, yarn_ff);

    // Q: wq_a → q_a_norm → wq_b, then a WEIGHTLESS per-head RMS norm (bare
    // `ggml_rms_norm` after the reshape to [head_dim, n_head, n_tokens] — there is no
    // `attn_q_norm` tensor in a V4 file, which is why `Op::QkNorm` takes `None`).
    g.push(Op::Linear {
        x: hn,
        weight: mw.wq_a,
        dst: d4_qa,
        m: batch as u32,
        in_f: ne as u32,
        out_f: qlr,
        w_off: 0,
    });
    g.push(Op::RmsNorm {
        x: d4_qa,
        weight: mw.q_a_norm,
        dst: d4_qa,
        rows: batch as u32,
        dim: qlr,
        eps,
    });
    g.push(Op::Linear {
        x: d4_qa,
        weight: mw.wq_b,
        dst: q,
        m: batch as u32,
        in_f: qlr,
        out_f: qrow4,
        w_off: 0,
    });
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
    // Rope the head's TAIL: `Dsv4Rope::tail` extracts each head's rope slice, rotates
    // it and writes it back, the same dance the MLA arm does for `k_pe`.
    let rope_tail = |g: &mut Graph, x: TensorId, pack: TensorId, heads: u32, back| {
        rope4.tail(g, x, pack, batch as u32, heads, positions, back);
    };
    if rd > 0 {
        rope_tail(g, q, d4_rq, nh as u32, false);
    }

    // KV: ONE head for the whole layer (`attn_kv` is `[n_embd, head_dim]`), RMS-normed
    // over the full row, then roped on the same tail. Written ONCE, to the K cache:
    // V4's attention is `build_attn_mha(q, k_all, k_all, …)`, so V IS K and the
    // attention below reads that one cache as both sides (`crate::seam::kv_row_elems`
    // gives the V side no rows).
    g.push(Op::Linear {
        x: hn,
        weight: mw.wkv,
        dst: d4_kv,
        m: batch as u32,
        in_f: ne as u32,
        out_f: hd4,
        w_off: 0,
    });
    g.push(Op::RmsNorm {
        x: d4_kv,
        weight: mw.wkv_norm,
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
    // A compressed layer's compressors commit every block this graph completes BEFORE
    // the attention below, so the token that completes a block attends it.
    let comp_seg = mw.comp.as_ref().and_then(|cw| {
        dsv4_tiers
            .as_ref()
            .expect("a V4 graph declares its compressed tiers")
            .emit(
                g,
                c,
                cw,
                crate::seam::dsv4_emit::Dsv4LayerIn {
                    x: hn,
                    qr: d4_qa,
                    positions,
                },
                &comp[l],
                rope4,
                eps,
            )
    });
    // The attention kernels read an **f16** q (`q16`), so the normed+roped f32 query is
    // cast into it exactly as a NoPE layer casts its unroped one — `Op::Copy`,
    // whose lowering does the f32→f16 conversion. The rope itself has to stay on the
    // f32 buffer: Vulkan's `backward` rope build is f32-out only, and the de-rope reads
    // the ATTENTION OUTPUT, not this.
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
        // Plain 1/√head_dim at all three of V4's attention call sites — none of
        // deepseek2's mscale² games.
        scale: 1.0 / (c.head_dim as f32).sqrt(),
        mask,
        pos: start_pos as u32,
        sinks: Some(mw.sinks),
        // V4 has no raw-side score bias; CSA's top-k selection rides the compressed
        // segment's own `bias`.
        key_bias: None,
        comp: comp_seg,
    });
    // DE-ROPE the attention output's rope slice, per head, by the QUERY position —
    // `ggml_rope_ext_back` at the same theta and layout as the forward q rope. Nothing
    // else in the DeepSeek family rotates backwards.
    if rd > 0 {
        rope_tail(g, attn, d4_rq, nh as u32, true);
    }
    // Grouped low-rank output projection. `wo_a` read as `{hd_g, o_lora_rank,
    // o_group_count}`: group `g` takes input columns `[g*hd_g, (g+1)*hd_g)` of the
    // concatenated heads against weight rows `[g*o_lora_rank, (g+1)*o_lora_rank)`
    // (`w_off`, which is row-aligned because it is a whole multiple of `hd_g == in_f`)
    // and lands in output columns `[g*o_lora_rank, …)`. Then one `wo_b` back to n_embd.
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
            weight: mw.wo_a,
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
        weight: mw.wo_b,
        dst: sub,
        m: batch as u32,
        in_f: ogc * olr,
        out_f: ne as u32,
        w_off: 0,
    });
    // `sub` is the attention sublayer's output; the hyper-connection POST below closes
    // the wrap in place of the usual residual add.
}
