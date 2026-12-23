//! `lower_op`'s arms for the elementwise ops, copies and gathers.

use super::*;

pub(in crate::adapter) fn add(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::Add { a, b, dst, n } = op else {
        unreachable!("`lower_op` sends only `Op::Add` here");
    };
    rec.add(r(*a)?, r(*b)?, r(*dst)?, *n as usize);
    Ok(())
}

pub(in crate::adapter) fn add_bias(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::AddBias {
        x,
        bias,
        dst,
        rows,
        n,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::AddBias` here");
    };
    rec.add_bias(r(*x)?, r(*bias)?, r(*dst)?, *rows as usize, *n as usize);
    Ok(())
}

pub(in crate::adapter) fn mul_vec(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::MulVec {
        x,
        vec,
        dst,
        rows,
        n,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::MulVec` here");
    };
    rec.mul_vec(r(*x)?, r(*vec)?, r(*dst)?, *rows as usize, *n as usize);
    Ok(())
}

pub(in crate::adapter) fn hadamard(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        be_,
        graph,
        op_idx,
        rec,
        ..
    } = cx;
    let Op::Hadamard {
        x,
        signs,
        dst,
        rows,
        n,
        block,
        inverse,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::Hadamard` here");
    };
    // The rotation of an EXL3 decode projection the fused GEMV applies itself.
    if matches!(
        exl3_linear::fold_of(graph, op_idx, be_.tuning().exl3_mmv_fuse_had),
        Some(exl3_linear::Fold::Skip)
    ) {
        return Ok(());
    }
    infr_core::graph::check_hadamard(graph, op).map_err(|e| be(format!("vulkan {e}")))?;
    rec.hadamard(
        r(*x)?,
        r(*signs)?,
        r(*dst)?,
        *rows as usize,
        *n as usize,
        *block as usize,
        *inverse,
    )?;
    Ok(())
}

pub(in crate::adapter) fn scale(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { graph, rec, .. } = cx;
    let Op::Scale { x, dst, s, n } = op else {
        unreachable!("`lower_op` sends only `Op::Scale` here");
    };
    let n = *n as usize;
    // recorder `scale` is in place on its buffer; copy x→dst first if they differ.
    if x != dst {
        let eb = graph.desc(*dst).dtype.dense_bytes(1).unwrap_or(4);
        rec.copy(r(*x)?, 0, r(*dst)?, 0, n * eb);
    }
    rec.scale(r(*dst)?, *s, n);
    Ok(())
}

pub(in crate::adapter) fn copy(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { graph, rec, .. } = cx;
    let Op::Copy {
        src,
        src_off,
        dst,
        dst_off,
        n,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::Copy` here");
    };
    let (sdt, ddt) = (graph.desc(*src).dtype, graph.desc(*dst).dtype);
    if matches!(sdt, infr_core::DType::F32) && matches!(ddt, infr_core::DType::F16) {
        // Cross-dtype cast-copy (llama4's NoPE Q/K → the f16 rope scratch, unroped/
        // unnormed on those layers — see seam/runner/attention.rs): a raw byte copy would
        // corrupt values (f32 is 2x f16's width), so cast element-wise instead (reuses WriteKv's
        // f32→f16 kernel). `store_f16` has no source offset — every in-tree caller of a cross-dtype
        // Copy extracts a whole row range (`src_off == 0`). A structurally-valid IR with a
        // nonzero source offset is unsupported here, not a bug: return a recoverable error
        // (the seam falls back) rather than aborting the process like the sibling shape guards.
        if *src_off != 0 {
            return Err(be(
                "vulkan adapter: cross-dtype Copy needs src_off==0 (store_f16 has no source offset)",
            ));
        }
        rec.store_f16(r(*src)?, r(*dst)?, *n as usize, *dst_off as usize);
    } else if sdt != ddt {
        // A byte copy between different dtypes reinterprets bits (an f16 row would land
        // in an f32 buffer at half width); only F32→F16 has a converting kernel.
        return Err(be(format!(
            "vulkan adapter: Op::Copy {sdt:?}→{ddt:?} has no conversion kernel (only \
             F32→F16, or a same-dtype copy)"
        )));
    } else {
        // IR offsets/counts are in ELEMENTS; the recorder copy takes BYTES.
        let eb = sdt.dense_bytes(1).unwrap_or(4);
        rec.copy(
            r(*src)?,
            *src_off as usize * eb,
            r(*dst)?,
            *dst_off as usize * eb,
            *n as usize * eb,
        );
    }
    Ok(())
}

/// Batched strided copy = `rows` buffer-copy regions (cheap vkCmdCopyBuffer). Splits a
/// batched interleaved buffer (conv q|k|v) into packed per-row slices.
pub(in crate::adapter) fn copy_strided(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { graph, rec, .. } = cx;
    let Op::CopyStrided {
        src,
        src_off,
        src_stride,
        dst,
        dst_off,
        dst_stride,
        rows,
        n,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::CopyStrided` here");
    };
    let eb = graph.desc(*src).dtype.dense_bytes(1).unwrap_or(4);
    let (rows_, n_) = (*rows as usize, *n as usize);
    let (so, ss, do_, ds) = (
        *src_off as usize,
        *src_stride as usize,
        *dst_off as usize,
        *dst_stride as usize,
    );
    // One compute dispatch when everything is u32-word aligned (f32 always; f16 when the
    // element counts are even) — the per-row copy loop recorded `rows` vkCmdCopyBuffer +
    // hazard checks per split op (thousands per prefill chunk), dwarfing the bytes moved.
    let word_ok = [so * eb, ss * eb, do_ * eb, ds * eb, n_ * eb]
        .iter()
        .all(|b| b % 4 == 0);
    if word_ok {
        rec.copy_strided(
            r(*src)?,
            r(*dst)?,
            rows_,
            n_ * eb / 4,
            so * eb / 4,
            ss * eb / 4,
            do_ * eb / 4,
            ds * eb / 4,
        );
    } else {
        for row in 0..rows_ {
            rec.copy(
                r(*src)?,
                (so + row * ss) * eb,
                r(*dst)?,
                (do_ + row * ds) * eb,
                n_ * eb,
            );
        }
    }
    Ok(())
}

/// Gated FFN activation: `act(gate) * up[+up_off]`. up_off (E2B per-layer slice) only
/// arises with Gelu (gemma); silu/sigmoid are always up_off==0. up_stride enables per-row
/// strided reads from a wider buffer (eliminates the CopyStrided dispatch per layer).
pub(in crate::adapter) fn gated_act(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { graph, rec, .. } = cx;
    let Op::GatedAct {
        gate,
        up,
        dst,
        rows,
        nff,
        act,
        up_off,
        up_stride,
        gate_stride,
        gate_block_width,
        swiglu_clamp,
        ..
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::GatedAct` here");
    };
    let n = *rows as usize * *nff as usize;
    let (g_, u_, y) = (r(*gate)?, r(*up)?, r(*dst)?);
    let eb = graph.desc(*up).dtype.dense_bytes(1).unwrap_or(4);
    match act {
        Activation::Silu => {
            // `silu_mul` reads the gate contiguously, so a strided gate (unlike the
            // Sigmoid arm's `mul_sigmoid`, which honors gate_stride/gate_block_width)
            // would be computed silently wrong — guard it like the up_off/up_stride cases.
            if *up_off != 0 || *up_stride != 0 {
                return Err(be(
                    "vulkan adapter: GatedAct Silu up_off/stride!=0 unsupported",
                ));
            }
            if *gate_stride != 0 || *gate_block_width != 0 {
                return Err(be(
                    "vulkan adapter: GatedAct Silu gate_stride/gate_block_width!=0 unsupported",
                ));
            }
            rec.silu_mul(g_, u_, y, n, *swiglu_clamp);
        }
        Activation::Sigmoid => {
            if *up_off != 0 || *up_stride != 0 {
                return Err(be(
                    "vulkan adapter: GatedAct Sigmoid up_off/stride!=0 unsupported",
                ));
            }
            if swiglu_clamp.is_some() {
                return Err(be(
                    "vulkan adapter: GatedAct Sigmoid swiglu_clamp unsupported",
                ));
            }
            rec.mul_sigmoid(
                u_,
                g_,
                y,
                n,
                *gate_stride as usize,
                *nff as usize,
                *gate_block_width as usize,
            );
        }
        Activation::Gelu => {
            // `gelu_mul_off` is the strided form, which pushes the clamp words as zero —
            // no GELU caller clamps (V4 is SiLU), so this stays a refusal rather than a
            // second clamped kernel variant nothing exercises.
            if swiglu_clamp.is_some() {
                return Err(be("vulkan adapter: GatedAct Gelu swiglu_clamp unsupported"));
            }
            rec.gelu_mul_off(
                g_,
                u_,
                *up_off as usize * eb,
                *up_stride as usize * eb,
                *nff as usize,
                *gate_stride as usize * eb,
                *nff as usize,
                (*gate_block_width as usize) * eb,
                y,
                n,
            );
        }
    }
    Ok(())
}

/// Combined [rows, 2*nff] gate|up buffer: one GEMV/GEMM produced the whole gu,
/// and this reads both halves per row.
pub(in crate::adapter) fn gated_act_fused(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::GatedActFused {
        gu,
        dst,
        rows,
        nff,
        act,
        swiglu_clamp,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::GatedActFused` here");
    };
    let (rows, nff) = (*rows as usize, *nff as usize);
    let (gu_, y) = (r(*gu)?, r(*dst)?);
    match act {
        Activation::Silu => rec.silu_mul_fused(gu_, y, rows, nff, *swiglu_clamp),
        Activation::Gelu => rec.gelu_mul_fused(gu_, y, rows, nff, *swiglu_clamp),
        Activation::Sigmoid => return Err(be("vulkan adapter: GatedActFused Sigmoid unsupported")),
    }
    Ok(())
}

/// Elementwise gemma logit softcap `y = cap·tanh(x/cap)` (in-place safe).
pub(in crate::adapter) fn softcap(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::Softcap { x, dst, cap, n } = op else {
        unreachable!("`lower_op` sends only `Op::Softcap` here");
    };
    rec.softcap(r(*x)?, r(*dst)?, *cap, *n as usize);
    Ok(())
}

pub(in crate::adapter) fn embed_gather(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { graph, rec, .. } = cx;
    let Op::EmbedGather {
        ids,
        table,
        dst,
        rows,
        ne,
        scale,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::EmbedGather` here");
    };
    let dt = graph.desc(*table).dtype;
    rec.embed_gather(
        dt,
        r(*table)?,
        r(*ids)?,
        r(*dst)?,
        *rows as usize,
        *ne as usize,
        *scale,
    )?;
    Ok(())
}

pub(in crate::adapter) fn gather_i32(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { graph, rec, .. } = cx;
    let Op::GatherI32 {
        ids,
        table,
        dst,
        rows,
        ne,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::GatherI32` here");
    };
    let dt = graph.desc(*table).dtype;
    if dt != infr_core::DType::I32 {
        return Err(be(format!(
            "vulkan adapter: Op::GatherI32 copies integers verbatim — its table must be \
             I32, got {dt:?}"
        )));
    }
    rec.gather_i32(r(*table)?, r(*ids)?, r(*dst)?, *rows as usize, *ne as usize);
    Ok(())
}
