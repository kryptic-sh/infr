//! `lower_op`'s arms for the gated FFN activations.

use super::*;

/// Whether the op immediately following a gated FFN activation at `op_idx` is a decode
/// `Op::Linear` (resident or fused-add) that reads `dst` via the `Q8_TAGS_DECODE` (`"mmv"`) memo
/// path.
fn next_linear_uses_decode_q8(
    be_: &VulkanBackend,
    graph: &Graph,
    fused_add: &HashMap<usize, (TensorId, TensorId)>,
    op_idx: usize,
    dst: TensorId,
    nff: usize,
) -> bool {
    let next_idx = op_idx + 1;
    let Some(Op::Linear {
        x,
        weight,
        m,
        in_f,
        out_f,
        w_off,
        ..
    }) = graph.ops.get(next_idx)
    else {
        return false;
    };
    if *x != dst || *m != 1 || *in_f as usize != nff {
        return false;
    }
    let is_fused_add = fused_add.contains_key(&next_idx);
    if is_fused_add && *w_off != 0 {
        return false;
    }
    let dt = graph.desc(*weight).dtype;
    decode_linear_uses_q8_memo(
        be_,
        graph,
        dt,
        *in_f as usize,
        *out_f as usize,
        *w_off as usize,
        is_fused_add,
    )
}

/// Gated FFN activation: `act(gate) * up[+up_off]`. up_off (E2B per-layer slice) only
/// arises with Gelu (gemma); silu/sigmoid are always up_off==0. up_stride enables per-row
/// strided reads from a wider buffer (eliminates the CopyStrided dispatch per layer).
pub(in crate::adapter) fn gated_act(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        be_,
        graph,
        op_idx,
        rec,
        fused_add,
        pool,
        mmv_memo,
        ..
    } = cx;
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
            let (rows_n, nff_n) = (*rows as usize, *nff as usize);
            let fuse_q8 = rows_n == 1
                && nff_n > 0
                && nff_n.is_multiple_of(32)
                && graph.desc(*gate).dtype == infr_core::DType::F32
                && graph.desc(*up).dtype == infr_core::DType::F32
                && graph.desc(*dst).dtype == infr_core::DType::F32
                && next_linear_uses_decode_q8(be_, graph, fused_add, op_idx, *dst, nff_n);
            if fuse_q8 {
                let Q8Act { qa, dact, sact } =
                    alloc_q8_pooled(pool, be_, 1, nff_n, Q8_TAGS_DECODE)?;
                rec.silu_mul_q8(
                    g_,
                    u_,
                    y,
                    pool[&qa].as_ref(),
                    pool[&dact].as_ref(),
                    pool[&sact].as_ref(),
                    n,
                    *swiglu_clamp,
                );
                *mmv_memo = Some((*dst, 1, nff_n, "mmv"));
            } else {
                rec.silu_mul(g_, u_, y, n, *swiglu_clamp);
            }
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
        Activation::ReluSquared => {
            // `relu2_mul` reads both buffers contiguously, as `silu_mul` does.
            if *up_off != 0 || *up_stride != 0 {
                return Err(be(
                    "vulkan adapter: GatedAct ReluSquared up_off/stride!=0 unsupported",
                ));
            }
            if *gate_stride != 0 || *gate_block_width != 0 {
                return Err(be(
                    "vulkan adapter: GatedAct ReluSquared gate_stride/gate_block_width!=0 \
                     unsupported",
                ));
            }
            if swiglu_clamp.is_some() {
                return Err(be(
                    "vulkan adapter: GatedAct ReluSquared swiglu_clamp unsupported",
                ));
            }
            rec.relu2_mul(g_, u_, y, n);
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
    let LowerCtx {
        be_,
        graph,
        op_idx,
        rec,
        fused_add,
        pool,
        mmv_memo,
        ..
    } = cx;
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
    let fuse_q8 = matches!(act, Activation::Silu | Activation::Gelu)
        && rows == 1
        && nff > 0
        && nff.is_multiple_of(32)
        && graph.desc(*gu).dtype == infr_core::DType::F32
        && graph.desc(*dst).dtype == infr_core::DType::F32
        && next_linear_uses_decode_q8(be_, graph, fused_add, op_idx, *dst, nff);
    match act {
        Activation::Silu if fuse_q8 => {
            let Q8Act { qa, dact, sact } = alloc_q8_pooled(pool, be_, 1, nff, Q8_TAGS_DECODE)?;
            rec.silu_mul_fused_q8(
                gu_,
                y,
                pool[&qa].as_ref(),
                pool[&dact].as_ref(),
                pool[&sact].as_ref(),
                rows,
                nff,
                *swiglu_clamp,
            );
            *mmv_memo = Some((*dst, 1, nff, "mmv"));
        }
        Activation::Gelu if fuse_q8 => {
            let Q8Act { qa, dact, sact } = alloc_q8_pooled(pool, be_, 1, nff, Q8_TAGS_DECODE)?;
            rec.gelu_mul_fused_q8(
                gu_,
                y,
                pool[&qa].as_ref(),
                pool[&dact].as_ref(),
                pool[&sact].as_ref(),
                rows,
                nff,
                *swiglu_clamp,
            );
            *mmv_memo = Some((*dst, 1, nff, "mmv"));
        }
        Activation::Silu => rec.silu_mul_fused(gu_, y, rows, nff, *swiglu_clamp),
        Activation::Gelu => rec.gelu_mul_fused(gu_, y, rows, nff, *swiglu_clamp),
        Activation::Sigmoid => return Err(be("vulkan adapter: GatedActFused Sigmoid unsupported")),
        Activation::ReluSquared => {
            if swiglu_clamp.is_some() {
                return Err(be(
                    "vulkan adapter: GatedActFused ReluSquared swiglu_clamp unsupported",
                ));
            }
            rec.relu2_mul_fused(gu_, y, rows, nff);
        }
    }
    Ok(())
}
