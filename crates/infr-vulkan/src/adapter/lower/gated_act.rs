//! `lower_op`'s arms for the gated FFN activations.

use super::*;
use crate::recorder::{ActBias, GateUp, Q8Out};

/// Gated FFN activation: `act(gate) * up[+up_off]`. up_off (E2B per-layer slice) only
/// arises with Gelu (gemma); silu/sigmoid are always up_off==0. up_stride enables per-row
/// strided reads from a wider buffer (eliminates the CopyStrided dispatch per layer).
pub(in crate::adapter) fn gated_act(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        be_,
        graph,
        bindings,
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
    let swiglu_clamp =
        crate::adapter::moe_fields::check_swiglu_clamp(*swiglu_clamp, *act, "GatedAct")?;
    let n = *rows as usize * *nff as usize;
    let (g_, u_, y) = (r(*gate)?, r(*up)?, r(*dst)?);
    let eb = dense_elem_bytes("Op::GatedAct", graph.desc(*up).dtype)?;
    match act {
        Activation::Silu => {
            if *up_off != 0 || *up_stride != 0 {
                return Err(be(
                    "vulkan adapter: GatedAct Silu up_off/stride!=0 unsupported",
                ));
            }
            let (rows_n, nff_n) = (*rows as usize, *nff as usize);
            let (g_stride, g_block) = (*gate_stride as usize, *gate_block_width as usize);
            if rows_n > 0
                && nff_n > 0
                && nff_n.is_multiple_of(32)
                && rows_n
                    .checked_mul(nff_n)
                    .is_some_and(|total| u32::try_from(total).is_ok())
                && graph.desc(*gate).dtype == infr_core::DType::F32
                && graph.desc(*up).dtype == infr_core::DType::F32
                && graph.desc(*dst).dtype == infr_core::DType::F32
                && let Some(consumer) = next_linear_q8_consumer(
                    be_, bindings, graph, fused_add, op_idx, *dst, rows_n, nff_n,
                )
            {
                let q8 = alloc_q8_pooled(pool, be_, consumer.alloc_rows, nff_n, consumer.tags)?;
                if let Some(lo_tags) = consumer.lo_tags {
                    let (qlo, slo) =
                        alloc_q8_lo_pooled(pool, be_, consumer.alloc_rows, nff_n, lo_tags)?;
                    if g_stride != 0 || g_block != 0 {
                        rec.silu_mul_q8_strided_lo(
                            g_,
                            u_,
                            y,
                            pool[&q8.qa].as_ref(),
                            pool[&q8.dact].as_ref(),
                            pool[&q8.sact].as_ref(),
                            pool[&qlo].as_ref(),
                            pool[&slo].as_ref(),
                            n,
                            nff_n,
                            g_stride,
                            g_block,
                            swiglu_clamp,
                        );
                    } else {
                        rec.silu_mul_q8_lo(
                            g_,
                            u_,
                            y,
                            pool[&q8.qa].as_ref(),
                            pool[&q8.dact].as_ref(),
                            pool[&q8.sact].as_ref(),
                            pool[&qlo].as_ref(),
                            pool[&slo].as_ref(),
                            n,
                            swiglu_clamp,
                        );
                    }
                    *mmv_memo = Some(MmvMemo::mmq(
                        *dst,
                        rows_n,
                        nff_n,
                        consumer.memo_tag,
                        q8.qa,
                        q8.dact,
                        q8.sact,
                        Some((qlo, slo)),
                    ));
                } else {
                    if g_stride != 0 || g_block != 0 {
                        rec.silu_mul_q8_strided(
                            g_,
                            u_,
                            y,
                            pool[&q8.qa].as_ref(),
                            pool[&q8.dact].as_ref(),
                            pool[&q8.sact].as_ref(),
                            n,
                            nff_n,
                            g_stride,
                            g_block,
                            swiglu_clamp,
                        );
                    } else {
                        rec.silu_mul_q8(
                            g_,
                            u_,
                            y,
                            pool[&q8.qa].as_ref(),
                            pool[&q8.dact].as_ref(),
                            pool[&q8.sact].as_ref(),
                            n,
                            swiglu_clamp,
                        );
                    }
                    *mmv_memo = Some(MmvMemo::q8(*dst, rows_n, nff_n, consumer.memo_tag, &q8));
                }
            } else if g_stride != 0 || g_block != 0 {
                rec.silu_mul_strided(g_, u_, y, n, nff_n, g_stride, g_block, swiglu_clamp);
            } else {
                rec.silu_mul(g_, u_, y, n, swiglu_clamp);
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
            let (rows_n, nff_n) = (*rows as usize, *nff as usize);
            if rows_n > 0
                && nff_n > 0
                && nff_n.is_multiple_of(32)
                && rows_n
                    .checked_mul(nff_n)
                    .is_some_and(|total| u32::try_from(total).is_ok())
                && graph.desc(*gate).dtype == infr_core::DType::F32
                && graph.desc(*up).dtype == infr_core::DType::F32
                && graph.desc(*dst).dtype == infr_core::DType::F32
                && let Some(consumer) = next_linear_q8_consumer(
                    be_, bindings, graph, fused_add, op_idx, *dst, rows_n, nff_n,
                )
                .filter(|c| c.lo_tags.is_none())
            {
                let q8 = alloc_q8_pooled(pool, be_, consumer.alloc_rows, nff_n, consumer.tags)?;
                rec.mul_sigmoid_q8(
                    u_,
                    g_,
                    y,
                    pool[&q8.qa].as_ref(),
                    pool[&q8.dact].as_ref(),
                    pool[&q8.sact].as_ref(),
                    n,
                    *gate_stride as usize,
                    nff_n,
                    *gate_block_width as usize,
                );
                *mmv_memo = Some(MmvMemo::q8(*dst, rows_n, nff_n, consumer.memo_tag, &q8));
            } else {
                rec.mul_sigmoid(
                    u_,
                    g_,
                    y,
                    n,
                    *gate_stride as usize,
                    nff_n,
                    *gate_block_width as usize,
                );
            }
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
        Activation::SwigluOai => {
            if *up_off != 0 || *up_stride != 0 {
                return Err(be(
                    "vulkan adapter: GatedAct SwigluOai up_off/stride!=0 unsupported",
                ));
            }
            if *gate_stride != 0 || *gate_block_width != 0 {
                return Err(be(
                    "vulkan adapter: GatedAct SwigluOai gate_stride/gate_block_width!=0 \
                     unsupported",
                ));
            }
            let (rows_n, nff_n) = (*rows as usize, *nff as usize);
            let bias = ActBias {
                gate: None,
                up: None,
                row_expert: None,
            };
            if rows_n > 0
                && nff_n > 0
                && nff_n.is_multiple_of(32)
                && rows_n
                    .checked_mul(nff_n)
                    .is_some_and(|total| u32::try_from(total).is_ok())
                && graph.desc(*gate).dtype == infr_core::DType::F32
                && graph.desc(*up).dtype == infr_core::DType::F32
                && graph.desc(*dst).dtype == infr_core::DType::F32
                && let Some(consumer) = next_linear_q8_consumer(
                    be_, bindings, graph, fused_add, op_idx, *dst, rows_n, nff_n,
                )
            {
                let q8 = alloc_q8_pooled(pool, be_, consumer.alloc_rows, nff_n, consumer.tags)?;
                if let Some(lo_tags) = consumer.lo_tags {
                    let (qlo, slo) =
                        alloc_q8_lo_pooled(pool, be_, consumer.alloc_rows, nff_n, lo_tags)?;
                    rec.swiglu_oai_mul_q8_lo(
                        GateUp::Split(g_, u_),
                        bias,
                        y,
                        Q8Out {
                            qa: pool[&q8.qa].as_ref(),
                            dact: pool[&q8.dact].as_ref(),
                            sact: pool[&q8.sact].as_ref(),
                        },
                        pool[&qlo].as_ref(),
                        pool[&slo].as_ref(),
                        rows_n,
                        nff_n,
                    )?;
                    *mmv_memo = Some(MmvMemo::mmq(
                        *dst,
                        rows_n,
                        nff_n,
                        consumer.memo_tag,
                        q8.qa,
                        q8.dact,
                        q8.sact,
                        Some((qlo, slo)),
                    ));
                } else {
                    rec.swiglu_oai_mul(
                        GateUp::Split(g_, u_),
                        bias,
                        y,
                        Some(Q8Out {
                            qa: pool[&q8.qa].as_ref(),
                            dact: pool[&q8.dact].as_ref(),
                            sact: pool[&q8.sact].as_ref(),
                        }),
                        rows_n,
                        nff_n,
                    )?;
                    *mmv_memo = Some(MmvMemo::q8(*dst, rows_n, nff_n, consumer.memo_tag, &q8));
                }
            } else {
                rec.swiglu_oai_mul(GateUp::Split(g_, u_), bias, y, None, rows_n, nff_n)?;
            }
        }
        Activation::Situ { beta, linear_beta } => {
            crate::adapter::moe_fields::check_situ_params(*act, "GatedAct")?;
            if *up_off != 0 || *up_stride != 0 {
                return Err(be(
                    "vulkan adapter: GatedAct Situ up_off/stride!=0 unsupported",
                ));
            }
            if swiglu_clamp.is_some() {
                return Err(be("vulkan adapter: GatedAct Situ swiglu_clamp unsupported"));
            }
            let (rows_n, nff_n) = (*rows as usize, *nff as usize);
            let (g_stride, g_block) = (*gate_stride as usize, *gate_block_width as usize);
            if rows_n > 0
                && nff_n > 0
                && nff_n.is_multiple_of(32)
                && rows_n
                    .checked_mul(nff_n)
                    .is_some_and(|total| u32::try_from(total).is_ok())
                && graph.desc(*gate).dtype == infr_core::DType::F32
                && graph.desc(*up).dtype == infr_core::DType::F32
                && graph.desc(*dst).dtype == infr_core::DType::F32
                && let Some(consumer) = next_linear_q8_consumer(
                    be_, bindings, graph, fused_add, op_idx, *dst, rows_n, nff_n,
                )
            {
                let q8 = alloc_q8_pooled(pool, be_, consumer.alloc_rows, nff_n, consumer.tags)?;
                if let Some(lo_tags) = consumer.lo_tags {
                    let (qlo, slo) =
                        alloc_q8_lo_pooled(pool, be_, consumer.alloc_rows, nff_n, lo_tags)?;
                    if g_stride != 0 || g_block != 0 {
                        rec.situ_mul_q8_strided_lo(
                            g_,
                            u_,
                            y,
                            pool[&q8.qa].as_ref(),
                            pool[&q8.dact].as_ref(),
                            pool[&q8.sact].as_ref(),
                            pool[&qlo].as_ref(),
                            pool[&slo].as_ref(),
                            n,
                            nff_n,
                            g_stride,
                            g_block,
                            *beta,
                            *linear_beta,
                        );
                    } else {
                        rec.situ_mul_q8_lo(
                            g_,
                            u_,
                            y,
                            pool[&q8.qa].as_ref(),
                            pool[&q8.dact].as_ref(),
                            pool[&q8.sact].as_ref(),
                            pool[&qlo].as_ref(),
                            pool[&slo].as_ref(),
                            n,
                            *beta,
                            *linear_beta,
                        );
                    }
                    *mmv_memo = Some(MmvMemo::mmq(
                        *dst,
                        rows_n,
                        nff_n,
                        consumer.memo_tag,
                        q8.qa,
                        q8.dact,
                        q8.sact,
                        Some((qlo, slo)),
                    ));
                } else {
                    if g_stride != 0 || g_block != 0 {
                        rec.situ_mul_q8_strided(
                            g_,
                            u_,
                            y,
                            pool[&q8.qa].as_ref(),
                            pool[&q8.dact].as_ref(),
                            pool[&q8.sact].as_ref(),
                            n,
                            nff_n,
                            g_stride,
                            g_block,
                            *beta,
                            *linear_beta,
                        );
                    } else {
                        rec.situ_mul_q8(
                            g_,
                            u_,
                            y,
                            pool[&q8.qa].as_ref(),
                            pool[&q8.dact].as_ref(),
                            pool[&q8.sact].as_ref(),
                            n,
                            *beta,
                            *linear_beta,
                        );
                    }
                    *mmv_memo = Some(MmvMemo::q8(*dst, rows_n, nff_n, consumer.memo_tag, &q8));
                }
            } else if g_stride != 0 || g_block != 0 {
                rec.situ_mul_strided(g_, u_, y, n, nff_n, g_stride, g_block, *beta, *linear_beta);
            } else {
                rec.situ_mul(g_, u_, y, n, *beta, *linear_beta);
            }
        }
        Activation::Gelu => {
            // `gelu_mul_off` is the strided form, which pushes the clamp words as zero —
            // no GELU caller clamps (V4 is SiLU), so this stays a refusal rather than a
            // second clamped kernel variant nothing exercises.
            if swiglu_clamp.is_some() {
                return Err(be("vulkan adapter: GatedAct Gelu swiglu_clamp unsupported"));
            }
            let (rows_n, nff_n) = (*rows as usize, *nff as usize);
            if rows_n > 0
                && nff_n > 0
                && nff_n.is_multiple_of(32)
                && rows_n
                    .checked_mul(nff_n)
                    .is_some_and(|total| u32::try_from(total).is_ok())
                && graph.desc(*gate).dtype == infr_core::DType::F32
                && graph.desc(*up).dtype == infr_core::DType::F32
                && graph.desc(*dst).dtype == infr_core::DType::F32
                && let Some(consumer) = next_linear_q8_consumer(
                    be_, bindings, graph, fused_add, op_idx, *dst, rows_n, nff_n,
                )
            {
                let q8 = alloc_q8_pooled(pool, be_, consumer.alloc_rows, nff_n, consumer.tags)?;
                if let Some(lo_tags) = consumer.lo_tags {
                    let (qlo, slo) =
                        alloc_q8_lo_pooled(pool, be_, consumer.alloc_rows, nff_n, lo_tags)?;
                    rec.gelu_mul_q8_lo(
                        g_,
                        u_,
                        *up_off as usize * eb,
                        *up_stride as usize * eb,
                        nff_n,
                        *gate_stride as usize * eb,
                        nff_n,
                        (*gate_block_width as usize) * eb,
                        y,
                        pool[&q8.qa].as_ref(),
                        pool[&q8.dact].as_ref(),
                        pool[&q8.sact].as_ref(),
                        pool[&qlo].as_ref(),
                        pool[&slo].as_ref(),
                        n,
                    );
                    *mmv_memo = Some(MmvMemo::mmq(
                        *dst,
                        rows_n,
                        nff_n,
                        consumer.memo_tag,
                        q8.qa,
                        q8.dact,
                        q8.sact,
                        Some((qlo, slo)),
                    ));
                } else {
                    rec.gelu_mul_q8(
                        g_,
                        u_,
                        *up_off as usize * eb,
                        *up_stride as usize * eb,
                        nff_n,
                        *gate_stride as usize * eb,
                        nff_n,
                        (*gate_block_width as usize) * eb,
                        y,
                        pool[&q8.qa].as_ref(),
                        pool[&q8.dact].as_ref(),
                        pool[&q8.sact].as_ref(),
                        n,
                    );
                    *mmv_memo = Some(MmvMemo::q8(*dst, rows_n, nff_n, consumer.memo_tag, &q8));
                }
            } else {
                rec.gelu_mul_off(
                    g_,
                    u_,
                    *up_off as usize * eb,
                    *up_stride as usize * eb,
                    nff_n,
                    *gate_stride as usize * eb,
                    nff_n,
                    (*gate_block_width as usize) * eb,
                    y,
                    n,
                );
            }
        }
        Activation::GeluErf => {
            if swiglu_clamp.is_some() {
                return Err(be(
                    "vulkan adapter: GatedAct GeluErf swiglu_clamp unsupported",
                ));
            }
            let (rows_n, nff_n) = (*rows as usize, *nff as usize);
            if rows_n > 0
                && nff_n > 0
                && nff_n.is_multiple_of(32)
                && rows_n
                    .checked_mul(nff_n)
                    .is_some_and(|total| u32::try_from(total).is_ok())
                && graph.desc(*gate).dtype == infr_core::DType::F32
                && graph.desc(*up).dtype == infr_core::DType::F32
                && graph.desc(*dst).dtype == infr_core::DType::F32
                && let Some(consumer) = next_linear_q8_consumer(
                    be_, bindings, graph, fused_add, op_idx, *dst, rows_n, nff_n,
                )
            {
                let q8 = alloc_q8_pooled(pool, be_, consumer.alloc_rows, nff_n, consumer.tags)?;
                if let Some(lo_tags) = consumer.lo_tags {
                    let (qlo, slo) =
                        alloc_q8_lo_pooled(pool, be_, consumer.alloc_rows, nff_n, lo_tags)?;
                    rec.gelu_erf_mul_q8_lo(
                        g_,
                        u_,
                        *up_off as usize * eb,
                        *up_stride as usize * eb,
                        nff_n,
                        *gate_stride as usize * eb,
                        nff_n,
                        (*gate_block_width as usize) * eb,
                        y,
                        pool[&q8.qa].as_ref(),
                        pool[&q8.dact].as_ref(),
                        pool[&q8.sact].as_ref(),
                        pool[&qlo].as_ref(),
                        pool[&slo].as_ref(),
                        n,
                    );
                    *mmv_memo = Some(MmvMemo::mmq(
                        *dst,
                        rows_n,
                        nff_n,
                        consumer.memo_tag,
                        q8.qa,
                        q8.dact,
                        q8.sact,
                        Some((qlo, slo)),
                    ));
                } else {
                    rec.gelu_erf_mul_q8(
                        g_,
                        u_,
                        *up_off as usize * eb,
                        *up_stride as usize * eb,
                        nff_n,
                        *gate_stride as usize * eb,
                        nff_n,
                        (*gate_block_width as usize) * eb,
                        y,
                        pool[&q8.qa].as_ref(),
                        pool[&q8.dact].as_ref(),
                        pool[&q8.sact].as_ref(),
                        n,
                    );
                    *mmv_memo = Some(MmvMemo::q8(*dst, rows_n, nff_n, consumer.memo_tag, &q8));
                }
            } else {
                rec.gelu_erf_mul_off(
                    g_,
                    u_,
                    *up_off as usize * eb,
                    *up_stride as usize * eb,
                    nff_n,
                    *gate_stride as usize * eb,
                    nff_n,
                    (*gate_block_width as usize) * eb,
                    y,
                    n,
                );
            }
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
        bindings,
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
    let swiglu_clamp =
        crate::adapter::moe_fields::check_swiglu_clamp(*swiglu_clamp, *act, "GatedActFused")?;
    let (rows, nff) = (*rows as usize, *nff as usize);
    let (gu_, y) = (r(*gu)?, r(*dst)?);
    let q8_consumer = if matches!(
        act,
        Activation::Silu
            | Activation::Gelu
            | Activation::GeluErf
            | Activation::SwigluOai
            | Activation::Situ { .. }
    ) && rows > 0
        && nff > 0
        && nff.is_multiple_of(32)
        && rows
            .checked_mul(nff)
            .is_some_and(|total| u32::try_from(total).is_ok())
        && graph.desc(*gu).dtype == infr_core::DType::F32
        && graph.desc(*dst).dtype == infr_core::DType::F32
    {
        next_linear_q8_consumer(be_, bindings, graph, fused_add, op_idx, *dst, rows, nff)
    } else {
        None
    };
    match (act, q8_consumer) {
        (Activation::Silu, Some(consumer)) => {
            let q8 = alloc_q8_pooled(pool, be_, consumer.alloc_rows, nff, consumer.tags)?;
            if let Some(lo_tags) = consumer.lo_tags {
                let (qlo, slo) = alloc_q8_lo_pooled(pool, be_, consumer.alloc_rows, nff, lo_tags)?;
                rec.silu_mul_fused_q8_lo(
                    gu_,
                    y,
                    pool[&q8.qa].as_ref(),
                    pool[&q8.dact].as_ref(),
                    pool[&q8.sact].as_ref(),
                    pool[&qlo].as_ref(),
                    pool[&slo].as_ref(),
                    rows,
                    nff,
                    swiglu_clamp,
                );
                *mmv_memo = Some(MmvMemo::mmq(
                    *dst,
                    rows,
                    nff,
                    consumer.memo_tag,
                    q8.qa,
                    q8.dact,
                    q8.sact,
                    Some((qlo, slo)),
                ));
            } else {
                rec.silu_mul_fused_q8(
                    gu_,
                    y,
                    pool[&q8.qa].as_ref(),
                    pool[&q8.dact].as_ref(),
                    pool[&q8.sact].as_ref(),
                    rows,
                    nff,
                    swiglu_clamp,
                );
                *mmv_memo = Some(MmvMemo::q8(*dst, rows, nff, consumer.memo_tag, &q8));
            }
        }
        (Activation::Gelu, Some(consumer)) => {
            let q8 = alloc_q8_pooled(pool, be_, consumer.alloc_rows, nff, consumer.tags)?;
            if let Some(lo_tags) = consumer.lo_tags {
                let (qlo, slo) = alloc_q8_lo_pooled(pool, be_, consumer.alloc_rows, nff, lo_tags)?;
                rec.gelu_mul_fused_q8_lo(
                    gu_,
                    y,
                    pool[&q8.qa].as_ref(),
                    pool[&q8.dact].as_ref(),
                    pool[&q8.sact].as_ref(),
                    pool[&qlo].as_ref(),
                    pool[&slo].as_ref(),
                    rows,
                    nff,
                    swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
                );
                *mmv_memo = Some(MmvMemo::mmq(
                    *dst,
                    rows,
                    nff,
                    consumer.memo_tag,
                    q8.qa,
                    q8.dact,
                    q8.sact,
                    Some((qlo, slo)),
                ));
            } else {
                rec.gelu_mul_fused_q8(
                    gu_,
                    y,
                    pool[&q8.qa].as_ref(),
                    pool[&q8.dact].as_ref(),
                    pool[&q8.sact].as_ref(),
                    rows,
                    nff,
                    swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
                );
                *mmv_memo = Some(MmvMemo::q8(*dst, rows, nff, consumer.memo_tag, &q8));
            }
        }
        (Activation::Silu, None) => rec.silu_mul_fused(gu_, y, rows, nff, swiglu_clamp),
        (Activation::Gelu, None) => rec.gelu_mul_fused(
            gu_,
            y,
            rows,
            nff,
            swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
        ),
        (Activation::Sigmoid, _) => {
            return Err(be("vulkan adapter: GatedActFused Sigmoid unsupported"));
        }
        (Activation::SwigluOai, Some(consumer)) => {
            let q8 = alloc_q8_pooled(pool, be_, consumer.alloc_rows, nff, consumer.tags)?;
            let bias = ActBias {
                gate: None,
                up: None,
                row_expert: None,
            };
            if let Some(lo_tags) = consumer.lo_tags {
                let (qlo, slo) = alloc_q8_lo_pooled(pool, be_, consumer.alloc_rows, nff, lo_tags)?;
                rec.swiglu_oai_mul_q8_lo(
                    GateUp::Fused(gu_),
                    bias,
                    y,
                    Q8Out {
                        qa: pool[&q8.qa].as_ref(),
                        dact: pool[&q8.dact].as_ref(),
                        sact: pool[&q8.sact].as_ref(),
                    },
                    pool[&qlo].as_ref(),
                    pool[&slo].as_ref(),
                    rows,
                    nff,
                )?;
                *mmv_memo = Some(MmvMemo::mmq(
                    *dst,
                    rows,
                    nff,
                    consumer.memo_tag,
                    q8.qa,
                    q8.dact,
                    q8.sact,
                    Some((qlo, slo)),
                ));
            } else {
                rec.swiglu_oai_mul(
                    GateUp::Fused(gu_),
                    bias,
                    y,
                    Some(Q8Out {
                        qa: pool[&q8.qa].as_ref(),
                        dact: pool[&q8.dact].as_ref(),
                        sact: pool[&q8.sact].as_ref(),
                    }),
                    rows,
                    nff,
                )?;
                *mmv_memo = Some(MmvMemo::q8(*dst, rows, nff, consumer.memo_tag, &q8));
            }
        }
        (Activation::SwigluOai, None) => rec.swiglu_oai_mul(
            GateUp::Fused(gu_),
            ActBias {
                gate: None,
                up: None,
                row_expert: None,
            },
            y,
            None,
            rows,
            nff,
        )?,
        (Activation::Situ { beta, linear_beta }, Some(consumer)) => {
            crate::adapter::moe_fields::check_situ_params(*act, "GatedActFused")?;
            if swiglu_clamp.is_some() {
                return Err(be(
                    "vulkan adapter: GatedActFused Situ swiglu_clamp unsupported",
                ));
            }
            let q8 = alloc_q8_pooled(pool, be_, consumer.alloc_rows, nff, consumer.tags)?;
            if let Some(lo_tags) = consumer.lo_tags {
                let (qlo, slo) = alloc_q8_lo_pooled(pool, be_, consumer.alloc_rows, nff, lo_tags)?;
                rec.situ_mul_fused_q8_lo(
                    gu_,
                    y,
                    pool[&q8.qa].as_ref(),
                    pool[&q8.dact].as_ref(),
                    pool[&q8.sact].as_ref(),
                    pool[&qlo].as_ref(),
                    pool[&slo].as_ref(),
                    rows,
                    nff,
                    *beta,
                    *linear_beta,
                );
                *mmv_memo = Some(MmvMemo::mmq(
                    *dst,
                    rows,
                    nff,
                    consumer.memo_tag,
                    q8.qa,
                    q8.dact,
                    q8.sact,
                    Some((qlo, slo)),
                ));
            } else {
                rec.situ_mul_fused_q8(
                    gu_,
                    y,
                    pool[&q8.qa].as_ref(),
                    pool[&q8.dact].as_ref(),
                    pool[&q8.sact].as_ref(),
                    rows,
                    nff,
                    *beta,
                    *linear_beta,
                );
                *mmv_memo = Some(MmvMemo::q8(*dst, rows, nff, consumer.memo_tag, &q8));
            }
        }
        (Activation::Situ { beta, linear_beta }, None) => {
            crate::adapter::moe_fields::check_situ_params(*act, "GatedActFused")?;
            if swiglu_clamp.is_some() {
                return Err(be(
                    "vulkan adapter: GatedActFused Situ swiglu_clamp unsupported",
                ));
            }
            rec.situ_mul_fused(gu_, y, rows, nff, *beta, *linear_beta);
        }
        (Activation::ReluSquared, _) => {
            if swiglu_clamp.is_some() {
                return Err(be(
                    "vulkan adapter: GatedActFused ReluSquared swiglu_clamp unsupported",
                ));
            }
            rec.relu2_mul_fused(gu_, y, rows, nff);
        }
        (Activation::GeluErf, Some(consumer)) => {
            let q8 = alloc_q8_pooled(pool, be_, consumer.alloc_rows, nff, consumer.tags)?;
            if let Some(lo_tags) = consumer.lo_tags {
                let (qlo, slo) = alloc_q8_lo_pooled(pool, be_, consumer.alloc_rows, nff, lo_tags)?;
                rec.gelu_erf_mul_fused_q8_lo(
                    gu_,
                    y,
                    pool[&q8.qa].as_ref(),
                    pool[&q8.dact].as_ref(),
                    pool[&q8.sact].as_ref(),
                    pool[&qlo].as_ref(),
                    pool[&slo].as_ref(),
                    rows,
                    nff,
                    swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
                );
                *mmv_memo = Some(MmvMemo::mmq(
                    *dst,
                    rows,
                    nff,
                    consumer.memo_tag,
                    q8.qa,
                    q8.dact,
                    q8.sact,
                    Some((qlo, slo)),
                ));
            } else {
                rec.gelu_erf_mul_fused_q8(
                    gu_,
                    y,
                    pool[&q8.qa].as_ref(),
                    pool[&q8.dact].as_ref(),
                    pool[&q8.sact].as_ref(),
                    rows,
                    nff,
                    swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
                );
                *mmv_memo = Some(MmvMemo::q8(*dst, rows, nff, consumer.memo_tag, &q8));
            }
        }
        (Activation::GeluErf, None) => rec.gelu_erf_mul_fused(
            gu_,
            y,
            rows,
            nff,
            swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
        ),
    }
    Ok(())
}
