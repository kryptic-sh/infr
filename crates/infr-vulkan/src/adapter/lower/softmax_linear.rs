//! `lower_op`'s arm for `Op::SoftmaxLinear`.

use super::*;
use crate::adapter::linear_route::with_padded_dst;

/// DiffusionGemma's fused self-conditioning softmax and `sc_embT` GEMM (`Op::SoftmaxLinear`):
/// one dispatch of the wide float FMA tile on an f16 weight with `-DSC_SOFT`
/// (`native_gemm_fma.comp` `-DWIDE -DFMT_F16 -DSC_SOFT`), which applies `exp(x·scale − max) / z`
/// to each activation as it is loaded, plus one `splitk_reduce` pass when the plan splits k.
/// Refuses a shape or weight [`sc_softmax_linear_plan`](crate::adapter::sc_softmax_linear_plan)
/// does not cover — `Backend::sc_softmax_linear` answers the same, so the runner only builds the
/// op where this lowers.
pub(in crate::adapter) fn softmax_linear(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        be_,
        graph,
        rec,
        pool,
        wsub,
        ..
    } = cx;
    infr_core::graph::check_softmax_linear(graph, op).map_err(|e| be(format!("vulkan {e}")))?;
    let Op::SoftmaxLinear {
        x,
        weight,
        max,
        z,
        dst,
        scale_buf,
        rows,
        vocab,
        ne,
        ..
    } = *op
    else {
        unreachable!("`lower_op` sends only `Op::SoftmaxLinear` here");
    };
    let (rows, vocab, ne) = (rows as usize, vocab as usize, ne as usize);
    let dt = graph.desc(weight).dtype;
    if dt != infr_core::DType::F16 {
        return Err(be(format!(
            "vulkan adapter: Op::SoftmaxLinear on a {dt:?} weight — only the f16 soft-embedding \
             weight has the fused softmax GEMM build"
        )));
    }
    let Some(scale_buf) = scale_buf else {
        return Err(be(
            "vulkan adapter: Op::SoftmaxLinear needs `scale_buf` — its temperature divisor is \
             read from the per-step 1-element buffer, not baked into the plan",
        ));
    };
    if wsub.is_some() {
        return Err(be(
            "vulkan adapter: Op::SoftmaxLinear on a streamed weight — the fused tile reads a \
             resident (or pool-resident) f16 weight by address",
        ));
    }
    let w_addr = r(weight)?.device_addr().ok_or_else(|| {
        be("vulkan adapter: Op::SoftmaxLinear weight without a 64-bit device address")
    })?;
    let Some((bn, splits)) = crate::adapter::sc_softmax_linear_plan(be_, rows, vocab, ne) else {
        return Err(be(format!(
            "vulkan adapter: Op::SoftmaxLinear has no fused build for this device or shape \
             (rows={rows}, vocab={vocab}, ne={ne}) — the runner builds it only where \
             Backend::sc_softmax_linear answers true"
        )));
    };
    let (xb, mb, zb, sb, y) = (r(x)?, r(max)?, r(z)?, r(scale_buf)?, r(dst)?);
    with_padded_dst(be_, graph, rec, &dst, y, rows, ne, pool, |pool, out| {
        if splits > 1 {
            let mpad = rows.div_ceil(64) * 64;
            let pk = pooled(pool, be_, "kq_splitk_part", splits * mpad * ne * 4)?;
            rec.matmul_fma_wide_sc_splitk_at(
                bn,
                xb,
                mb,
                zb,
                sb,
                w_addr,
                0,
                pool[&pk].as_ref(),
                out,
                rows,
                vocab,
                ne,
                splits,
            );
        } else {
            rec.matmul_fma_wide_sc_at(bn, xb, mb, zb, sb, w_addr, 0, out, rows, vocab, ne);
        }
        Ok(())
    })
}
