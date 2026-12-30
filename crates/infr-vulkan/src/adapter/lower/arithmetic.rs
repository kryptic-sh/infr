//! `lower_op`'s arms for row arithmetic: sums, products, scaling, softcap and the Hadamard
//! rotation.

use super::*;

pub(in crate::adapter) fn add(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        op_idx, rec, folds, ..
    } = cx;
    let Op::Add { a, b, dst, n } = op else {
        unreachable!("`lower_op` sends only `Op::Add` here");
    };
    if matches!(folds.fold(op_idx), Some(exl3_linear::Fold::Skip)) {
        return Ok(());
    }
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
        bindings,
        folds,
        op_idx,
        rec,
        fused_add,
        pool,
        mmv_memo,
        ..
    } = cx;
    let (x, signs, dst, rows, n, block, inverse, perm) = match op {
        Op::Hadamard {
            x,
            signs,
            dst,
            rows,
            n,
            block,
            inverse,
        } => (*x, *signs, *dst, *rows, *n, *block, *inverse, None),
        Op::HadamardPerm {
            x,
            signs,
            dst,
            rows,
            n,
            block,
            inverse,
            hd,
            nk,
            rep,
        } => (
            *x,
            *signs,
            *dst,
            *rows,
            *n,
            *block,
            *inverse,
            Some(infr_core::graph::HadamardPerm {
                hd: *hd,
                nk: *nk,
                rep: *rep,
            }),
        ),
        _ => unreachable!("`lower_op` sends only a hadamard op here"),
    };
    // The rotation of an EXL3 decode projection the fused GEMV applies itself.
    if matches!(folds.fold(op_idx), Some(exl3_linear::Fold::Skip)) {
        return Ok(());
    }
    infr_core::graph::check_hadamard(graph, op).map_err(|e| be(format!("vulkan {e}")))?;
    let (rows_n, n_n, block_n) = (rows as usize, n as usize, block as usize);
    let (_, q8_spv, _, q8_params) = Recorder::hadamard_build(be_, block_n, true);
    if rows_n > 0
        && block_n >= 32
        && n_n > 0
        && n_n.is_multiple_of(32)
        && rows_n
            .checked_mul(n_n)
            .is_some_and(|t| u32::try_from(t).is_ok())
        && q8_params.is_some_and(|p| be_.admits(q8_spv, crate::spec::Shape::Params(p)))
        && graph.desc(x).dtype == infr_core::DType::F32
        && graph.desc(dst).dtype == infr_core::DType::F32
        && let Some(consumer) =
            next_linear_q8_consumer(be_, bindings, graph, fused_add, op_idx, dst, rows_n, n_n)
                .filter(|c| c.lo_tags.is_none())
    {
        let q8 = alloc_q8_pooled(pool, be_, consumer.alloc_rows, n_n, consumer.tags)?;
        rec.hadamard_q8(
            r(x)?,
            r(signs)?,
            r(dst)?,
            pool[&q8.qa].as_ref(),
            pool[&q8.dact].as_ref(),
            pool[&q8.sact].as_ref(),
            rows_n,
            n_n,
            block_n,
            inverse,
            perm,
        )?;
        *mmv_memo = Some(MmvMemo::q8(dst, rows_n, n_n, consumer.memo_tag, &q8));
        return Ok(());
    }
    rec.hadamard(
        r(x)?,
        r(signs)?,
        r(dst)?,
        rows_n,
        n_n,
        block_n,
        inverse,
        perm,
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
    let (sdt, ddt) = (graph.desc(*x).dtype, graph.desc(*dst).dtype);
    if sdt != ddt {
        return Err(be(format!(
            "vulkan adapter: Op::Scale {sdt:?}→{ddt:?} requires matching dtypes"
        )));
    }
    let eb = dense_elem_bytes("Op::Scale", ddt)?;
    // recorder `scale` is in place on its buffer; copy x→dst first if they differ.
    if x != dst {
        rec.copy(r(*x)?, 0, r(*dst)?, 0, n * eb);
    }
    rec.scale(r(*dst)?, *s, n);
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

/// Elementwise SiLU activation `y = x / (1 + exp(-x))` (in-place safe).
pub(in crate::adapter) fn silu(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::Silu { x, dst, n } = op else {
        unreachable!("`lower_op` sends only `Op::Silu` here");
    };
    rec.silu(r(*x)?, r(*dst)?, *n);
    Ok(())
}

/// Elementwise squared ReLU activation `y = max(x, 0)^2` (in-place safe).
pub(in crate::adapter) fn relu_squared(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::ReluSquared { x, dst, n } = op else {
        unreachable!("`lower_op` sends only `Op::ReluSquared` here");
    };
    rec.relu_squared(r(*x)?, r(*dst)?, *n);
    Ok(())
}

/// Elementwise GELU tanh-approx activation (`Op::Gelu`, in-place safe). Fuses Q8 activation
/// quantization (`gelu_q8`) when the immediately following `Op::Linear` consumes a Q8 memo over
/// `dst`.
pub(in crate::adapter) fn gelu(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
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
    let Op::Gelu { x, dst, n } = op else {
        unreachable!("`lower_op` sends only `Op::Gelu` here");
    };
    let (x_buf, dst_buf) = (r(*x)?, r(*dst)?);
    if let Some(Op::Linear { x: lx, m, in_f, .. }) = graph.ops.get(op_idx + 1) {
        let (rows_n, dim_n) = (*m as usize, *in_f as usize);
        if *lx == *dst
            && rows_n > 0
            && dim_n > 0
            && dim_n.is_multiple_of(32)
            && rows_n.checked_mul(dim_n) == Some(*n as usize)
            && graph.desc(*x).dtype == infr_core::DType::F32
            && graph.desc(*dst).dtype == infr_core::DType::F32
            && let Some(consumer) = next_linear_q8_consumer(
                be_, bindings, graph, fused_add, op_idx, *dst, rows_n, dim_n,
            )
            .filter(|c| c.lo_tags.is_none())
        {
            let q8 = alloc_q8_pooled(pool, be_, consumer.alloc_rows, dim_n, consumer.tags)?;
            rec.gelu_q8(
                x_buf,
                dst_buf,
                pool[&q8.qa].as_ref(),
                pool[&q8.dact].as_ref(),
                pool[&q8.sact].as_ref(),
                *n as usize,
            );
            *mmv_memo = Some(MmvMemo::q8(*dst, rows_n, dim_n, consumer.memo_tag, &q8));
            return Ok(());
        }
    }
    rec.gelu(x_buf, dst_buf, *n);
    Ok(())
}

/// Elementwise exact GELU activation (`Op::GeluErf`, in-place safe). Fuses Q8 activation
/// quantization (`gelu_erf_q8`) when the immediately following `Op::Linear` consumes a Q8 memo
/// over `dst`.
pub(in crate::adapter) fn gelu_erf(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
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
    let Op::GeluErf { x, dst, n } = op else {
        unreachable!("`lower_op` sends only `Op::GeluErf` here");
    };
    let (x_buf, dst_buf) = (r(*x)?, r(*dst)?);
    if let Some(Op::Linear { x: lx, m, in_f, .. }) = graph.ops.get(op_idx + 1) {
        let (rows_n, dim_n) = (*m as usize, *in_f as usize);
        if *lx == *dst
            && rows_n > 0
            && dim_n > 0
            && dim_n.is_multiple_of(32)
            && rows_n.checked_mul(dim_n) == Some(*n as usize)
            && graph.desc(*x).dtype == infr_core::DType::F32
            && graph.desc(*dst).dtype == infr_core::DType::F32
            && let Some(consumer) = next_linear_q8_consumer(
                be_, bindings, graph, fused_add, op_idx, *dst, rows_n, dim_n,
            )
            .filter(|c| c.lo_tags.is_none())
        {
            let q8 = alloc_q8_pooled(pool, be_, consumer.alloc_rows, dim_n, consumer.tags)?;
            rec.gelu_erf_q8(
                x_buf,
                dst_buf,
                pool[&q8.qa].as_ref(),
                pool[&q8.dact].as_ref(),
                pool[&q8.sact].as_ref(),
                *n as usize,
            );
            *mmv_memo = Some(MmvMemo::q8(*dst, rows_n, dim_n, consumer.memo_tag, &q8));
            return Ok(());
        }
    }
    rec.gelu_erf(x_buf, dst_buf, *n);
    Ok(())
}

/// Elementwise xIELU activation (`apertus`, `Op::Xielu`, in-place safe). Fuses Q8 activation
/// quantization (`xielu_q8`) when the immediately following `Op::Linear` consumes a Q8 memo over
/// `dst`.
pub(in crate::adapter) fn xielu(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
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
    let Op::Xielu {
        x,
        dst,
        n,
        alpha_n,
        alpha_p,
        beta,
        eps,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::Xielu` here");
    };
    let (x_buf, dst_buf) = (r(*x)?, r(*dst)?);
    if let Some(Op::Linear { x: lx, m, in_f, .. }) = graph.ops.get(op_idx + 1) {
        let (rows_n, dim_n) = (*m as usize, *in_f as usize);
        if *lx == *dst
            && rows_n > 0
            && dim_n > 0
            && dim_n.is_multiple_of(32)
            && rows_n.checked_mul(dim_n) == Some(*n as usize)
            && graph.desc(*x).dtype == infr_core::DType::F32
            && graph.desc(*dst).dtype == infr_core::DType::F32
            && let Some(consumer) = next_linear_q8_consumer(
                be_, bindings, graph, fused_add, op_idx, *dst, rows_n, dim_n,
            )
            .filter(|c| c.lo_tags.is_none())
        {
            let q8 = alloc_q8_pooled(pool, be_, consumer.alloc_rows, dim_n, consumer.tags)?;
            rec.xielu_q8(
                x_buf,
                dst_buf,
                pool[&q8.qa].as_ref(),
                pool[&q8.dact].as_ref(),
                pool[&q8.sact].as_ref(),
                *n,
                *alpha_n,
                *alpha_p,
                *beta,
                *eps,
            );
            *mmv_memo = Some(MmvMemo::q8(*dst, rows_n, dim_n, consumer.memo_tag, &q8));
            return Ok(());
        }
    }
    rec.xielu(x_buf, dst_buf, *n, *alpha_n, *alpha_p, *beta, *eps);
    Ok(())
}

/// Per-row Gaussian top-k activation sparsity (`Op::GaussianTopk`, in-place safe).
pub(in crate::adapter) fn gaussian_topk(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { graph, rec, .. } = cx;
    let Op::GaussianTopk {
        x,
        dst,
        rows,
        dim,
        std_mul,
    } = *op
    else {
        unreachable!("`lower_op` sends only `Op::GaussianTopk` here");
    };
    if dim < 2 || !std_mul.is_finite() {
        return Err(be(format!(
            "vulkan Op::GaussianTopk: dim ({dim}) must be >= 2 and std_mul ({std_mul}) must be finite"
        )));
    }
    let total = (rows as usize).checked_mul(dim as usize).ok_or_else(|| {
        be(format!(
            "vulkan Op::GaussianTopk: shape overflow ({rows} x {dim})"
        ))
    })?;
    if graph.desc(x).numel() < total || graph.desc(dst).numel() < total {
        return Err(be(format!(
            "vulkan Op::GaussianTopk: operand buffer too small for {rows}x{dim}"
        )));
    }
    rec.gaussian_topk(r(x)?, r(dst)?, rows, dim, std_mul)
}
