//! `lower_op`'s arms for comb-free / gated hyper-connections (`Op::HyperConnectPreGated`,
//! `Op::HyperConnectPostGated`, `Op::HyperConnectMixIndep`, `Op::HyperConnectPostIndep`) and
//! per-layer n-gram hash embedding gates (`Op::PleGate`).

use super::*;

fn hyper_check_hc(hc: u32, op: &str) -> Result<()> {
    if !(1..=infr_core::graph::HYPER_CONNECT_MAX_MULT).contains(&hc) {
        return Err(be(format!(
            "{op}: hc_mult {hc} is outside 1..={}",
            infr_core::graph::HYPER_CONNECT_MAX_MULT
        )));
    }
    Ok(())
}

pub(in crate::adapter) fn hyper_connect_pre_gated(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::HyperConnectPreGated {
        x,
        gate,
        dst,
        rows,
        hc,
        n_embd,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::HyperConnectPreGated` here");
    };
    if *hc < 1 {
        return Err(be("vulkan Op::HyperConnectPreGated: hc must be >= 1"));
    }
    rec.hyper_pre_gated(r(*x)?, r(*gate)?, r(*dst)?, *rows, *hc, *n_embd)
}

pub(in crate::adapter) fn hyper_connect_post_gated(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::HyperConnectPostGated {
        x,
        residual,
        inject,
        dst,
        rows,
        hc,
        n_embd,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::HyperConnectPostGated` here");
    };
    if *hc < 1 {
        return Err(be("vulkan Op::HyperConnectPostGated: hc must be >= 1"));
    }
    rec.hyper_post_indep(
        r(*x)?,
        r(*residual)?,
        r(*inject)?,
        r(*dst)?,
        *rows,
        *hc,
        *n_embd,
        true,
    )
}

pub(in crate::adapter) fn hyper_connect_mix_indep(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::HyperConnectMixIndep {
        mixes,
        scale,
        base,
        pre,
        post,
        rows,
        hc,
        eps,
        magnitude,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::HyperConnectMixIndep` here");
    };
    hyper_check_hc(*hc, "vulkan Op::HyperConnectMixIndep")?;
    rec.hyper_mix_indep(
        r(*mixes)?,
        r(*scale)?,
        r(*base)?,
        r(*pre)?,
        r(*post)?,
        *rows,
        *hc,
        *eps,
        *magnitude,
    )
}

pub(in crate::adapter) fn hyper_connect_post_indep(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::HyperConnectPostIndep {
        x,
        residual,
        post,
        dst,
        rows,
        hc,
        n_embd,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::HyperConnectPostIndep` here");
    };
    hyper_check_hc(*hc, "vulkan Op::HyperConnectPostIndep")?;
    rec.hyper_post_indep(
        r(*x)?,
        r(*residual)?,
        r(*post)?,
        r(*dst)?,
        *rows,
        *hc,
        *n_embd,
        false,
    )
}

pub(in crate::adapter) fn ple_gate(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::PleGate {
        key,
        query,
        value,
        hc_scale,
        valid,
        dst,
        rows,
        hc,
        n_embd,
        copysign,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::PleGate` here");
    };
    if *hc < 1 || *n_embd < 1 {
        return Err(be(format!(
            "vulkan Op::PleGate: hc ({hc}) and n_embd ({n_embd}) must be >= 1"
        )));
    }
    let hs = hc_scale.map(r).transpose()?;
    let val = valid.map(r).transpose()?;
    rec.ple_gate(
        r(*key)?,
        r(*query)?,
        r(*value)?,
        hs,
        val,
        r(*dst)?,
        *rows,
        *hc,
        *n_embd,
        *copysign,
    )
}

pub(in crate::adapter) fn attn_res(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { graph, rec, .. } = cx;
    let Op::AttnRes {
        bank,
        cur,
        score_w,
        dst,
        rows,
        n_ckpt,
        n_embd,
        eps,
    } = *op
    else {
        unreachable!("`lower_op` sends only `Op::AttnRes` here");
    };
    let (rows_n, ckpt_n, ne_n) = (rows as usize, n_ckpt as usize, n_embd as usize);
    if ckpt_n < 1 || ne_n < 1 {
        return Err(be(format!(
            "vulkan Op::AttnRes: n_ckpt ({n_ckpt}) and n_embd ({n_embd}) must be >= 1"
        )));
    }
    let need_bank = ckpt_n
        .checked_mul(rows_n)
        .and_then(|n| n.checked_mul(ne_n))
        .ok_or_else(|| be("vulkan Op::AttnRes: size overflow"))?;
    let need_cur = rows_n
        .checked_mul(ne_n)
        .ok_or_else(|| be("vulkan Op::AttnRes: size overflow"))?;
    if graph.desc(bank).numel() < need_bank
        || graph.desc(cur).numel() < need_cur
        || graph.desc(score_w).numel() < ne_n
        || graph.desc(dst).numel() < need_cur
    {
        return Err(be(format!(
            "vulkan Op::AttnRes: operand buffer too small for rows={rows}, n_ckpt={n_ckpt}, n_embd={n_embd}"
        )));
    }
    rec.attn_res(
        r(bank)?,
        r(cur)?,
        r(score_w)?,
        r(dst)?,
        rows,
        n_ckpt,
        n_embd,
        eps,
    )
}

pub(in crate::adapter) fn match_magnitude(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { graph, rec, .. } = cx;
    let Op::MatchMagnitude {
        x,
        target,
        dst,
        rows,
        dim,
    } = *op
    else {
        unreachable!("`lower_op` sends only `Op::MatchMagnitude` here");
    };
    if dim < 1 {
        return Err(be("vulkan Op::MatchMagnitude: dim must be >= 1"));
    }
    let total = (rows as usize).checked_mul(dim as usize).ok_or_else(|| {
        be(format!(
            "vulkan Op::MatchMagnitude: shape overflow ({rows} x {dim})"
        ))
    })?;
    if graph.desc(x).numel() < total
        || graph.desc(target).numel() < total
        || graph.desc(dst).numel() < total
    {
        return Err(be(format!(
            "vulkan Op::MatchMagnitude: operand buffer too small for {rows}x{dim}"
        )));
    }
    rec.match_magnitude(r(x)?, r(target)?, r(dst)?, rows, dim)
}

pub(in crate::adapter) fn altup_predict(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { graph, rec, .. } = cx;
    let Op::AltupPredict {
        x,
        coefs,
        dst,
        rows,
        n_altup,
        n_embd,
    } = *op
    else {
        unreachable!("`lower_op` sends only `Op::AltupPredict` here");
    };
    if n_altup < 1 || n_embd < 1 {
        return Err(be(format!(
            "vulkan Op::AltupPredict: n_altup ({n_altup}) and n_embd ({n_embd}) must be >= 1"
        )));
    }
    if x == dst && n_altup != 4 {
        return Err(be(format!(
            "vulkan Op::AltupPredict: in-place dst == x is only supported for n_altup == 4 (got {n_altup})"
        )));
    }
    let (rows_n, na, ne) = (rows as usize, n_altup as usize, n_embd as usize);
    let na2 = na
        .checked_mul(na)
        .ok_or_else(|| be("vulkan Op::AltupPredict: n_altup^2 overflow"))?;
    let need_x = rows_n
        .checked_mul(na)
        .and_then(|rn| rn.checked_mul(ne))
        .ok_or_else(|| be("vulkan Op::AltupPredict: x size overflow"))?;
    let need_c = rows_n
        .checked_mul(na2)
        .ok_or_else(|| be("vulkan Op::AltupPredict: coefs size overflow"))?;
    if graph.desc(x).numel() < need_x
        || graph.desc(coefs).numel() < need_c
        || graph.desc(dst).numel() < need_x
    {
        return Err(be(format!(
            "vulkan Op::AltupPredict: operand buffer too small for {rows}x{n_altup}x{n_embd}"
        )));
    }
    rec.altup_predict(r(x)?, r(coefs)?, r(dst)?, rows, n_altup, n_embd)
}
