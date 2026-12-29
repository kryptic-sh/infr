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
