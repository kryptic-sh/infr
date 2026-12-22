//! `lower_op`'s arms for token selection.

use super::*;

pub(in crate::adapter) fn sample(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        be_,
        rec,
        mode,
        pool,
        ..
    } = cx;
    let Op::Sample {
        x,
        u,
        dst,
        n,
        top_k,
        temp,
        top_p,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::Sample` here");
    };
    // `sample_topk.comp` gathers candidates into `shared float gval[KMAX]`; a top_k of 1
    // is greedy and belongs to `Op::Argmax`.
    if !(2..=crate::gemm::SAMPLE_KMAX).contains(&(*top_k as usize)) {
        return Err(be(format!(
            "vulkan adapter: Op::Sample top_k {top_k} is outside the GPU sampler's \
             2..={} range",
            crate::gemm::SAMPLE_KMAX
        )));
    }
    let cand = pooled(pool, be_, "sample_cand", 2 * 256 * *top_k as usize * 4)?;
    match mode {
        // Record-once/self-advancing path (single-shot `execute` OR chained
        // `execute_chain` — the same recording serves both): `u` is a 64-slot ring keyed
        // by the self-advancing `params[0]`, matching `id_log`'s ring geometry.
        RopeMode::Dynamic(params) => {
            rec.sample_topk_chain(
                r(*x)?,
                pool[&cand].as_ref(),
                r(*u)?,
                *params,
                r(*dst)?,
                *n as usize,
                *top_k as usize,
                *temp,
                *top_p,
            );
        }
        // Classic per-execute recording: `u` is the plain 1-float buffer.
        RopeMode::Static(_) => {
            rec.sample_topk(
                r(*x)?,
                pool[&cand].as_ref(),
                r(*u)?,
                r(*dst)?,
                *n as usize,
                *top_k as usize,
                *temp,
                *top_p,
            );
        }
    }
    Ok(())
}

pub(in crate::adapter) fn argmax(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { be_, rec, pool, .. } = cx;
    let Op::Argmax { x, dst, n, rows } = op else {
        unreachable!("`lower_op` sends only `Op::Argmax` here");
    };
    let part = pooled(pool, be_, "argmax_part", 512 * 4)?;
    rec.argmax(
        r(*x)?,
        pool[&part].as_ref(),
        r(*dst)?,
        *n as usize,
        *rows as usize,
    );
    Ok(())
}

pub(in crate::adapter) fn argmax_prob(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { be_, rec, pool, .. } = cx;
    let Op::ArgmaxProb {
        x,
        dst_id,
        dst_prob,
        n,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::ArgmaxProb` here");
    };
    // 3*256 f32 scratch: (max, idx-bits, sum_exp) triples — see argmax_prob.comp.
    let part = pooled(pool, be_, "argmax_prob_part", 768 * 4)?;
    rec.argmax_prob(
        r(*x)?,
        pool[&part].as_ref(),
        r(*dst_id)?,
        r(*dst_prob)?,
        *n as usize,
    );
    Ok(())
}
