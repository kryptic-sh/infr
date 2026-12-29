//! `lower_op` arms for pooled sparse-indexer ops (`Op::IndexPool` and `Op::IndexPoolSelect`).

use super::*;

pub(in crate::adapter) fn index_pool(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { graph, rec, .. } = cx;
    let Op::IndexPool {
        k_cache,
        pool_idxs,
        ape,
        dst,
        n_pool,
        kpool,
        n_embd,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::IndexPool` here");
    };
    if *kpool == 0 || *n_embd == 0 {
        return Err(be(format!(
            "vulkan Op::IndexPool: kpool ({kpool}) and n_embd ({n_embd}) must be >= 1"
        )));
    }
    if !n_embd.is_multiple_of(2) {
        return Err(be(format!(
            "vulkan Op::IndexPool: n_embd ({n_embd}) must be even — index_pool.comp reads packed \
             f16 pairs"
        )));
    }
    let kdt = graph.desc(*k_cache).dtype;
    if kdt != infr_core::DType::F16 {
        return Err(be(format!(
            "vulkan Op::IndexPool: k_cache must be F16 (index_pool.comp reads packed f16 pairs), \
             got {kdt:?}"
        )));
    }
    let ape_dt = graph.desc(*ape).dtype;
    if ape_dt != infr_core::DType::F32 {
        return Err(be(format!(
            "vulkan Op::IndexPool: ape must be F32, got {ape_dt:?}"
        )));
    }
    let row_w = 2 * (*n_embd as usize);
    let cap_rows = (graph.desc(*k_cache).numel() / row_w) as u32;
    if n_pool.checked_mul(*n_embd / 2).is_none() {
        return Err(be(format!(
            "vulkan Op::IndexPool: n_pool ({n_pool}) * n_embd/2 ({}) overflows u32",
            *n_embd / 2
        )));
    }
    rec.index_pool(
        r(*k_cache)?,
        r(*pool_idxs)?,
        r(*ape)?,
        r(*dst)?,
        *n_pool,
        *kpool,
        *n_embd,
        cap_rows,
    );
    Ok(())
}

pub(in crate::adapter) fn index_pool_select(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        be_,
        rec,
        pool,
        mode,
        ..
    } = cx;
    let Op::IndexPoolSelect {
        q,
        k_pooled,
        weights,
        pool_mask,
        pool_idxs,
        tail_idxs,
        dst,
        rows,
        kv_len,
        n_pool,
        kpool,
        n_head,
        head_dim,
        n_top_pool,
        scale,
        pos,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::IndexPoolSelect` here");
    };
    if *n_pool == 0
        || *kpool == 0
        || *n_head == 0
        || *head_dim == 0
        || *kv_len == 0
        || *n_top_pool == 0
    {
        return Err(be(
            "vulkan Op::IndexPoolSelect: invalid zero dimension".to_string()
        ));
    }
    if *n_top_pool > *n_pool {
        return Err(be(format!(
            "vulkan Op::IndexPoolSelect: n_top_pool ({n_top_pool}) exceeds n_pool ({n_pool})"
        )));
    }
    if *rows == 0 {
        return Ok(());
    }
    let score_bytes = (*rows as usize)
        .checked_mul(*n_pool as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| {
            be(format!(
                "vulkan Op::IndexPoolSelect: rows ({rows}) * n_pool ({n_pool}) overflows scratch size"
            ))
        })?;
    let sk = pooled(pool, be_, "index_pool_scores", score_bytes)?;
    let tail_buf = tail_idxs.map(r).transpose()?;
    match mode {
        RopeMode::Dynamic(params) => rec.index_pool_select_dyn(
            r(*q)?,
            r(*k_pooled)?,
            r(*weights)?,
            r(*pool_mask)?,
            r(*pool_idxs)?,
            tail_buf,
            *params,
            pool[&sk].as_ref(),
            r(*dst)?,
            *rows,
            *kv_len,
            *n_pool,
            *kpool,
            *n_head,
            *head_dim,
            *n_top_pool,
            *scale,
        ),
        RopeMode::Static(_) => rec.index_pool_select(
            r(*q)?,
            r(*k_pooled)?,
            r(*weights)?,
            r(*pool_mask)?,
            r(*pool_idxs)?,
            tail_buf,
            pool[&sk].as_ref(),
            r(*dst)?,
            *rows,
            *kv_len,
            *n_pool,
            *kpool,
            *n_head,
            *head_dim,
            *n_top_pool,
            *scale,
            *pos,
        ),
    }
    Ok(())
}
