//! `lower_op`'s arms for MiniMax Sparse Attention (`Op::MsaIndexer` and `Op::MsaAttention`).

use super::attention::ATTN_KV_MAX_HD;
use super::*;

/// Expand a non-f16 KV cache prefix (`ne` elements) into a pooled f16 scratch buffer so the
/// packed-f16 MSA kernels can read any KV cache format (f32, bf16, Q8_0, low-bit block quants,
/// turbo). Returns `None` when the cache is already `F16`.
#[expect(
    clippy::too_many_arguments,
    reason = "lowering context, cache tensor/buffer, element count, and scratch tag"
)]
fn prepass_kv_f16(
    be_: &VulkanBackend,
    graph: &Graph,
    rec: &Recorder<'_>,
    pool: &mut ScratchPool,
    cache_id: TensorId,
    cache_buf: &dyn Buffer,
    ne: usize,
    tag: &'static str,
) -> Result<Option<ScratchKey>> {
    let dt = graph.desc(cache_id).dtype;
    if dt == infr_core::DType::F16 {
        return Ok(None);
    }
    let key = pooled(pool, be_, tag, ne * 2)?;
    let sc = pool[&key].as_ref();
    if dt == infr_core::DType::Q8_0 {
        let cap = graph.desc(cache_id).numel();
        rec.dequant_q8_f16(cache_buf, sc, ne, cap);
    } else if dt == infr_core::DType::F32 {
        rec.store_f16(cache_buf, sc, ne, 0);
    } else if is_turbo(dt) {
        rec.dequant_turbo_f16(dt, cache_buf, sc, ne);
    } else {
        rec.dequant_kv_f16(dt, cache_buf, sc, ne);
    }
    Ok(Some(key))
}

pub(in crate::adapter) fn msa_indexer(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        be_,
        graph,
        rec,
        pool,
        mode,
        ..
    } = cx;
    let Op::MsaIndexer {
        q,
        k_cache,
        dst,
        rows,
        kv_len,
        n_head,
        head_dim,
        block_size,
        top_k,
        local_blocks,
        pos,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::MsaIndexer` here");
    };
    let (n_blk, _) = infr_core::graph::check_msa_indexer(graph, op).map_err(be)?;
    if (*head_dim as usize) > ATTN_KV_MAX_HD {
        return Err(be(format!(
            "vulkan Op::MsaIndexer: head_dim {head_dim} exceeds shared limit {ATTN_KV_MAX_HD}"
        )));
    }
    if !head_dim.is_multiple_of(2) {
        return Err(be(format!(
            "vulkan Op::MsaIndexer: head_dim {head_dim} is odd — the f16 cache is read as \
             u32-packed pairs, which needs an even row width"
        )));
    }
    let q_f16 = match graph.desc(*q).dtype {
        infr_core::DType::F32 => false,
        infr_core::DType::F16 => true,
        other => {
            return Err(be(format!(
                "vulkan Op::MsaIndexer: unsupported q dtype {other:?}"
            )));
        }
    };
    let k_buf = r(*k_cache)?;
    if let RopeMode::Dynamic(params) = mode {
        if graph.desc(*k_cache).dtype != infr_core::DType::F16 {
            return Err(be(
                "vulkan Op::MsaIndexer: decode replay requires an F16 k_cache",
            ));
        }
        let cap_rows = (graph.desc(*k_cache).numel() / (*head_dim as usize).max(1)) as u32;
        let cap_n_blk = cap_rows.div_ceil(*block_size);
        let bmax_key = pooled(
            pool,
            be_,
            "msa_idx_bmax",
            (*rows as usize) * (*n_head as usize) * (cap_n_blk as usize) * 4,
        )?;
        rec.msa_indexer_dyn(
            r(*q)?,
            k_buf,
            *params,
            pool[&bmax_key].as_ref(),
            r(*dst)?,
            *rows,
            cap_rows,
            *n_head,
            *head_dim,
            *block_size,
            *top_k,
            *local_blocks,
            cap_n_blk,
            q_f16,
        );
        return Ok(());
    }
    let ne = (*kv_len as usize) * (*head_dim as usize);
    let kdeq = prepass_kv_f16(be_, graph, rec, pool, *k_cache, k_buf, ne, "msa_idx_kdeq")?;
    let bmax_key = pooled(
        pool,
        be_,
        "msa_idx_bmax",
        (*rows as usize) * (*n_head as usize) * n_blk * 4,
    )?;
    let k_src = kdeq.map_or(k_buf, |k| pool[&k].as_ref());
    rec.msa_indexer(
        r(*q)?,
        k_src,
        pool[&bmax_key].as_ref(),
        r(*dst)?,
        *rows,
        *kv_len,
        *n_head,
        *head_dim,
        *block_size,
        *top_k,
        *local_blocks,
        *pos,
        n_blk as u32,
        q_f16,
    );
    Ok(())
}

pub(in crate::adapter) fn msa_attention(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        be_,
        graph,
        rec,
        pool,
        mode,
        ..
    } = cx;
    let Op::MsaAttention {
        q,
        k_cache,
        v_cache,
        block_idx,
        dst,
        rows,
        kv_len,
        n_head,
        n_kv,
        head_dim,
        scale,
        block_size,
        top_k,
        pos,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::MsaAttention` here");
    };
    let (n_blk, _) = infr_core::graph::check_msa_attention(graph, op).map_err(be)?;
    if (*head_dim as usize) > ATTN_KV_MAX_HD {
        return Err(be(format!(
            "vulkan Op::MsaAttention: head_dim {head_dim} exceeds shared limit {ATTN_KV_MAX_HD}"
        )));
    }
    if !head_dim.is_multiple_of(2) {
        return Err(be(format!(
            "vulkan Op::MsaAttention: head_dim {head_dim} is odd — the f16 cache is read as \
             u32-packed pairs, which needs an even row width"
        )));
    }
    let q_buf = r(*q)?;
    let q16_key = match graph.desc(*q).dtype {
        infr_core::DType::F16 => None,
        infr_core::DType::F32 => {
            let q_ne = (*rows as usize) * (*n_head as usize) * (*head_dim as usize);
            let k = pooled(pool, be_, "msa_attn_q16", q_ne * 2)?;
            rec.store_f16(q_buf, pool[&k].as_ref(), q_ne, 0);
            Some(k)
        }
        other => {
            return Err(be(format!(
                "vulkan Op::MsaAttention: unsupported q dtype {other:?}"
            )));
        }
    };
    let k_buf = r(*k_cache)?;
    let v_buf = r(*v_cache)?;
    if let RopeMode::Dynamic(params) = mode {
        if graph.desc(*k_cache).dtype != infr_core::DType::F16
            || graph.desc(*v_cache).dtype != infr_core::DType::F16
        {
            return Err(be(
                "vulkan Op::MsaAttention: decode replay requires F16 k_cache and v_cache",
            ));
        }
        let q_src = q16_key.map_or(q_buf, |k| pool[&k].as_ref());
        let row_elems = ((*n_kv as usize) * (*head_dim as usize)).max(1);
        let k_cap = graph.desc(*k_cache).numel() / row_elems;
        let v_cap = graph.desc(*v_cache).numel() / row_elems;
        let cap_rows = k_cap.min(v_cap) as u32;
        let cap_n_blk = cap_rows.div_ceil(*block_size);
        rec.msa_attention_dyn(
            q_src,
            k_buf,
            v_buf,
            r(*block_idx)?,
            *params,
            r(*dst)?,
            *rows,
            cap_rows,
            *n_head,
            *n_kv,
            *head_dim,
            *scale,
            *block_size,
            *top_k,
            cap_n_blk,
        );
        return Ok(());
    }
    let kv_ne = (*kv_len as usize) * (*n_kv as usize) * (*head_dim as usize);
    let kdeq = prepass_kv_f16(
        be_,
        graph,
        rec,
        pool,
        *k_cache,
        k_buf,
        kv_ne,
        "msa_attn_kdeq",
    )?;
    let vdeq = if v_cache == k_cache && kdeq.is_some() {
        kdeq
    } else {
        prepass_kv_f16(
            be_,
            graph,
            rec,
            pool,
            *v_cache,
            v_buf,
            kv_ne,
            "msa_attn_vdeq",
        )?
    };
    let q_src = q16_key.map_or(q_buf, |k| pool[&k].as_ref());
    let k_src = kdeq.map_or(k_buf, |k| pool[&k].as_ref());
    let v_src = vdeq.map_or(v_buf, |k| pool[&k].as_ref());
    rec.msa_attention(
        q_src,
        k_src,
        v_src,
        r(*block_idx)?,
        r(*dst)?,
        *rows,
        *kv_len,
        *n_head,
        *n_kv,
        *head_dim,
        *scale,
        *block_size,
        *top_k,
        *pos,
        n_blk as u32,
    );
    Ok(())
}
