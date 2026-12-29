//! `lower_op`'s arms for MLA, the lightning indexer, its top-k mask and the compressor's row
//! gather and pool.

use super::*;

/// Capacity of `mla.comp`'s `shared float sq[]` — the absorbed+roped query, `kv_lora_rank +
/// qk_rope_dim` wide.
///
/// `shaders/mla.comp` is built with this limit. The shader cannot reject a dispatch that does not
/// fit, so the `Op::Mla` arm ([`mla`]) refuses it here.
pub(in crate::adapter) const MLA_MAX_KEY_LEN: u32 = crate::recorder::MLA_MAX_KEY_LEN as u32;

/// Capacity of `mla.comp`'s `shared float sv[]` — the V accumulator, `kv_lora_rank` wide.
/// `shaders/mla.comp` is built with it too; see [`MLA_MAX_KEY_LEN`].
pub(in crate::adapter) const MLA_MAX_KV_LORA_RANK: u32 =
    crate::recorder::MLA_MAX_KV_LORA_RANK as u32;

pub(in crate::adapter) fn mla(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        be_, graph, rec, ..
    } = cx;
    let Op::Mla {
        q,
        k_cache,
        wk_b,
        wv_b,
        dst,
        rows,
        kv_len,
        n_head,
        q_head_dim,
        kv_lora_rank,
        qk_nope_dim,
        qk_rope_dim,
        v_head_dim,
        scale,
        mask,
        pos,
        theta,
        freq_factors,
        key_bias,
        sinks,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::Mla` here");
    };
    if sinks.is_some() {
        return Err(be(
            "vulkan Op::Mla: attention sinks are not yet implemented",
        ));
    }
    if *theta == 0.0 {
        return Err(be(
            "vulkan Op::Mla: unroped MLA (theta == 0) is not yet implemented",
        ));
    }
    if let Some(b) = key_bias {
        infr_core::graph::check_score_bias(graph, *b, *rows, *kv_len, "Op::Mla key_bias")
            .map_err(be)?;
    }
    // `mla.comp` holds the absorbed query and the V accumulator in FIXED-size shared
    // arrays, so an over-wide latent would write past them (shared memory is not bounds
    // checked — the symptom is corrupted neighbours or a lost device, not a fault). The
    // kernel cannot refuse the work; this is the last place that can, and it still has the
    // dims to name.
    if *kv_lora_rank + *qk_rope_dim > MLA_MAX_KEY_LEN || *kv_lora_rank > MLA_MAX_KV_LORA_RANK {
        return Err(be(format!(
            "vulkan Op::Mla: dims exceed mla.comp's fixed shared arrays — kv_lora_rank \
             {kv_lora_rank} + qk_rope_dim {qk_rope_dim} = key_len {} (max \
             {MLA_MAX_KEY_LEN}), kv_lora_rank max {MLA_MAX_KV_LORA_RANK}",
            *kv_lora_rank + *qk_rope_dim
        )));
    }
    // `mla.comp` reads the latent cache as packed f16 pairs.
    let kdt = graph.desc(*k_cache).dtype;
    if kdt != infr_core::DType::F16 {
        return Err(be(format!(
            "vulkan Op::Mla: the latent cache must be F16 (mla.comp reads packed f16 \
             pairs), got {kdt:?}"
        )));
    }
    if !kv_lora_rank.is_multiple_of(2) || !qk_rope_dim.is_multiple_of(2) {
        return Err(be(format!(
            "vulkan Op::Mla: kv_lora_rank {kv_lora_rank} and qk_rope_dim {qk_rope_dim} \
             must both be even — mla.comp reads the f16 cache as u32-packed pairs"
        )));
    }
    let key_len = (*kv_lora_rank + *qk_rope_dim) as usize;
    let cap = graph.desc(*k_cache).numel();
    let cache_cap_rows = (cap / key_len.max(1)) as u32;
    // `canvas_lo` rides its own push-constant field rather than sharing `window`: the
    // shader's causal arm reads `window` too (a causal mask with a window narrows `lo`),
    // so one repurposed slot could not carry both meanings.
    let (mask_type, window, canvas_lo) = match mask {
        AttnMask::Causal => (0u32, 0u32, 0u32),
        AttnMask::SlidingWindow(w) => (1u32, *w as u32, 0u32),
        AttnMask::Canvas { lo } => (2u32, 0u32, *lo as u32),
    };
    let ff = freq_factors.map(r).transpose()?;
    let kbias = key_bias.map(r).transpose()?;
    let rf = be_.rope_freq_table(*theta, *qk_rope_dim as usize)?;
    rec.mla(
        r(*q)?,
        r(*k_cache)?,
        r(*wk_b)?,
        r(*wv_b)?,
        r(*dst)?,
        *rows,
        *kv_len,
        *n_head,
        *q_head_dim,
        *kv_lora_rank,
        *qk_nope_dim,
        *qk_rope_dim,
        *v_head_dim,
        *scale,
        *pos,
        mask_type,
        window,
        *theta,
        &*rf,
        cache_cap_rows,
        canvas_lo,
        ff,
        kbias,
    );
    Ok(())
}

pub(in crate::adapter) fn lightning_indexer(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        be_,
        graph,
        rec,
        pool,
        op_idx,
        fused_indexer_mask,
        ..
    } = cx;
    let Op::LightningIndexer {
        q,
        k_cache,
        weights,
        dst,
        rows,
        kv_len,
        n_head,
        head_dim,
        top_k,
        scale,
        pos,
        block_ratio,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::LightningIndexer` here");
    };
    if *block_ratio == 0 {
        return Err(be(
            "vulkan Op::LightningIndexer: block_ratio 0 — a key covers at least one position",
        ));
    }
    // Every output slot must name a key that exists. llama.cpp clamps at graph-build time
    // (`n_top_k = min(indexer_score->ne[0], n_indexer_top_k)`); the kernel cannot refuse
    // the work, so refuse it here with the dims to name rather than emit a duplicated or
    // sentinel index.
    if *kv_len == 0 || *top_k == 0 {
        return Err(be(format!(
            "vulkan Op::LightningIndexer: kv_len {kv_len} / top_k {top_k} — an indexer \
             over no keys selects nothing; the caller skips it (and its TopkMask)"
        )));
    }
    if top_k > kv_len {
        return Err(be(format!(
            "vulkan Op::LightningIndexer: top_k {top_k} exceeds kv_len {kv_len} — there \
             are not that many keys to name"
        )));
    }
    // The shader reads the indexer cache as u32-packed f16 PAIRS, so a row must not start
    // mid-word.
    if !head_dim.is_multiple_of(2) {
        return Err(be(format!(
            "vulkan Op::LightningIndexer: head_dim {head_dim} is odd — the f16 cache is \
             read as u32-packed pairs, which needs an even row width"
        )));
    }
    // Key `j` is row `j` — no ring fold (see `Op::LightningIndexer`'s doc: causal masking
    // makes position 0 eligible for every query, so a wrapped cache has already lost a key
    // this op must score). Refuse one rather than read a row that holds another position.
    let cap_rows = (graph.desc(*k_cache).numel() / (*head_dim as usize).max(1)) as u32;
    if cap_rows < *kv_len {
        return Err(be(format!(
            "vulkan Op::LightningIndexer: indexer cache holds {cap_rows} rows but kv_len \
             is {kv_len} — a wrapped indexer cache has already lost keys this op must score"
        )));
    }
    // Score scratch, the `[n_kv, n_tokens]` tensor llama.cpp materializes too. Pooled: one
    // buffer per (rows, kv_len) shape shared by every indexer layer in the graph, since the
    // layers are serialized by dataflow. Fully written by phase 1 before phase 2 reads it.
    let sk = pooled(
        pool,
        be_,
        "lidx_scores",
        (*rows as usize) * (*kv_len as usize) * 4,
    )?;
    if let Some(&mask_idx) = fused_indexer_mask.get(&op_idx) {
        let mask_dst = match graph.ops.get(mask_idx) {
            Some(Op::TopkMask {
                idx,
                dst: mask_dst,
                rows: mr,
                kv_len: mk,
                top_k: mt,
                block_ratio: 1,
                pos: _,
                select_tail: false,
            }) if idx == dst && mr == rows && mk == kv_len && mt == top_k => *mask_dst,
            _ => {
                return Err(be(
                    "vulkan adapter: fused lightning_indexer_mask lacks a matching TopkMask",
                ));
            }
        };
        rec.lightning_indexer_mask(
            r(*q)?,
            r(*k_cache)?,
            r(*weights)?,
            pool[&sk].as_ref(),
            r(*dst)?,
            r(mask_dst)?,
            *rows,
            *kv_len,
            *n_head,
            *head_dim,
            *top_k,
            *scale,
            *pos,
            *block_ratio,
        );
    } else {
        rec.lightning_indexer(
            r(*q)?,
            r(*k_cache)?,
            r(*weights)?,
            pool[&sk].as_ref(),
            r(*dst)?,
            *rows,
            *kv_len,
            *n_head,
            *head_dim,
            *top_k,
            *scale,
            *pos,
            *block_ratio,
        );
    }
    Ok(())
}

pub(in crate::adapter) fn topk_mask(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::TopkMask {
        idx,
        dst,
        rows,
        kv_len,
        top_k,
        block_ratio,
        pos: _,
        select_tail,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::TopkMask` here");
    };
    if *block_ratio != 1 || *select_tail {
        return Err(be(format!(
            "vulkan Op::TopkMask: block_ratio {block_ratio} / select_tail {select_tail} is not \
             yet implemented"
        )));
    }
    // Every index the scatter writes must land inside the row. The kernel cannot refuse
    // the dispatch and an out-of-range write into an SSBO is undefined, so refuse here —
    // this is the same bound `Op::LightningIndexer` enforces on its own output.
    if *kv_len == 0 || *top_k == 0 {
        return Err(be(format!(
            "vulkan Op::TopkMask: kv_len {kv_len} / top_k {top_k} — a mask over no keys \
             selects nothing; the caller skips it"
        )));
    }
    if top_k > kv_len {
        return Err(be(format!(
            "vulkan Op::TopkMask: top_k {top_k} exceeds kv_len {kv_len} — the indices \
             cannot all name keys inside the mask row"
        )));
    }
    rec.topk_mask(r(*idx)?, r(*dst)?, *rows, *kv_len, *top_k);
    Ok(())
}

pub(in crate::adapter) fn compress_pool(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::CompressPool {
        values,
        scores,
        dst,
        blocks,
        window,
        n_embd,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::CompressPool` here");
    };
    if *window < 1 || *n_embd < 1 {
        return Err(be(format!(
            "vulkan Op::CompressPool: window {window} / n_embd {n_embd} — a block pools \
             at least one row of at least one channel"
        )));
    }
    rec.compress_pool(
        r(*values)?,
        r(*scores)?,
        r(*dst)?,
        *blocks,
        *window,
        *n_embd,
    );
    Ok(())
}

pub(in crate::adapter) fn gather_rows(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { graph, rec, .. } = cx;
    let Op::GatherRows {
        src,
        idx,
        dst,
        rows,
        idx_off,
        src_stride,
        src_col,
        n,
        group,
        dst_group_stride,
        dst_row_off,
        fill,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::GatherRows` here");
    };
    let n_src =
        infr_core::graph::check_gather_rows(graph, op).map_err(|e| be(format!("vulkan {e}")))?;
    // The shader's flat element index and the row bound are u32.
    if rows.checked_mul(*n).is_none() {
        return Err(be(format!(
            "vulkan Op::GatherRows: {rows} rows of {n} overflow the kernel's u32 index"
        )));
    }
    rec.gather_rows(
        r(*src)?,
        r(*idx)?,
        r(*dst)?,
        *rows,
        *idx_off,
        *src_stride,
        *src_col,
        *n,
        *group,
        *dst_group_stride,
        *dst_row_off,
        u32::try_from(n_src).unwrap_or(u32::MAX),
        *fill,
    );
    Ok(())
}
