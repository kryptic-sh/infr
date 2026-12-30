//! `lower_op`'s arms for `DeltaNet`, `Conv1dSilu` and `ShortConv`.

use super::*;

/// Widest DeltaNet key head (`head_k`) the recurrence kernels' shared-memory state and row
/// buffers hold: every `deltanet*.comp` that sizes such a buffer is built with it.
pub(in crate::adapter) const DN_MAX_KD: usize = crate::recorder::DN_MAX_KD;

/// The f16 coopmat fragment K extent `deltanet_prep.comp` steps the key head by — the coopmat
/// build of the chunked-split prep pass needs `head_k` to be a whole number of them (otherwise
/// `deltanet_prep_nc` serves it). MIRRORS its `#define DN_PREP_KSTEP`.
#[cfg(test)]
pub(in crate::adapter) const DN_PREP_KSTEP: usize = crate::recorder::DN_PREP_KSTEP;

/// Qwen3-Next SSM: depthwise causal conv + SiLU (rolling conv `state` mutated in place).
pub(in crate::adapter) fn conv1d_silu(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::Conv1dSilu {
        x,
        weight,
        bias,
        state,
        dst,
        rows,
        channels,
        kernel,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::Conv1dSilu` here");
    };
    let bias_buf = bias.map(r).transpose()?;
    // Batch (rows ≥ kconv-1): all rows·cc outputs in parallel + a history rebuild pass,
    // instead of the token-serial history walk. Decode keeps the sequential kernel.
    if *rows as usize >= (*kernel as usize).saturating_sub(1).max(2) {
        rec.conv1d_silu_batch_biased(
            r(*x)?,
            r(*weight)?,
            bias_buf,
            r(*state)?,
            r(*dst)?,
            *rows as usize,
            *channels as usize,
            *kernel as usize,
        );
    } else {
        rec.conv1d_silu_biased(
            r(*x)?,
            r(*weight)?,
            bias_buf,
            r(*state)?,
            r(*dst)?,
            *rows as usize,
            *channels as usize,
            *kernel as usize,
        );
    }
    Ok(())
}

/// LFM gated short convolution: the same seq/batch split as Conv1dSilu above, on the
/// `-DSHORTCONV` builds of its shaders.
pub(in crate::adapter) fn short_conv(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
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
    let Op::ShortConv {
        bcx,
        weight,
        state,
        dst,
        rows,
        channels,
        kernel,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::ShortConv` here");
    };
    let (rows_n, cc) = (*rows as usize, *channels as usize);
    let kconv = *kernel as usize;
    let batch = rows_n >= kconv.saturating_sub(1).max(2);
    if rows_n > 0
        && cc > 0
        && cc.is_multiple_of(32)
        && rows_n
            .checked_mul(cc)
            .is_some_and(|total| u32::try_from(total).is_ok())
        && graph.desc(*bcx).dtype == infr_core::DType::F32
        && graph.desc(*weight).dtype == infr_core::DType::F32
        && graph.desc(*state).dtype == infr_core::DType::F32
        && graph.desc(*dst).dtype == infr_core::DType::F32
        && let Some(consumer) =
            next_linear_q8_consumer(be_, bindings, graph, fused_add, op_idx, *dst, rows_n, cc)
                .filter(|c| c.lo_tags.is_none())
    {
        let q8 = alloc_q8_pooled(pool, be_, consumer.alloc_rows, cc, consumer.tags)?;
        let (b, w, s, y) = (r(*bcx)?, r(*weight)?, r(*state)?, r(*dst)?);
        let (qa, dact, sact) = (
            pool[&q8.qa].as_ref(),
            pool[&q8.dact].as_ref(),
            pool[&q8.sact].as_ref(),
        );
        if batch {
            rec.shortconv_batch_q8(b, w, s, y, qa, dact, sact, rows_n, cc, kconv);
        } else {
            rec.shortconv_q8(b, w, s, y, qa, dact, sact, rows_n, cc, kconv);
        }
        *mmv_memo = Some(MmvMemo::q8(*dst, rows_n, cc, consumer.memo_tag, &q8));
    } else if batch {
        rec.shortconv_batch(
            r(*bcx)?,
            r(*weight)?,
            r(*state)?,
            r(*dst)?,
            rows_n,
            cc,
            kconv,
        );
    } else {
        rec.shortconv(
            r(*bcx)?,
            r(*weight)?,
            r(*state)?,
            r(*dst)?,
            rows_n,
            cc,
            kconv,
        );
    }
    Ok(())
}

/// Qwen3-Next gated DeltaNet recurrence (persistent `state` S mutated in place).
pub(in crate::adapter) fn deltanet(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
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
    let Op::DeltaNet {
        q,
        k,
        v,
        b,
        a,
        a_coef,
        dt_bias,
        state,
        dst,
        rows,
        n_vhead,
        n_khead,
        head_k,
        head_v,
        eps,
        grouped_heads,
        src_stride,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::DeltaNet` here");
    };
    let (rows_, nv_, nk_, kd_, vd_) = (
        *rows as usize,
        *n_vhead as usize,
        *n_khead as usize,
        *head_k as usize,
        *head_v as usize,
    );
    if nv_ == 0 || nk_ == 0 || !nv_.is_multiple_of(nk_) {
        return Err(be(format!(
            "vulkan adapter: Op::DeltaNet n_vhead {nv_} must be a non-zero multiple of \
             n_khead {nk_}"
        )));
    }
    // Every DeltaNet kernel caches a key head in shared memory sized by `DN_MAX_KD`.
    if kd_ > DN_MAX_KD {
        return Err(be(format!(
            "vulkan adapter: Op::DeltaNet head_k {kd_} exceeds the kernels' \
             {DN_MAX_KD}-wide shared key-head buffers"
        )));
    }
    let route = deltanet_route(be_.tuning().deltanet_prefill, rows_, kd_, vd_);
    let chunked = route != DeltaNetRoute::Serial;
    let pinned32 = crate::spec::Shape::Pinned(32);
    let dim = nv_.saturating_mul(vd_);
    let q8_consumer = if rows_ > 0
        && vd_ > 0
        && vd_.is_multiple_of(32)
        && rows_
            .checked_mul(dim)
            .is_some_and(|total| u32::try_from(total).is_ok())
        && deltanet_q8_kernel_ok(
            route,
            rows_,
            kd_,
            vd_,
            be_.max_shared_memory_bytes(),
            be_.admits(crate::kernels::deltanet_q8_spv(), pinned32),
            be_.admits(crate::kernels::deltanet_decode_q8_spv(), pinned32),
        )
        && graph.desc(*q).dtype == infr_core::DType::F32
        && graph.desc(*k).dtype == infr_core::DType::F32
        && graph.desc(*v).dtype == infr_core::DType::F32
        && graph.desc(*b).dtype == infr_core::DType::F32
        && graph.desc(*a).dtype == infr_core::DType::F32
        && graph.desc(*a_coef).dtype == infr_core::DType::F32
        && graph.desc(*dt_bias).dtype == infr_core::DType::F32
        && graph.desc(*state).dtype == infr_core::DType::F32
        && graph.desc(*dst).dtype == infr_core::DType::F32
    {
        next_linear_q8_consumer(be_, bindings, graph, fused_add, op_idx, *dst, rows_, dim)
            .filter(|c| c.lo_tags.is_none())
    } else {
        None
    };
    let q8 = match q8_consumer {
        Some(consumer) => {
            let slots = alloc_q8_pooled(pool, be_, consumer.alloc_rows, dim, consumer.tags)?;
            *mmv_memo = Some(MmvMemo::q8(*dst, rows_, dim, consumer.memo_tag, &slots));
            Some(slots)
        }
        None => None,
    };
    if route == DeltaNetRoute::Seq {
        // Pooled uninit: every slot the scan reads is written by norm/gates first.
        let kn = pooled(pool, be_, "deltanet_kn", rows_ * nk_ * kd_ * 4)?;
        let qn = pooled(pool, be_, "deltanet_qn", rows_ * nk_ * kd_ * 4)?;
        let bet = pooled(pool, be_, "deltanet_bet", rows_ * nv_ * 4)?;
        let dec = pooled(pool, be_, "deltanet_dec", rows_ * nv_ * 4)?;
        if let Some(q8) = q8 {
            rec.deltanet_seq_split_q8(
                r(*q)?,
                r(*k)?,
                r(*v)?,
                r(*b)?,
                r(*a)?,
                r(*a_coef)?,
                r(*dt_bias)?,
                r(*state)?,
                r(*dst)?,
                pool[&q8.qa].as_ref(),
                pool[&q8.dact].as_ref(),
                pool[&q8.sact].as_ref(),
                pool[&kn].as_ref(),
                pool[&qn].as_ref(),
                pool[&bet].as_ref(),
                pool[&dec].as_ref(),
                rows_,
                nv_,
                nk_,
                kd_,
                vd_,
                *eps,
                *src_stride as usize,
                *grouped_heads,
            );
        } else {
            rec.deltanet_seq_split(
                r(*q)?,
                r(*k)?,
                r(*v)?,
                r(*b)?,
                r(*a)?,
                r(*a_coef)?,
                r(*dt_bias)?,
                r(*state)?,
                r(*dst)?,
                pool[&kn].as_ref(),
                pool[&qn].as_ref(),
                pool[&bet].as_ref(),
                pool[&dec].as_ref(),
                rows_,
                nv_,
                nk_,
                kd_,
                vd_,
                *eps,
                *src_stride as usize,
                *grouped_heads,
            );
        }
        return Ok(());
    }
    if route == DeltaNetRoute::ChunkedSplit {
        let nchunk = rows_.div_ceil(32);
        // Pooled uninit: every slot the scan reads is written by prep/gates first.
        let kn = pooled(pool, be_, "deltanet_kn", rows_ * nk_ * kd_ * 4)?;
        let qn = pooled(pool, be_, "deltanet_qn", rows_ * nk_ * kd_ * 4)?;
        let dk = pooled(pool, be_, "deltanet_dk", nchunk * nk_ * 1024 * 4)?;
        let dq = pooled(pool, be_, "deltanet_dq", nchunk * nk_ * 1024 * 4)?;
        let bg = pooled(pool, be_, "deltanet_bg", nchunk * nv_ * 32 * 4)?;
        let gg = pooled(pool, be_, "deltanet_gg", nchunk * nv_ * 32 * 4)?;
        if let Some(q8) = q8 {
            rec.deltanet_chunked_split_q8(
                r(*q)?,
                r(*k)?,
                r(*v)?,
                r(*b)?,
                r(*a)?,
                r(*a_coef)?,
                r(*dt_bias)?,
                r(*state)?,
                r(*dst)?,
                pool[&q8.qa].as_ref(),
                pool[&q8.dact].as_ref(),
                pool[&q8.sact].as_ref(),
                pool[&kn].as_ref(),
                pool[&qn].as_ref(),
                pool[&dk].as_ref(),
                pool[&dq].as_ref(),
                pool[&bg].as_ref(),
                pool[&gg].as_ref(),
                rows_,
                nv_,
                nk_,
                kd_,
                vd_,
                *eps,
                *src_stride as usize,
                *grouped_heads,
            );
        } else {
            rec.deltanet_chunked_split(
                r(*q)?,
                r(*k)?,
                r(*v)?,
                r(*b)?,
                r(*a)?,
                r(*a_coef)?,
                r(*dt_bias)?,
                r(*state)?,
                r(*dst)?,
                pool[&kn].as_ref(),
                pool[&qn].as_ref(),
                pool[&dk].as_ref(),
                pool[&dq].as_ref(),
                pool[&bg].as_ref(),
                pool[&gg].as_ref(),
                rows_,
                nv_,
                nk_,
                kd_,
                vd_,
                *eps,
                *src_stride as usize,
                *grouped_heads,
            );
        }
    } else {
        let decode_spv = match (*src_stride > 0, *grouped_heads, q8.is_some()) {
            (false, false, false) => crate::kernels::deltanet_decode_spv(),
            (true, false, false) => crate::kernels::deltanet_decode_strided_spv(),
            (false, true, false) => crate::kernels::deltanet_decode_grouped_spv(),
            (true, true, false) => crate::kernels::deltanet_decode_grouped_strided_spv(),
            (false, false, true) => crate::kernels::deltanet_decode_q8_spv(),
            (true, false, true) => crate::kernels::deltanet_decode_strided_q8_spv(),
            (false, true, true) => crate::kernels::deltanet_decode_grouped_q8_spv(),
            (true, true, true) => crate::kernels::deltanet_decode_grouped_strided_q8_spv(),
        };
        let fast_decode = !chunked
            && rows_ == 1
            && kd_ == 128
            && vd_.is_multiple_of(crate::recorder::DN_DECODE_NCOL)
            && be_.admits(decode_spv, pinned32);
        if fast_decode {
            if let Some(q8) = q8 {
                let dn = if *src_stride > 0 {
                    Recorder::deltanet_decode_strided_q8
                } else {
                    Recorder::deltanet_decode_q8
                };
                dn(
                    rec,
                    r(*q)?,
                    r(*k)?,
                    r(*v)?,
                    r(*b)?,
                    r(*a)?,
                    r(*a_coef)?,
                    r(*dt_bias)?,
                    r(*state)?,
                    r(*dst)?,
                    pool[&q8.qa].as_ref(),
                    pool[&q8.dact].as_ref(),
                    pool[&q8.sact].as_ref(),
                    nv_,
                    nk_,
                    kd_,
                    vd_,
                    *eps,
                    *grouped_heads,
                );
            } else {
                let dn = if *src_stride > 0 {
                    Recorder::deltanet_decode_strided
                } else {
                    Recorder::deltanet_decode
                };
                dn(
                    rec,
                    r(*q)?,
                    r(*k)?,
                    r(*v)?,
                    r(*b)?,
                    r(*a)?,
                    r(*a_coef)?,
                    r(*dt_bias)?,
                    r(*state)?,
                    r(*dst)?,
                    nv_,
                    nk_,
                    kd_,
                    vd_,
                    *eps,
                    *grouped_heads,
                );
            }
        } else if chunked {
            if let Some(q8) = q8 {
                rec.deltanet_chunked_q8(
                    r(*q)?,
                    r(*k)?,
                    r(*v)?,
                    r(*b)?,
                    r(*a)?,
                    r(*a_coef)?,
                    r(*dt_bias)?,
                    r(*state)?,
                    r(*dst)?,
                    pool[&q8.qa].as_ref(),
                    pool[&q8.dact].as_ref(),
                    pool[&q8.sact].as_ref(),
                    rows_,
                    nv_,
                    nk_,
                    kd_,
                    vd_,
                    *eps,
                    *src_stride as usize,
                    *grouped_heads,
                );
            } else {
                rec.deltanet_chunked(
                    r(*q)?,
                    r(*k)?,
                    r(*v)?,
                    r(*b)?,
                    r(*a)?,
                    r(*a_coef)?,
                    r(*dt_bias)?,
                    r(*state)?,
                    r(*dst)?,
                    rows_,
                    nv_,
                    nk_,
                    kd_,
                    vd_,
                    *eps,
                    *src_stride as usize,
                    *grouped_heads,
                );
            }
        } else if *src_stride > 0 {
            let stride = *src_stride as usize;
            if let Some(q8) = q8 {
                rec.deltanet_strided_q8(
                    r(*q)?,
                    r(*k)?,
                    r(*v)?,
                    r(*b)?,
                    r(*a)?,
                    r(*a_coef)?,
                    r(*dt_bias)?,
                    r(*state)?,
                    r(*dst)?,
                    pool[&q8.qa].as_ref(),
                    pool[&q8.dact].as_ref(),
                    pool[&q8.sact].as_ref(),
                    rows_,
                    nv_,
                    nk_,
                    kd_,
                    vd_,
                    *eps,
                    stride,
                    *grouped_heads,
                );
            } else {
                rec.deltanet_strided(
                    r(*q)?,
                    r(*k)?,
                    r(*v)?,
                    r(*b)?,
                    r(*a)?,
                    r(*a_coef)?,
                    r(*dt_bias)?,
                    r(*state)?,
                    r(*dst)?,
                    rows_,
                    nv_,
                    nk_,
                    kd_,
                    vd_,
                    *eps,
                    stride,
                    *grouped_heads,
                );
            }
        } else if let Some(q8) = q8 {
            rec.deltanet_q8(
                r(*q)?,
                r(*k)?,
                r(*v)?,
                r(*b)?,
                r(*a)?,
                r(*a_coef)?,
                r(*dt_bias)?,
                r(*state)?,
                r(*dst)?,
                pool[&q8.qa].as_ref(),
                pool[&q8.dact].as_ref(),
                pool[&q8.sact].as_ref(),
                rows_,
                nv_,
                nk_,
                kd_,
                vd_,
                *eps,
                *grouped_heads,
            );
        } else {
            rec.deltanet(
                r(*q)?,
                r(*k)?,
                r(*v)?,
                r(*b)?,
                r(*a)?,
                r(*a_coef)?,
                r(*dt_bias)?,
                r(*state)?,
                r(*dst)?,
                rows_,
                nv_,
                nk_,
                kd_,
                vd_,
                *eps,
                *grouped_heads,
            );
        }
    }
    Ok(())
}

/// Kimi Delta Attention (`Op::Kda`) recurrence (persistent `state` S mutated in place).
pub(in crate::adapter) fn kda(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { be_, rec, pool, .. } = cx;
    let Op::Kda {
        q,
        k,
        v,
        b,
        a,
        a_coef,
        dt_bias,
        state,
        dst,
        rows,
        n_vhead,
        n_khead,
        head_k,
        head_v,
        eps,
        gate_lower_bound,
        src_stride,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::Kda` here");
    };
    let (rows_, nv_, nk_, kd_, vd_) = (
        *rows as usize,
        *n_vhead as usize,
        *n_khead as usize,
        *head_k as usize,
        *head_v as usize,
    );
    if nv_ == 0 || nk_ == 0 || !nv_.is_multiple_of(nk_) {
        return Err(be(format!(
            "vulkan adapter: Op::Kda n_vhead {nv_} must be a non-zero multiple of \
             n_khead {nk_}"
        )));
    }
    if kd_ > DN_MAX_KD {
        return Err(be(format!(
            "vulkan adapter: Op::Kda head_k {kd_} exceeds the kernels' \
             {DN_MAX_KD}-wide shared key-head buffers"
        )));
    }
    let route = kda_route(be_.tuning().deltanet_prefill, rows_, kd_, vd_);
    let strided = *src_stride > 0;
    if route == KdaRoute::Seq {
        let seq_spv = if strided {
            crate::kernels::kda_seq_strided_spv()
        } else {
            crate::kernels::kda_seq_spv()
        };
        if be_.admits(seq_spv, crate::spec::Shape::Pinned(32)) {
            let kn = pooled(pool, be_, "kda_kn", rows_ * nk_ * kd_ * 4)?;
            let qn = pooled(pool, be_, "kda_qn", rows_ * nk_ * kd_ * 4)?;
            let bet = pooled(pool, be_, "kda_bet", rows_ * nv_ * 4)?;
            let dec = pooled(pool, be_, "kda_dec", rows_ * nv_ * kd_ * 4)?;
            rec.kda_seq_split(
                r(*q)?,
                r(*k)?,
                r(*v)?,
                r(*b)?,
                r(*a)?,
                r(*a_coef)?,
                r(*dt_bias)?,
                r(*state)?,
                r(*dst)?,
                pool[&kn].as_ref(),
                pool[&qn].as_ref(),
                pool[&bet].as_ref(),
                pool[&dec].as_ref(),
                rows_,
                nv_,
                nk_,
                kd_,
                vd_,
                *eps,
                *gate_lower_bound,
                *src_stride as usize,
            );
            return Ok(());
        }
    }
    if (route == KdaRoute::Chunked || route == KdaRoute::Seq)
        && be_.max_shared_memory_bytes() >= crate::recorder::KDA_CHUNKED_SHARED_BYTES
    {
        rec.kda_chunked(
            r(*q)?,
            r(*k)?,
            r(*v)?,
            r(*b)?,
            r(*a)?,
            r(*a_coef)?,
            r(*dt_bias)?,
            r(*state)?,
            r(*dst)?,
            rows_,
            nv_,
            nk_,
            kd_,
            vd_,
            *eps,
            *gate_lower_bound,
            *src_stride as usize,
        );
        return Ok(());
    }
    let decode_spv = if strided {
        crate::kernels::kda_decode_strided_spv()
    } else {
        crate::kernels::kda_decode_spv()
    };
    let fast_decode = rows_ == 1
        && kd_ == 128
        && vd_.is_multiple_of(crate::recorder::DN_DECODE_NCOL)
        && be_.admits(decode_spv, crate::spec::Shape::Pinned(32));
    if fast_decode {
        rec.kda_decode(
            r(*q)?,
            r(*k)?,
            r(*v)?,
            r(*b)?,
            r(*a)?,
            r(*a_coef)?,
            r(*dt_bias)?,
            r(*state)?,
            r(*dst)?,
            nv_,
            nk_,
            kd_,
            vd_,
            *eps,
            *gate_lower_bound,
            strided,
        );
    } else {
        rec.kda(
            r(*q)?,
            r(*k)?,
            r(*v)?,
            r(*b)?,
            r(*a)?,
            r(*a_coef)?,
            r(*dt_bias)?,
            r(*state)?,
            r(*dst)?,
            rows_,
            nv_,
            nk_,
            kd_,
            vd_,
            *eps,
            *gate_lower_bound,
            *src_stride as usize,
        );
    }
    Ok(())
}

/// Mamba-2 scalar-decay selective state-space scan (`Op::Mamba2`, persistent `state` mutated in
/// place).
pub(in crate::adapter) fn mamba2(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::Mamba2 {
        x,
        b,
        c,
        dt,
        a,
        d,
        dt_bias,
        state,
        dst,
        rows,
        n_head,
        head_dim,
        d_state,
        n_group,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::Mamba2` here");
    };
    let (rr, nh, hd, ds, ng) = (
        *rows as usize,
        *n_head as usize,
        *head_dim as usize,
        *d_state as usize,
        *n_group as usize,
    );
    if ng == 0 || nh == 0 || hd == 0 || ds == 0 || !nh.is_multiple_of(ng) {
        return Err(be(format!(
            "vulkan adapter: Op::Mamba2 invalid shape (n_head={nh}, head_dim={hd}, d_state={ds}, n_group={ng})"
        )));
    }
    rec.mamba2(
        r(*x)?,
        r(*b)?,
        r(*c)?,
        r(*dt)?,
        r(*a)?,
        r(*d)?,
        r(*dt_bias)?,
        r(*state)?,
        r(*dst)?,
        rr,
        nh,
        hd,
        ds,
        ng,
    )
}
