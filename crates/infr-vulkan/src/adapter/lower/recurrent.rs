//! `lower_op`'s arms for `DeltaNet`, `Conv1dSilu` and `ShortConv`.

use super::*;

/// Widest DeltaNet key head (`head_k`) the recurrence kernels' shared-memory state and row
/// buffers hold: every `deltanet*.comp` that sizes such a buffer is built with it.
pub(in crate::adapter) const DN_MAX_KD: usize = crate::recorder::DN_MAX_KD;

/// The f16 coopmat fragment K extent `deltanet_prep.comp` steps the key head by — the chunked-
/// split path needs `head_k` to be a whole number of them. MIRRORS its `#define DN_PREP_KSTEP`.
pub(in crate::adapter) const DN_PREP_KSTEP: usize = 16;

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
    if bias.is_some() {
        return Err(be(
            "vulkan adapter: Op::Conv1dSilu with bias is not yet implemented",
        ));
    }
    // Batch (rows ≥ kconv-1): all rows·cc outputs in parallel + a history rebuild pass,
    // instead of the token-serial history walk. Decode keeps the sequential kernel.
    let cv = if *rows as usize >= (*kernel as usize).saturating_sub(1).max(2) {
        Recorder::conv1d_silu_batch
    } else {
        Recorder::conv1d_silu
    };
    cv(
        rec,
        r(*x)?,
        r(*weight)?,
        r(*state)?,
        r(*dst)?,
        *rows as usize,
        *channels as usize,
        *kernel as usize,
    );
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
    let LowerCtx { be_, rec, pool, .. } = cx;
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
    if *grouped_heads {
        return Err(be(
            "vulkan adapter: Op::DeltaNet grouped_heads is not yet implemented",
        ));
    }
    // Prefill AND multi-row batches (rows ≥ 2): the chunkwise delta rule processes up to 32
    // tokens per state traversal (matmuls + a triangular solve) instead of the token-serial
    // recurrence — the difference between rows and ⌈rows/32⌉ sequential state sweeps. The
    // partial-chunk case (rows < 32, one chunk) is the SAME shader path prefill already uses
    // for its tail chunk (c = min(32, rows-base) is masked throughout deltanet_chunked.comp /
    // deltanet_prep.comp), so this isn't a new code path — just a lower row count triggering
    // it. Threshold was 32 (i.e. only prefill); MTP verify runs a batched trunk forward over
    // only m≈2-19 rows (committed_suffix ++ drafted, prefix-diffed) and was stranded on the
    // sequential kernel below 32, capping the whole spec-decode cycle (verify was 68-69% of
    // it). Measured crossover (gemm_bench.rs microbench, qwen35 dims nv=nk=16 kd=vd=128,
    // isolated dispatch cost): chunked_split beats sequential at EVERY row count from 1..32
    // (2.0x at rows=1 up to 8.2x at rows=32; rows=2..8, the MTP-verify range, is 3.2-4.4x).
    // rows=1 stays on the sequential kernel anyway — this is plain single-token decode, out
    // of scope here (decode has its own hot path; the extra transient-buffer allocs below
    // aren't free at decode's much higher call frequency, unlike prep+scan's per-call cost
    // which the microbench doesn't include either but easily amortizes at rows≥2). The
    // real-workload win: MTP 4B, `deltanet` total dropped 116.3ms→~28ms (prep+gates+scan) at
    // an identical (bit-exact) accept pattern across a 128-token run. The default is the
    // SPLIT form (parallel prep/gates passes + a light state-coupled scan; the monolithic
    // kernel duplicated the prep work per column block). `deltanet.prefill_mode` picks the
    // kernels ([`deltanet_route`]): `serial` forces sequential (A/B, also the m==1-decode
    // behavior); `chunked` keeps the chunked math but in the monolithic kernel (A/B).
    let (rows_, nv_, nk_, kd_, vd_) = (
        *rows as usize,
        *n_vhead as usize,
        *n_khead as usize,
        *head_k as usize,
        *head_v as usize,
    );
    // Every DeltaNet kernel caches a key head in shared memory sized by `DN_MAX_KD`.
    if kd_ > DN_MAX_KD {
        return Err(be(format!(
            "vulkan adapter: Op::DeltaNet head_k {kd_} exceeds the kernels' \
             {DN_MAX_KD}-wide shared key-head buffers"
        )));
    }
    let route = deltanet_route(
        be_.tuning().deltanet_prefill,
        rows_,
        kd_,
        vd_,
        be_.caps().f16_coopmat(),
    );
    let chunked = route != DeltaNetRoute::Serial;
    // DEFAULT prefill path: the token-serial scan with the state column register-resident
    // (norm + gates + seq). The chunked delta rule was believed to win by doing ⌈rows/32⌉
    // state sweeps instead of `rows`, but counted out it does NOT save arithmetic (~420M vs
    // ~402M FMA per layer at Ornith dims: the chunk form trades state sweeps for the
    // triangular solve + D/Dq contractions) — it only shortens the dependency chain, and it
    // pays with LDS state, unroll-blocking runtime trip counts, ~96 workgroup barriers, and
    // only nv·(vd/8)=256 workgroups (~2.7/CU on a 96-CU part → nothing to hide latency).
    // The serial form keeps state in registers, has zero barriers (single-subgroup
    // workgroups; the kd-contractions are subgroupAdd), and launches nv·vd=2048 workgroups.
    // Measured on Ornith-35B pp512: deltanet_scan 31.7ms → deltanet_seq 6.0ms.
    // Needs kd == 128 (RPL=4 register shards) — anything else falls back to chunked below.
    // `deltanet.prefill_mode = chunked_split` forces the old chunked-split path (A/B).
    //
    // NOTE no f16_coopmat gate: coopmat was only ever needed by deltanet_prep's D/Dq
    // contractions, and this path never forms them. So DeltaNet prefill no longer needs
    // coopmat at all — non-coopmat GPUs get the fast path too instead of being routed to
    // the monolithic chunked kernel.
    if route == DeltaNetRoute::Seq {
        // Pooled uninit: every slot the scan reads is written by norm/gates first.
        let kn = pooled(pool, be_, "deltanet_kn", rows_ * nk_ * kd_ * 4)?;
        let qn = pooled(pool, be_, "deltanet_qn", rows_ * nk_ * kd_ * 4)?;
        let bet = pooled(pool, be_, "deltanet_bet", rows_ * nv_ * 4)?;
        let dec = pooled(pool, be_, "deltanet_dec", rows_ * nv_ * 4)?;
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
        );
        return Ok(());
    }
    // deltanet_chunked_split's prep pass (deltanet_prep.comp) is the ONLY DeltaNet shader
    // using coopmat (the D/Dq dot matrices); deltanet_chunked (monolithic) and deltanet
    // (sequential) are both scalar. `!caps.f16_coopmat` routes to the still-chunked
    // (still fast, just not split-prep) `deltanet_chunked` kernel below instead of the
    // sequential one — chunked math doesn't require coopmat, only this particular prep
    // kernel's implementation does.
    if route == DeltaNetRoute::ChunkedSplit {
        if !kd_.is_multiple_of(DN_PREP_KSTEP) {
            return Err(be(format!(
                "vulkan adapter: Op::DeltaNet head_k {kd_} is not a multiple of the \
                 chunked-split prep pass's {DN_PREP_KSTEP}-wide coopmat step"
            )));
        }
        let nchunk = rows_.div_ceil(32);
        // Pooled uninit: every slot the scan reads is written by prep/gates first.
        let kn = pooled(pool, be_, "deltanet_kn", rows_ * nk_ * kd_ * 4)?;
        let qn = pooled(pool, be_, "deltanet_qn", rows_ * nk_ * kd_ * 4)?;
        let dk = pooled(pool, be_, "deltanet_dk", nchunk * nk_ * 1024 * 4)?;
        let dq = pooled(pool, be_, "deltanet_dq", nchunk * nk_ * 1024 * 4)?;
        let bg = pooled(pool, be_, "deltanet_bg", nchunk * nv_ * 32 * 4)?;
        let gg = pooled(pool, be_, "deltanet_gg", nchunk * nv_ * 32 * 4)?;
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
        );
    } else {
        let decode_spv = if *src_stride > 0 {
            crate::kernels::deltanet_decode_strided_spv()
        } else {
            crate::kernels::deltanet_decode_spv()
        };
        let fast_decode = !chunked
            && rows_ == 1
            && kd_ == 128
            && vd_.is_multiple_of(crate::recorder::DN_DECODE_NCOL)
            && be_.admits(decode_spv, crate::spec::Shape::Pinned(32));
        if fast_decode {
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
            );
        } else if chunked {
            // The chunked route has a strided build of the monolithic kernel (and, above, of
            // the split prep/scan pair).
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
            );
        } else if *src_stride > 0 {
            // Strided DeltaNet: q/k/v are per-row slices of one buffer (`Op::DeltaNet`'s
            // `src_stride`), which the runner emits only on a backend that reports
            // `deltanet_strided`.
            let stride = *src_stride as usize;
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
            );
        }
    }
    Ok(())
}
