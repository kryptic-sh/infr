//! `lower_op`'s arms for token selection.

use super::*;

pub(in crate::adapter) fn penalties(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, mode, .. } = cx;
    let Op::Penalties {
        x,
        hist,
        state,
        n,
        prompt_len,
        seed_len,
        last_n,
        repeat,
        presence,
        frequency,
        pos,
    } = *op
    else {
        unreachable!("`lower_op` sends only `Op::Penalties` here");
    };
    match mode {
        RopeMode::Dynamic(params) => {
            rec.penalties_dyn(
                r(hist)?,
                *params,
                r(x)?,
                r(state)?,
                n,
                prompt_len,
                seed_len,
                last_n,
                repeat,
                presence,
                frequency,
            );
        }
        RopeMode::Static(_) => {
            rec.penalties(
                r(hist)?,
                r(x)?,
                r(state)?,
                n,
                prompt_len,
                seed_len,
                last_n,
                repeat,
                presence,
                frequency,
                pos,
            );
        }
    }
    Ok(())
}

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
        min_p,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::Sample` here");
    };
    // `sample_topk.comp` gathers candidates into `shared float gval[KMAX]`; a top_k of 1
    // is greedy and belongs to `Op::Argmax`. `top_k == 0` runs full-vocabulary mode using
    // `SAMPLE_KMAX` candidates plus 512 f32 for per-workgroup (max, sum_exp) pairs.
    let k = *top_k as usize;
    if k != 0 && !(2..=crate::kernels::SAMPLE_KMAX).contains(&k) {
        return Err(be(format!(
            "vulkan adapter: Op::Sample top_k {top_k} is outside the GPU sampler's \
             0 or 2..={} range",
            crate::kernels::SAMPLE_KMAX
        )));
    }
    let cand_bytes = if k == 0 {
        (2 * 256 * crate::kernels::SAMPLE_KMAX + 512) * 4
    } else {
        2 * 256 * k * 4
    };
    let cand = pooled(pool, be_, "sample_cand", cand_bytes)?;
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
                *min_p,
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
                *min_p,
            );
        }
    }
    Ok(())
}

pub(in crate::adapter) fn eb_sample(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        be_,
        rec,
        graph,
        pool,
        ..
    } = cx;
    infr_core::graph::check_eb_sample(graph, op).map_err(|e| be(format!("vulkan {e}")))?;
    let Op::EbSample {
        x,
        draws,
        dst_argmax,
        dst_entropy,
        dst_sampled,
        dst_max,
        dst_z,
        rows,
        n,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::EbSample` here");
    };
    let rows = *rows as usize;
    // `dg_eb_sample.comp` reads `u[row]` and takes the temperature as a push constant, so the
    // value behind the draws is read here, on the host.
    let draws = r(*draws)?;
    let temp_inv = read_f32_at(be_, draws, rows)?;
    let dummy_max = match dst_max {
        Some(_) => None,
        None => Some(pooled(pool, be_, "eb_max_dummy", rows * 4)?),
    };
    let dummy_z = match dst_z {
        Some(_) => None,
        None => Some(pooled(pool, be_, "eb_z_dummy", rows * 4)?),
    };
    let max_out: &dyn Buffer = match dst_max {
        Some(id) => r(*id)?,
        None => pool[&dummy_max.expect("pooled above")].as_ref(),
    };
    let z_out: &dyn Buffer = match dst_z {
        Some(id) => r(*id)?,
        None => pool[&dummy_z.expect("pooled above")].as_ref(),
    };
    rec.dg_eb_sample(
        r(*x)?,
        draws,
        r(*dst_argmax)?,
        r(*dst_entropy)?,
        r(*dst_sampled)?,
        max_out,
        z_out,
        rows,
        *n as usize,
        temp_inv,
    );
    Ok(())
}

pub(in crate::adapter) fn exp_sparse_soft(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        be_,
        rec,
        graph,
        pool,
        ..
    } = cx;
    infr_core::graph::check_exp_sparse_soft(graph, op).map_err(|e| be(format!("vulkan {e}")))?;
    let Op::ExpSparseSoft {
        x,
        table,
        dst,
        dst_dropped,
        scale,
        scale_buf,
        rows,
        vocab,
        ne,
        k,
    } = *op
    else {
        unreachable!("`lower_op` sends only `Op::ExpSparseSoft` here");
    };
    // The temperature is a push constant (the plan is re-recorded per execute, like EbSample's
    // temperature), read from the per-step scale buffer when the build supplies one.
    let temp_inv = match scale_buf {
        Some(sb) => read_f32_at(be_, r(sb)?, 0)?,
        None => scale,
    };
    let dummy_dropped = match dst_dropped {
        Some(_) => None,
        None => Some(pooled(pool, be_, "exp_sparse_dropped", rows as usize * 4)?),
    };
    let dropped: &dyn Buffer = match dst_dropped {
        Some(id) => r(id)?,
        None => pool[&dummy_dropped.expect("pooled above")].as_ref(),
    };
    rec.exp_sparse_sc(
        r(x)?,
        r(table)?,
        r(dst)?,
        dropped,
        rows as usize,
        vocab as usize,
        ne as usize,
        k as usize,
        temp_inv,
    );
    Ok(())
}

/// Element `index` of an f32 buffer the host wrote: straight from the mapping where the buffer is
/// host-visible (no submit, no sync), else through `download`.
fn read_f32_at(be_: &VulkanBackend, buf: &dyn Buffer, index: usize) -> Result<f32> {
    let end = (index + 1) * 4;
    if buf.len_bytes() < end {
        return Err(be(format!(
            "vulkan adapter: a {}-byte buffer has no f32 at index {index}",
            buf.len_bytes()
        )));
    }
    if let Some(ptr) = buf
        .as_any()
        .downcast_ref::<crate::VkBuffer>()
        .and_then(crate::VkBuffer::mapped_ptr)
    {
        let mut b = [0u8; 4];
        // SAFETY: `mapped_ptr` covers the buffer's `len_bytes`, checked above to reach `end`, so the
        // four bytes before `end` are inside it; `b` is a local of four bytes.
        unsafe { std::ptr::copy_nonoverlapping(ptr.add(end - 4), b.as_mut_ptr(), 4) };
        return Ok(f32::from_le_bytes(b));
    }
    let mut bytes = vec![0u8; end];
    be_.download(buf, &mut bytes)?;
    Ok(f32::from_le_bytes(
        bytes[end - 4..].try_into().expect("four bytes"),
    ))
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
