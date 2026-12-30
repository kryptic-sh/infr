//! `lower_op`'s arms for the norms, softmax, RoPE and the hyper-connection mixes.

use super::*;

/// Capacity of the `shared float xs[]` head buffer in `qk_norm_rope.comp` and
/// `qk_norm_rope_interleaved.comp`, which are built with this limit; the `Op::QkNormRope` arm
/// ([`qk_norm_rope`]) refuses a wider head.
pub(in crate::adapter) const QK_NORM_ROPE_MAX_HD: u32 = crate::recorder::QK_NORM_ROPE_MAX_HD as u32;

/// Can `cache` be a sliding-window RING — fewer rows than positions, written at `pos % rows`? The
/// runner ring-sizes only caches a sliding-window attention reads (`kv_ring_wanted`), so a cache
/// no `AttnMask::SlidingWindow` `Op::Attention` reads is always full-context.
fn may_be_ring_cache(graph: &Graph, cache: TensorId) -> bool {
    graph.ops.iter().any(|op| {
        matches!(op, Op::Attention { k_cache, v_cache, mask: AttnMask::SlidingWindow(_), .. }
            if *k_cache == cache || *v_cache == cache)
    })
}

/// Refuse a strided `x` on an op whose kernels read it densely; only `Op::QkNormRope` and the f16
/// NORM forward `Op::Rope` have strided builds.
fn refuse_strided_x(x_stride: u32, what: &str) -> Result<()> {
    if x_stride != 0 {
        return Err(be(format!(
            "vulkan adapter: {what} with x_stride {x_stride} has no kernel — only \
             Op::QkNormRope and f16 Rope read a strided x"
        )));
    }
    Ok(())
}

/// Refuse a stream count wider than the fixed-size private array `hyper_mix.comp` holds a token's
/// mixing matrix in. The kernel cannot bounds-check itself — an out-of-range private-array write
/// is undefined — so the refusal has to happen here, before the dispatch.
fn hyper_check_hc(hc: u32, what: &str) -> Result<()> {
    let max = infr_core::graph::HYPER_CONNECT_MAX_MULT;
    if hc < 1 || hc > max {
        return Err(be(format!(
            "{what}: hc_mult {hc} outside the supported 1..={max} (every shipped DeepSeek V4 \
             config uses 4; hyper_mix.comp holds a token's whole hc*hc matrix in a private array \
             of HC_MAX*HC_MAX floats)"
        )));
    }
    Ok(())
}

pub(in crate::adapter) fn act_quant(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::ActQuant { x, dst, rows, dim } = op else {
        unreachable!("`lower_op` sends only `Op::ActQuant` here");
    };
    rec.act_quant(r(*x)?, r(*dst)?, *rows as usize, *dim as usize);
    Ok(())
}

pub(in crate::adapter) fn rmsnorm(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        be_,
        graph,
        bindings,
        op_idx,
        rec,
        fused_add,
        fused_rmsnorm_act_quant,
        fused_mla_kv,
        mode,
        pool,
        mmv_memo,
        ..
    } = cx;
    let Op::RmsNorm {
        x,
        weight,
        dst,
        rows,
        dim,
        eps,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::RmsNorm` here");
    };
    let (rows_n, dim_n) = (*rows as usize, *dim as usize);
    if fused_rmsnorm_act_quant.contains_key(&op_idx)
        && graph.desc(*x).dtype == infr_core::DType::F32
        && graph.desc(*weight).dtype == infr_core::DType::F32
        && graph.desc(*dst).dtype == infr_core::DType::F32
    {
        rec.rmsnorm_act_quant(r(*x)?, r(*weight)?, r(*dst)?, rows_n, dim_n, *eps);
        return Ok(());
    }
    // An aliased `x == y` past the 1024-element shard width falls back to the non-wide
    // single-workgroup kernel, which is race-free for an in-place norm; keep it unfused so the
    // separate wide rmsnorm runs. `rows > 1` always uses the unsharded 256-thread kernel.
    let shard_ok = crate::adapter::arena_scratch::q8_shard_ok(
        rows_n,
        dim_n,
        crate::buffer::buffers_overlap(r(*x)?, r(*dst)?),
    );
    if let Some(&plan) = fused_mla_kv.get(&op_idx) {
        let (key_len, kv_lora, qk_rope, rows) =
            (plan.key_len, plan.kv_lora, plan.qk_rope, plan.rows as usize);
        if kv_lora == 0
            || qk_rope == 0
            || !qk_rope.is_multiple_of(2)
            || key_len != kv_lora + qk_rope
        {
            return Err(be(format!(
                "vulkan adapter: mla_kv_norm_rope_write shape key_len {key_len} / kv_lora \
                 {kv_lora} / qk_rope {qk_rope} is not a valid MLA key row"
            )));
        }
        if graph.desc(plan.cache).dtype != infr_core::DType::F16 {
            return Err(be(
                "vulkan adapter: mla_kv_norm_rope_write requires an F16 cache",
            ));
        }
        let rope_pos = match mode {
            RopeMode::Static(map) => *map.get(&(plan.positions.0, plan.rows)).ok_or_else(|| {
                be("vulkan adapter: mla_kv_norm_rope_write has no positions entry")
            })?,
            // Static-only: eligibility refuses every such graph replay (`Op::Mla` / `Op::LightningIndexer` / f32 `Rope`).
            RopeMode::Dynamic(_) => {
                return Err(be(
                    "vulkan adapter: fused mla_kv_norm_rope_write is static-only",
                ));
            }
        };
        if plan.rows > 1 && rope_pos.step != 1 {
            return Err(be(format!(
                "vulkan adapter: fused mla_kv_norm_rope_write requires unit position stride, got {}",
                rope_pos.step
            )));
        }
        let ff = match plan.freq_factors {
            Some(f) => Some(r(f)?),
            None => None,
        };
        let rf = be_.rope_freq_table(plan.theta, qk_rope as usize)?;
        rec.mla_kv_norm_rope_write(
            r(plan.src)?,
            r(plan.weight)?,
            &*rf,
            ff,
            r(plan.cache)?,
            rows,
            key_len as usize,
            kv_lora as usize,
            qk_rope as usize,
            plan.pos as usize,
            rope_pos.base,
            plan.eps,
        );
        return Ok(());
    }
    let width_fuses = be_.tuning().rmsnorm_q8_width_fuses(rows_n, dim_n);
    let kernel_ok = if rows_n == 1 {
        // At one row, only a build that quantizes the row without looping: the narrow
        // one up to 256 elements, the wide one above that.
        dim_n <= 256
            || (be_.tuning().rmsnorm_wide
                && be_.admits(
                    crate::kernels::rmsnorm_wide_q8_spv(),
                    crate::spec::Shape::Pinned(32),
                ))
    } else {
        be_.admits(
            crate::kernels::rmsnorm_q8_spv(),
            crate::spec::Shape::Pinned(32),
        )
    };
    if rows_n > 0
        && dim_n > 0
        && dim_n.is_multiple_of(32)
        && be_.tuning().rmsnorm_fuse_q8
        && width_fuses
        && kernel_ok
        && shard_ok
        && graph.desc(*x).dtype == infr_core::DType::F32
        && graph.desc(*dst).dtype == infr_core::DType::F32
        && let Some(consumer) =
            next_linear_q8_consumer(be_, bindings, graph, fused_add, op_idx, *dst, rows_n, dim_n)
    {
        let q8 = alloc_q8_pooled(pool, be_, consumer.alloc_rows, dim_n, consumer.tags)?;
        if let Some(lo_tags) = consumer.lo_tags {
            let (qlo, slo) = alloc_q8_lo_pooled(pool, be_, consumer.alloc_rows, dim_n, lo_tags)?;
            rec.rmsnorm_q8_lo(
                r(*x)?,
                r(*weight)?,
                r(*dst)?,
                pool[&q8.qa].as_ref(),
                pool[&q8.dact].as_ref(),
                pool[&q8.sact].as_ref(),
                pool[&qlo].as_ref(),
                pool[&slo].as_ref(),
                rows_n,
                dim_n,
                *eps,
            );
            *mmv_memo = Some(MmvMemo::mmq(
                *dst,
                rows_n,
                dim_n,
                consumer.memo_tag,
                q8.qa,
                q8.dact,
                q8.sact,
                Some((qlo, slo)),
            ));
        } else {
            rec.rmsnorm_q8(
                r(*x)?,
                r(*weight)?,
                r(*dst)?,
                pool[&q8.qa].as_ref(),
                pool[&q8.dact].as_ref(),
                pool[&q8.sact].as_ref(),
                rows_n,
                dim_n,
                *eps,
            );
            *mmv_memo = Some(MmvMemo::q8(*dst, rows_n, dim_n, consumer.memo_tag, &q8));
        }
        return Ok(());
    }
    rec.rmsnorm(r(*x)?, r(*weight)?, r(*dst)?, rows_n, dim_n, *eps);
    Ok(())
}

/// Fused `Add(a, b -> add_dst) + RmsNorm(add_dst, w -> dst)`: computes `res = a + b` (updating
/// `add_dst`) and `dst = rmsnorm(a + b) * w`, optionally fusing the `quant_q8` for the next
/// consumer `Linear` (mirroring [`rmsnorm`]'s `-DQ8` path).
pub(in crate::adapter) fn add_rmsnorm(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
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
    let Op::Add {
        a,
        b,
        dst: residual,
        ..
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::Add` here");
    };
    let norm_idx = op_idx + 1;
    let Op::RmsNorm {
        weight,
        dst,
        rows,
        dim,
        eps,
        ..
    } = graph
        .ops
        .get(norm_idx)
        .expect("an `add_rms_norm` plan always has the RmsNorm at idx + 1")
    else {
        unreachable!("`add_rms_norm` plans only an `Op::Add` followed by `Op::RmsNorm`");
    };
    let (rows_n, dim_n) = (*rows as usize, *dim as usize);
    // In-place residual add (`residual`/`dst` aliasing `a` or `b`) past the 1024-element shard
    // width takes the non-wide single-workgroup kernel, which is race-free for an in-place add;
    // keep it unfused so the separate wide add+rmsnorm runs. `rows > 1` always uses the
    // unsharded 256-thread kernel.
    let shard_ok = crate::adapter::arena_scratch::q8_shard_ok(
        rows_n,
        dim_n,
        crate::buffer::buffers_overlap(r(*a)?, r(*residual)?)
            || crate::buffer::buffers_overlap(r(*b)?, r(*residual)?)
            || crate::buffer::buffers_overlap(r(*a)?, r(*dst)?)
            || crate::buffer::buffers_overlap(r(*b)?, r(*dst)?),
    );
    let q8_ok = be_.admits(
        crate::kernels::add_rmsnorm_q8_spv(),
        crate::spec::Shape::Pinned(32),
    );
    let wide_q8_ok = be_.admits(
        crate::kernels::add_rmsnorm_wide_q8_spv(),
        crate::spec::Shape::Pinned(32),
    );
    let width_fuses = be_.tuning().rmsnorm_q8_width_fuses(rows_n, dim_n);
    let kernel_ok = if rows_n == 1 {
        // At one row, only a build that quantizes the row without looping: the narrow
        // one up to 256 elements, the wide one above that.
        (dim_n <= 256 && q8_ok) || (be_.tuning().rmsnorm_wide && wide_q8_ok)
    } else {
        q8_ok
    };
    if rows_n > 0
        && dim_n > 0
        && dim_n.is_multiple_of(32)
        && be_.tuning().rmsnorm_fuse_q8
        && width_fuses
        && kernel_ok
        && shard_ok
        && graph.desc(*a).dtype == infr_core::DType::F32
        && graph.desc(*b).dtype == infr_core::DType::F32
        && graph.desc(*weight).dtype == infr_core::DType::F32
        && graph.desc(*residual).dtype == infr_core::DType::F32
        && graph.desc(*dst).dtype == infr_core::DType::F32
        && let Some(consumer) = next_linear_q8_consumer_at(
            be_,
            bindings,
            graph,
            fused_add,
            norm_idx + 1,
            *dst,
            rows_n,
            dim_n,
        )
    {
        let q8 = alloc_q8_pooled(pool, be_, consumer.alloc_rows, dim_n, consumer.tags)?;
        if let Some(lo_tags) = consumer.lo_tags {
            let (qlo, slo) = alloc_q8_lo_pooled(pool, be_, consumer.alloc_rows, dim_n, lo_tags)?;
            rec.add_rmsnorm_q8_lo(
                r(*a)?,
                r(*b)?,
                r(*weight)?,
                r(*residual)?,
                r(*dst)?,
                pool[&q8.qa].as_ref(),
                pool[&q8.dact].as_ref(),
                pool[&q8.sact].as_ref(),
                pool[&qlo].as_ref(),
                pool[&slo].as_ref(),
                rows_n,
                dim_n,
                *eps,
            );
            *mmv_memo = Some(MmvMemo::mmq(
                *dst,
                rows_n,
                dim_n,
                consumer.memo_tag,
                q8.qa,
                q8.dact,
                q8.sact,
                Some((qlo, slo)),
            ));
        } else {
            rec.add_rmsnorm_q8(
                r(*a)?,
                r(*b)?,
                r(*weight)?,
                r(*residual)?,
                r(*dst)?,
                pool[&q8.qa].as_ref(),
                pool[&q8.dact].as_ref(),
                pool[&q8.sact].as_ref(),
                rows_n,
                dim_n,
                *eps,
            );
            *mmv_memo = Some(MmvMemo::q8(*dst, rows_n, dim_n, consumer.memo_tag, &q8));
        }
        return Ok(());
    }
    rec.add_rmsnorm(
        r(*a)?,
        r(*b)?,
        r(*weight)?,
        r(*residual)?,
        r(*dst)?,
        rows_n,
        dim_n,
        *eps,
    );
    Ok(())
}

pub(in crate::adapter) fn rmsnorm_add(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::RmsNormAdd {
        x,
        weight,
        dst,
        rows,
        dim,
        eps,
        scale,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::RmsNormAdd` here");
    };
    rec.rmsnorm_add(
        r(*x)?,
        r(*weight)?,
        r(*dst)?,
        *rows as usize,
        *dim as usize,
        *eps,
        *scale,
    );
    Ok(())
}

/// Mean-centred LayerNorm (deepseek32's `indexer_k_norm`) — the family's one non-RMS norm.
pub(in crate::adapter) fn layernorm(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        be_,
        graph,
        op_idx,
        mode,
        rec,
        fused_indexer_kv,
        ..
    } = cx;
    let Op::LayerNorm {
        x,
        weight,
        bias,
        dst,
        rows,
        dim,
        eps,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::LayerNorm` here");
    };
    if let Some(&plan) = fused_indexer_kv.get(&op_idx) {
        let (rows, hd, rd) = (
            plan.rows as usize,
            plan.head_dim as usize,
            plan.rope_dim as usize,
        );
        let max_hd = infr_core::fusion::INDEXER_KV_WRITE_MAX_HD;
        if hd > max_hd as usize {
            return Err(be(format!(
                "vulkan adapter: indexer_kv_write head_dim {hd} exceeds the kernel's \
                 {max_hd}-element shared staging"
            )));
        }
        if rd == 0 || !rd.is_multiple_of(2) || rd > hd {
            return Err(be(format!(
                "vulkan adapter: indexer_kv_write rope_dim {rd} / head_dim {hd} has no kernel"
            )));
        }
        if graph.desc(plan.cache).dtype != infr_core::DType::F16 {
            return Err(be("vulkan adapter: indexer_kv_write requires an F16 cache"));
        }
        let rope_pos = match mode {
            RopeMode::Static(map) => *map
                .get(&(plan.positions.0, plan.rows))
                .ok_or_else(|| be("vulkan adapter: indexer_kv_write has no positions entry"))?,
            // Static-only: eligibility refuses every such graph replay (`Op::Mla` / `Op::LightningIndexer` / f32 `Rope`).
            RopeMode::Dynamic(_) => {
                return Err(be("vulkan adapter: fused indexer_kv_write is static-only"));
            }
        };
        if plan.rows > 1 && rope_pos.step != 1 {
            return Err(be(format!(
                "vulkan adapter: fused indexer_kv_write requires unit position stride, got {}",
                rope_pos.step
            )));
        }
        let ff = match plan.freq_factors {
            Some(f) => Some(r(f)?),
            None => None,
        };
        let rf = be_.rope_freq_table(plan.theta, rd)?;
        rec.indexer_kv_write(
            r(plan.x)?,
            r(plan.weight)?,
            r(plan.bias)?,
            &*rf,
            ff,
            r(plan.cache)?,
            rows,
            hd,
            rd,
            plan.pos as usize,
            rope_pos.base,
            plan.eps,
        );
        return Ok(());
    }
    rec.layernorm(
        r(*x)?,
        r(*weight)?,
        r(*bias)?,
        r(*dst)?,
        *rows as usize,
        *dim as usize,
        *eps,
    );
    Ok(())
}

/// Row-wise softmax over `dim` columns (diffusion-gemma's in-graph self-conditioning — see
/// docs/models/diffusion-gemma.md's Phase-B and the reference's `dg_canvas_embed`). `scale_buf`
/// (Some only on the DiffusionGemma denoise SC path — see its doc in `infr_core::graph`)
/// reads the scale from a device buffer instead of the push-constant `scale` field, so this
/// cached/replayed plan can vary the softmax temperature every step without rebuilding.
pub(in crate::adapter) fn softmax(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::Softmax {
        x,
        dst,
        rows,
        dim,
        scale,
        scale_buf,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::Softmax` here");
    };
    match scale_buf {
        Some(sb) => rec.softmax_dyn(r(*x)?, r(*sb)?, r(*dst)?, *rows as usize, *dim as usize),
        None => rec.softmax(r(*x)?, r(*dst)?, *rows as usize, *dim as usize, *scale),
    };
    Ok(())
}

/// Fused per-head RMSNorm + RoPE. KV-write fusion (see `infr_core::fusion::plan_kv_write`):
/// a QkNormRope whose dst feeds an immediately-following WriteKv is redirected to write the
/// KV cache directly at row `pos` (its WriteKv is skipped). Static uses the pos push
/// constant + `out_base=pos`; Dynamic uses `qk_norm_rope_dyn` (pos from `params`,
/// `out_base_mul` 1 for the cache write, 0 for Q).
pub(in crate::adapter) fn qk_norm_rope(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        be_,
        graph,
        op_idx,
        rec,
        fused_kv_write,
        mode,
        ..
    } = cx;
    let Op::QkNormRope {
        x,
        weight,
        positions,
        dst,
        rows,
        n_head,
        head_dim,
        rope_dim,
        theta,
        eps,
        freq_factors,
        x_stride,
        x_off,
        x_head_stride,
        ..
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::QkNormRope` here");
    };
    // `fused` carries the WRITE ROW (already `pos % cap_rows` for an SWA ring cache — see
    // `infr_core::fusion::plan_kv_write`); `kcap` is the fused cache's row capacity for the
    // DYNAMIC path, where the row must be derived from the live params pos in-kernel (the
    // ring modulo rides the same params channel as the pos itself — never a baked
    // constant).
    // `qk_norm_rope.comp` stages one head in `shared float xs[QK_NORM_ROPE_MAX_HD]`.
    if *head_dim > QK_NORM_ROPE_MAX_HD {
        return Err(be(format!(
            "vulkan adapter: Op::QkNormRope head_dim {head_dim} exceeds the kernel's \
             {QK_NORM_ROPE_MAX_HD}-element shared head buffer"
        )));
    }
    let (out_buf, fused, kcap, cache_q8) = if let Some(kv) = fused_kv_write.get(&op_idx) {
        let cache = kv.cache();
        let row = (*n_head as usize) * (*head_dim as usize);
        let cap_rows = graph.desc(cache).numel() / row.max(1);
        (
            r(cache)?,
            Some(kv.pos()),
            cap_rows,
            matches!(graph.desc(cache).dtype, infr_core::DType::Q8_0),
        )
    } else {
        (r(*dst)?, None, 0, false)
    };
    if cache_q8 && kcap == 0 {
        return Err(be(
            "vulkan adapter: Q8_0 fused QkNormRope write needs a non-zero cache row capacity",
        ));
    }
    // #74: fork to the BDA path ONLY when the fused K write lands in the KV cache (which
    // exposes a device address); the un-fused Q-scratch write (Activations, no address) stays
    // on the bound build. `out_buf` stays bound at its write slot in the `_at` method for the
    // store→read barrier. Bit-identical to the bound dispatch.
    let y_addr = out_buf.device_addr();
    // The per-pair frequencies, the CPU reference's table (bit-identical angles).
    let rf = be_.rope_freq_table(*theta, *rope_dim as usize)?;
    match mode {
        RopeMode::Static(rope_pos) => {
            let pos = rope_pos[&(positions.0, *rows)];
            let ff = match freq_factors {
                Some(f) => Some(r(*f)?),
                None => None,
            };
            if cache_q8 {
                let a = y_addr.ok_or_else(|| {
                    be("vulkan adapter: fused Q8 QkNormRope cache has no device address")
                })?;
                rec.qk_norm_rope_q8_at_step(
                    r(*x)?,
                    r(*weight)?,
                    out_buf,
                    a,
                    *rows as usize,
                    *n_head as usize,
                    *head_dim as usize,
                    *rope_dim as usize,
                    *theta,
                    &*rf,
                    pos.base,
                    pos.step,
                    fused.unwrap_or(0),
                    *eps,
                    kcap,
                    ff,
                    *x_off as usize,
                    *x_stride as usize,
                    *x_head_stride as usize,
                );
            } else {
                match y_addr {
                    Some(a) => rec.qk_norm_rope_at_step(
                        r(*x)?,
                        r(*weight)?,
                        out_buf,
                        a,
                        *rows as usize,
                        *n_head as usize,
                        *head_dim as usize,
                        *rope_dim as usize,
                        *theta,
                        &*rf,
                        pos.base,
                        pos.step,
                        fused.unwrap_or(0),
                        *eps,
                        ff,
                        *x_off as usize,
                        *x_stride as usize,
                        *x_head_stride as usize,
                    ),
                    None => rec.qk_norm_rope_step(
                        r(*x)?,
                        r(*weight)?,
                        out_buf,
                        *rows as usize,
                        *n_head as usize,
                        *head_dim as usize,
                        *rope_dim as usize,
                        *theta,
                        &*rf,
                        pos.base,
                        pos.step,
                        fused.unwrap_or(0),
                        *eps,
                        ff,
                        *x_off as usize,
                        *x_stride as usize,
                        *x_head_stride as usize,
                    ),
                }
            }
        }
        RopeMode::Dynamic(params) => {
            // gemma4 proportional RoPE (full-attention layers): the ff divisors bind via
            // the `qk_norm_rope_dyn_ff` variant — pos still comes from `params`.
            let ff = match freq_factors {
                Some(f) => Some(r(*f)?),
                None => None,
            };
            // `out_base_mul` is the 0/1 multiplier the shader scales by pos (then internally
            // by nheads*hd): 1 → write cache row pos, 0 → write row 0 of the Q scratch.
            let out_base_mul = usize::from(fused.is_some());
            if cache_q8 {
                let a = y_addr.ok_or_else(|| {
                    be("vulkan adapter: fused Q8 QkNormRope cache has no device address")
                })?;
                rec.qk_norm_rope_q8_dyn_at(
                    r(*x)?,
                    r(*weight)?,
                    *params,
                    ff,
                    out_buf,
                    a,
                    *rows as usize,
                    *n_head as usize,
                    *head_dim as usize,
                    *rope_dim as usize,
                    *theta,
                    &*rf,
                    out_base_mul,
                    *eps,
                    kcap,
                    *x_off as usize,
                    *x_stride as usize,
                    *x_head_stride as usize,
                );
            } else {
                let kc = if out_base_mul > 0 { kcap } else { 0 };
                match y_addr {
                    Some(a) => rec.qk_norm_rope_dyn_at(
                        r(*x)?,
                        r(*weight)?,
                        *params,
                        ff,
                        out_buf,
                        a,
                        *rows as usize,
                        *n_head as usize,
                        *head_dim as usize,
                        *rope_dim as usize,
                        *theta,
                        &*rf,
                        out_base_mul,
                        *eps,
                        kc,
                        *x_off as usize,
                        *x_stride as usize,
                        *x_head_stride as usize,
                    ),
                    None => rec.qk_norm_rope_dyn(
                        r(*x)?,
                        r(*weight)?,
                        *params,
                        ff,
                        out_buf,
                        *rows as usize,
                        *n_head as usize,
                        *head_dim as usize,
                        *rope_dim as usize,
                        *theta,
                        &*rf,
                        out_base_mul,
                        *eps,
                        kc,
                        *x_off as usize,
                        *x_stride as usize,
                        *x_head_stride as usize,
                    ),
                }
            }
        }
    }
    Ok(())
}

/// Standalone RoPE (llama: no q/k-norm; INTERLEAVED pairs — llama.cpp's ROPE_TYPE_NORM).
/// An f16 dst takes the same fused shapes as QkNormRope: the kv_write peephole redirects
/// the K write into the cache, and Dynamic mode replays via `rope_f16_dyn` (pos from
/// `params`). The legacy f32 in-place form stays static-only. Every form has a
/// freq_factors build (`rope_ff` / `rope_f16_ff` / `rope_f16_dyn_ff` and their BDA twins).
pub(in crate::adapter) fn rope(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        be_,
        graph,
        op_idx,
        rec,
        fused_kv_write,
        fused_rope_gain,
        mode,
        ..
    } = cx;
    let Op::Rope {
        x,
        positions,
        dst,
        rows,
        n_head,
        head_dim,
        rope_dim,
        theta,
        freq_factors,
        neox,
        backward,
        x_stride,
        x_off,
        bias,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::Rope` here");
    };
    if let Some(&mul_idx) = fused_rope_gain.get(&op_idx) {
        let gain_vec = match graph.ops.get(mul_idx) {
            Some(Op::MulVec { vec, .. }) => *vec,
            _ => {
                return Err(be(
                    "vulkan adapter: fused rope_gain lacks its absorbed MulVec",
                ));
            }
        };
        if !*neox || *backward || *x_stride != 0 || *x_off != 0 || bias.is_some() || *x != *dst {
            return Err(be(
                "vulkan adapter: fused rope_gain only covers in-place NEOX f32 Rope",
            ));
        }
        let rope_pos = match mode {
            RopeMode::Static(map) => *map
                .get(&(positions.0, *rows))
                .ok_or_else(|| be("vulkan adapter: fused rope_gain has no positions entry"))?,
            // Static-only: eligibility refuses every such graph replay (`Op::Mla` / `Op::LightningIndexer` / f32 `Rope`).
            RopeMode::Dynamic(_) => {
                return Err(be("vulkan adapter: fused rope_gain is static-only"));
            }
        };
        if *rows > 1 && rope_pos.step != 1 {
            return Err(be(format!(
                "vulkan adapter: fused rope_gain requires unit position stride, got {}",
                rope_pos.step
            )));
        }
        let ff = match freq_factors {
            Some(f) => Some(r(*f)?),
            None => None,
        };
        let rf = be_.rope_freq_table(*theta, *rope_dim as usize)?;
        rec.rope_gain(
            r(*x)?,
            &*rf,
            ff,
            r(gain_vec)?,
            r(*dst)?,
            *rows as usize,
            *n_head as usize,
            *head_dim as usize,
            *rope_dim as usize,
            *theta,
            rope_pos.base,
        );
        return Ok(());
    }
    let f16_out = matches!(graph.desc(*dst).dtype, infr_core::DType::F16);
    // NEOX: only static builds carry `-DNEOX` (f32 and f16-out, plain/ff/strided/bias).
    // Record-once decode replay has no `-DNEOX` build, so refuse rather than silently rotate
    // the wrong element pairs.
    if *neox && !matches!(mode, RopeMode::Static(_)) {
        return Err(be(
            "vulkan adapter: NEOX Rope unsupported on record-once decode replay",
        ));
    }
    // Same for BACKWARD (deepseek4's attention-output de-rope, `Op::Rope::backward`):
    // only the static f32 NORM builds carry `-DBACKWARD`. A dropped sign is the same class
    // of silent-wrong-numbers as a dropped pairing, so refuse.
    if *backward && (f16_out || *neox || !matches!(mode, RopeMode::Static(_))) {
        return Err(be(
            "vulkan adapter: backward (de-)Rope unsupported on this path (f16-out / NEOX / \
             record-once decode have no -DBACKWARD kernel build)",
        ));
    }
    let ff = freq_factors.map(r).transpose()?;
    let (out_buf, fused, cache_q8, l2norm, cap_rows) =
        if let Some(kv) = fused_kv_write.get(&op_idx).copied() {
            let cache = kv.cache();
            let row = (*n_head as usize) * (*head_dim as usize);
            let cap_rows = graph.desc(cache).numel() / row.max(1);
            (
                r(cache)?,
                Some(kv.pos()),
                matches!(graph.desc(cache).dtype, infr_core::DType::Q8_0),
                kv.is_l2norm(),
                cap_rows,
            )
        } else {
            (r(*dst)?, None, false, false, 0)
        };
    let (l2_w, l2_eps) = if l2norm {
        match graph.ops.get(op_idx + 1) {
            Some(Op::QkNorm {
                weight: Some(w),
                eps,
                ..
            }) => (Some(*w), *eps),
            _ => {
                return Err(be(
                    "vulkan adapter: fused post-RoPE norm chain lacks its QkNorm weight",
                ));
            }
        }
    } else {
        (None, 0.0)
    };
    if cache_q8 && cap_rows == 0 {
        return Err(be(
            "vulkan adapter: Q8_0 fused Rope write needs a non-zero cache row capacity",
        ));
    }
    // #74: fork to the BDA path when the fused K write lands in the KV cache (device address
    // present); the un-fused Q-scratch write stays bound. `out_buf` stays bound at its write
    // slot in the `_at` method for the store→read barrier.
    let y_addr = out_buf.device_addr();
    // The per-pair frequencies, the CPU reference's table (bit-identical angles).
    let rf = be_.rope_freq_table(*theta, *rope_dim as usize)?;
    let (rows_n, nh, hd, rd) = (
        *rows as usize,
        *n_head as usize,
        *head_dim as usize,
        *rope_dim as usize,
    );
    let addressed = bias.is_some() || *x_off != 0 || *x_stride != 0;
    if addressed {
        if !f16_out || *backward || freq_factors.is_some() || l2norm {
            return Err(be(
                "vulkan adapter: strided/bias Rope supports the f16 forward form only",
            ));
        }
        let bbuf = match bias {
            Some(b) => Some(r(*b)?),
            None => None,
        };
        let (xoff, xstride) = (*x_off as usize, *x_stride as usize);
        match mode {
            RopeMode::Static(rope_pos) => {
                let pos = rope_pos[&(positions.0, *rows)];
                let row0 = fused.unwrap_or(0);
                if *neox {
                    if cache_q8 {
                        return Err(be(
                            "vulkan adapter: strided/bias NEOX Rope does not support fused Q8 KV write",
                        ));
                    }
                    let (name, spv) = if bbuf.is_some() {
                        (
                            "rope_f16_bias_neox",
                            crate::kernels::rope_f16_bias_neox_spv as fn() -> &'static [u32],
                        )
                    } else {
                        (
                            "rope_f16_strided_neox",
                            crate::kernels::rope_f16_strided_neox_spv as fn() -> &'static [u32],
                        )
                    };
                    rec.rope_f16_addressed_step(
                        name,
                        spv,
                        r(*x)?,
                        bbuf,
                        out_buf,
                        rows_n,
                        nh,
                        hd,
                        rd,
                        *theta,
                        &*rf,
                        pos.base,
                        pos.step,
                        row0,
                        xoff,
                        xstride,
                    );
                } else if cache_q8 {
                    let a = y_addr.ok_or_else(|| {
                        be("vulkan adapter: fused Q8 KV write cache has no device address")
                    })?;
                    let (name, spv) = if bbuf.is_some() {
                        (
                            "rope_f16_q8_bias_bda",
                            crate::kernels::rope_f16_q8_bias_bda_spv as fn() -> &'static [u32],
                        )
                    } else {
                        (
                            "rope_f16_q8_strided_bda",
                            crate::kernels::rope_f16_q8_strided_bda_spv as fn() -> &'static [u32],
                        )
                    };
                    rec.rope_f16_addressed_at_step(
                        name,
                        spv,
                        r(*x)?,
                        bbuf,
                        out_buf,
                        a,
                        rows_n,
                        nh,
                        hd,
                        rd,
                        *theta,
                        &*rf,
                        pos.base,
                        pos.step,
                        row0,
                        xoff,
                        xstride,
                        cap_rows,
                    );
                } else if let Some(a) = y_addr {
                    let (name, spv) = if bbuf.is_some() {
                        (
                            "rope_f16_bias_bda",
                            crate::kernels::rope_f16_bias_bda_spv as fn() -> &'static [u32],
                        )
                    } else {
                        (
                            "rope_f16_strided_bda",
                            crate::kernels::rope_f16_strided_bda_spv as fn() -> &'static [u32],
                        )
                    };
                    rec.rope_f16_addressed_at_step(
                        name,
                        spv,
                        r(*x)?,
                        bbuf,
                        out_buf,
                        a,
                        rows_n,
                        nh,
                        hd,
                        rd,
                        *theta,
                        &*rf,
                        pos.base,
                        pos.step,
                        row0,
                        xoff,
                        xstride,
                        0,
                    );
                } else {
                    let (name, spv) = if bbuf.is_some() {
                        (
                            "rope_f16_bias",
                            crate::kernels::rope_f16_bias_spv as fn() -> &'static [u32],
                        )
                    } else {
                        (
                            "rope_f16_strided",
                            crate::kernels::rope_f16_strided_spv as fn() -> &'static [u32],
                        )
                    };
                    rec.rope_f16_addressed_step(
                        name,
                        spv,
                        r(*x)?,
                        bbuf,
                        out_buf,
                        rows_n,
                        nh,
                        hd,
                        rd,
                        *theta,
                        &*rf,
                        pos.base,
                        pos.step,
                        row0,
                        xoff,
                        xstride,
                    );
                }
                return Ok(());
            }
            RopeMode::Dynamic(params) => {
                let out_base_mul = usize::from(fused.is_some());
                let ring_cap = if !cache_q8
                    && fused.is_some()
                    && let Some(kv) = fused_kv_write.get(&op_idx).copied()
                    && may_be_ring_cache(graph, kv.cache())
                {
                    cap_rows
                } else {
                    0
                };
                if cache_q8 {
                    let a = y_addr.ok_or_else(|| {
                        be("vulkan adapter: fused Q8 KV write cache has no device address")
                    })?;
                    let (name, spv) = if bbuf.is_some() {
                        (
                            "rope_f16_q8_dyn_bias_bda",
                            crate::kernels::rope_f16_q8_dyn_bias_bda_spv as fn() -> &'static [u32],
                        )
                    } else {
                        (
                            "rope_f16_q8_dyn_strided_bda",
                            crate::kernels::rope_f16_q8_dyn_strided_bda_spv
                                as fn() -> &'static [u32],
                        )
                    };
                    rec.rope_f16_addressed_dyn(
                        name,
                        spv,
                        r(*x)?,
                        *params,
                        bbuf,
                        out_buf,
                        Some(a),
                        rows_n,
                        nh,
                        hd,
                        rd,
                        *theta,
                        &*rf,
                        out_base_mul,
                        xoff,
                        xstride,
                        cap_rows,
                    );
                } else if let Some(a) = y_addr {
                    let (name, spv) = if bbuf.is_some() {
                        (
                            "rope_f16_dyn_bias_bda",
                            crate::kernels::rope_f16_dyn_bias_bda_spv as fn() -> &'static [u32],
                        )
                    } else {
                        (
                            "rope_f16_dyn_strided_bda",
                            crate::kernels::rope_f16_dyn_strided_bda_spv as fn() -> &'static [u32],
                        )
                    };
                    rec.rope_f16_addressed_dyn_ring(
                        name,
                        spv,
                        r(*x)?,
                        *params,
                        bbuf,
                        out_buf,
                        Some(a),
                        rows_n,
                        nh,
                        hd,
                        rd,
                        *theta,
                        &*rf,
                        out_base_mul,
                        xoff,
                        xstride,
                        0,
                        ring_cap,
                    );
                } else {
                    let (name, spv) = if bbuf.is_some() {
                        (
                            "rope_f16_dyn_bias",
                            crate::kernels::rope_f16_dyn_bias_spv as fn() -> &'static [u32],
                        )
                    } else {
                        (
                            "rope_f16_dyn_strided",
                            crate::kernels::rope_f16_dyn_strided_spv as fn() -> &'static [u32],
                        )
                    };
                    rec.rope_f16_addressed_dyn_ring(
                        name,
                        spv,
                        r(*x)?,
                        *params,
                        bbuf,
                        out_buf,
                        None,
                        rows_n,
                        nh,
                        hd,
                        rd,
                        *theta,
                        &*rf,
                        out_base_mul,
                        xoff,
                        xstride,
                        0,
                        ring_cap,
                    );
                }
                return Ok(());
            }
        }
    }
    match mode {
        RopeMode::Static(rope_pos) => {
            let pos = rope_pos[&(positions.0, *rows)];
            if fused.is_some() {
                let row0 = fused.unwrap_or(0);
                if l2norm {
                    let a = y_addr.ok_or_else(|| {
                        be("vulkan adapter: fused KV write cache has no device address")
                    })?;
                    let w = r(l2_w.expect("planner always supplies a chain weight"))?;
                    if cache_q8 {
                        rec.rope_f16_l2norm_q8_at_step(
                            r(*x)?,
                            w,
                            out_buf,
                            a,
                            rows_n,
                            nh,
                            hd,
                            rd,
                            *theta,
                            &*rf,
                            pos.base,
                            pos.step,
                            row0,
                            l2_eps,
                            cap_rows,
                            ff,
                        );
                    } else {
                        rec.rope_f16_l2norm_at_step(
                            r(*x)?,
                            w,
                            out_buf,
                            a,
                            rows_n,
                            nh,
                            hd,
                            rd,
                            *theta,
                            &*rf,
                            pos.base,
                            pos.step,
                            row0,
                            l2_eps,
                            cap_rows,
                            ff,
                        );
                    }
                } else if cache_q8 {
                    let a = y_addr.ok_or_else(|| {
                        be("vulkan adapter: fused Q8 KV write cache has no device address")
                    })?;
                    rec.rope_f16_q8_at_step(
                        r(*x)?,
                        out_buf,
                        a,
                        rows_n,
                        nh,
                        hd,
                        rd,
                        *theta,
                        &*rf,
                        pos.base,
                        pos.step,
                        row0,
                        cap_rows,
                        ff,
                    );
                } else {
                    match y_addr {
                        Some(a) => rec.rope_f16_at_step(
                            r(*x)?,
                            out_buf,
                            a,
                            rows_n,
                            nh,
                            hd,
                            rd,
                            *theta,
                            &*rf,
                            pos.base,
                            pos.step,
                            row0,
                            ff,
                        ),
                        None => rec.rope_f16_step(
                            r(*x)?,
                            out_buf,
                            rows_n,
                            nh,
                            hd,
                            rd,
                            *theta,
                            &*rf,
                            pos.base,
                            pos.step,
                            row0,
                            ff,
                        ),
                    }
                }
            } else if f16_out {
                if *neox {
                    rec.rope_f16_neox_step(
                        r(*x)?,
                        out_buf,
                        rows_n,
                        nh,
                        hd,
                        rd,
                        *theta,
                        &*rf,
                        pos.base,
                        pos.step,
                        0,
                        ff,
                    );
                } else {
                    match y_addr {
                        Some(a) => rec.rope_f16_at_step(
                            r(*x)?,
                            out_buf,
                            a,
                            rows_n,
                            nh,
                            hd,
                            rd,
                            *theta,
                            &*rf,
                            pos.base,
                            pos.step,
                            0,
                            ff,
                        ),
                        None => rec.rope_f16_step(
                            r(*x)?,
                            out_buf,
                            rows_n,
                            nh,
                            hd,
                            rd,
                            *theta,
                            &*rf,
                            pos.base,
                            pos.step,
                            0,
                            ff,
                        ),
                    }
                }
            } else {
                rec.rope_step(
                    r(*x)?,
                    r(*dst)?,
                    rows_n,
                    nh,
                    hd,
                    rd,
                    *theta,
                    &*rf,
                    pos.base,
                    pos.step,
                    ff,
                    *neox,
                    *backward,
                );
            }
        }
        RopeMode::Dynamic(params) => {
            if let Some(kv) = fused_kv_write.get(&op_idx).copied() {
                let a = y_addr.ok_or_else(|| {
                    be("vulkan adapter: fused KV write cache has no device address")
                })?;
                if l2norm {
                    let w = r(l2_w.expect("planner always supplies a chain weight"))?;
                    if cache_q8 {
                        rec.rope_f16_l2norm_q8_dyn_at(
                            r(*x)?,
                            *params,
                            w,
                            out_buf,
                            a,
                            rows_n,
                            nh,
                            hd,
                            rd,
                            *theta,
                            &*rf,
                            1,
                            l2_eps,
                            cap_rows,
                            ff,
                        );
                    } else {
                        rec.rope_f16_l2norm_dyn_at(
                            r(*x)?,
                            *params,
                            w,
                            out_buf,
                            a,
                            rows_n,
                            nh,
                            hd,
                            rd,
                            *theta,
                            &*rf,
                            1,
                            l2_eps,
                            cap_rows,
                            ff,
                        );
                    }
                } else if cache_q8 {
                    rec.rope_f16_q8_dyn_at(
                        r(*x)?,
                        *params,
                        out_buf,
                        a,
                        rows_n,
                        nh,
                        hd,
                        rd,
                        *theta,
                        &*rf,
                        1,
                        cap_rows,
                        ff,
                    );
                } else {
                    let ring_cap = if may_be_ring_cache(graph, kv.cache()) {
                        cap_rows
                    } else {
                        0
                    };
                    rec.rope_f16_dyn_ring_at(
                        r(*x)?,
                        *params,
                        out_buf,
                        a,
                        rows_n,
                        nh,
                        hd,
                        rd,
                        *theta,
                        &*rf,
                        1,
                        ring_cap,
                        ff,
                    );
                }
            } else {
                if !f16_out {
                    return Err(be(
                        "vulkan adapter: dynamic decode f32 in-place Rope unsupported",
                    ));
                }
                match y_addr {
                    Some(a) => rec.rope_f16_dyn_at(
                        r(*x)?,
                        *params,
                        out_buf,
                        a,
                        rows_n,
                        nh,
                        hd,
                        rd,
                        *theta,
                        &*rf,
                        0,
                        ff,
                    ),
                    None => rec.rope_f16_dyn(
                        r(*x)?,
                        *params,
                        out_buf,
                        rows_n,
                        nh,
                        hd,
                        rd,
                        *theta,
                        &*rf,
                        0,
                        ff,
                    ),
                }
            }
        }
    }
    Ok(())
}

/// Per-head RMSNorm == rmsnorm over rows*n_head rows of head_dim (gemma4's weightless
/// V-norm passes a ones weight → out = x/rms; llama4's post-rope weightless Q/K L2-norm
/// runs in-place on the f16 rope scratch — `x`'s dtype picks the f16 or f32 kernel, `w`
/// (the ones-vector weight) stays f32 either way). `weight: None` (deepseek4's Q norm) is
/// the genuinely weightless build with no `w` binding at all.
pub(in crate::adapter) fn qk_norm(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        graph,
        op_idx,
        rec,
        fused_kv_write,
        mode,
        ..
    } = cx;
    let Op::QkNorm {
        x,
        weight,
        dst,
        rows,
        n_head,
        head_dim,
        eps,
        x_stride,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::QkNorm` here");
    };
    refuse_strided_x(*x_stride, "Op::QkNorm")?;
    let (rows_n, dim) = ((*rows * *n_head) as usize, *head_dim as usize);
    if let Some(kv) = fused_kv_write.get(&op_idx).copied() {
        let infr_core::fusion::KvWrite::Norm { cache, pos, copy } = kv else {
            return Err(be(
                "vulkan adapter: Op::QkNorm carries a non-Norm KV-write fusion",
            ));
        };
        let w = weight.ok_or_else(|| {
            be("vulkan adapter: fused QkNorm KV write needs a weight (weightless norm has no fused build)")
        })?;
        let x_src = copy.map_or(*x, |(_, src)| src);
        let c = r(cache)?;
        let c_addr = c.device_addr().ok_or_else(|| {
            be("vulkan adapter: fused QkNorm KV write cache has no device address")
        })?;
        let row = (*n_head as usize) * dim;
        let cap_rows = graph.desc(cache).numel() / row.max(1);
        if cap_rows == 0 {
            return Err(be(
                "vulkan adapter: fused QkNorm KV write needs a non-zero cache row capacity",
            ));
        }
        let q8 = matches!(graph.desc(cache).dtype, infr_core::DType::Q8_0);
        let nheads = *n_head as usize;
        match mode {
            RopeMode::Static(_) => {
                if q8 {
                    rec.rmsnorm_kv_q8_at(
                        r(x_src)?,
                        r(w)?,
                        c,
                        c_addr,
                        rows_n,
                        nheads,
                        dim,
                        *eps,
                        pos,
                        cap_rows,
                    );
                } else {
                    rec.rmsnorm_kv_f16_at(
                        r(x_src)?,
                        r(w)?,
                        c,
                        c_addr,
                        rows_n,
                        nheads,
                        dim,
                        *eps,
                        pos,
                        cap_rows,
                    );
                }
            }
            RopeMode::Dynamic(params) => {
                if q8 {
                    rec.rmsnorm_kv_q8_dyn_at(
                        r(x_src)?,
                        r(w)?,
                        *params,
                        c,
                        c_addr,
                        rows_n,
                        nheads,
                        dim,
                        *eps,
                        cap_rows,
                    );
                } else {
                    rec.rmsnorm_kv_f16_dyn_at(
                        r(x_src)?,
                        r(w)?,
                        *params,
                        c,
                        c_addr,
                        rows_n,
                        nheads,
                        dim,
                        *eps,
                        cap_rows,
                    );
                }
            }
        }
        return Ok(());
    }
    let x_dt = graph.desc(*x).dtype;
    let dst_dt = graph.desc(*dst).dtype;
    if x_dt != dst_dt {
        return Err(be(format!(
            "vulkan adapter: Op::QkNorm x dtype {x_dt:?} != dst dtype {dst_dt:?} — standalone \
             norm kernels require matching input/output dtypes"
        )));
    }
    let f16 = matches!(x_dt, infr_core::DType::F16);
    match (weight, f16) {
        (Some(w), true) => rec.rmsnorm_f16(r(*x)?, r(*w)?, r(*dst)?, rows_n, dim, *eps),
        (Some(w), false) => rec.rmsnorm(r(*x)?, r(*w)?, r(*dst)?, rows_n, dim, *eps),
        (None, false) => rec.rmsnorm_nw(r(*x)?, r(*dst)?, rows_n, dim, *eps),
        // No -DNO_WEIGHT -DF16IO build: deepseek4's weightless Q norm runs on the f32
        // wq_b output, and a variant nothing dispatches is a variant nothing tests.
        (None, true) => {
            return Err(be(
                "vulkan adapter: Op::QkNorm { weight: None } over an f16 x has no kernel \
                 — the weightless per-head RMSNorm is built f32-only (rmsnorm_nw)",
            ));
        }
    }
    Ok(())
}

/// Fused per-head RMSNorm + SiLU gate multiply (qwen35 DeltaNet z-gate) — one dispatch
/// instead of QkNorm→GatedAct's two, removing the read-after-write barrier between them.
/// When the immediately following op is an `Op::Linear` reading `dst` via an `mmv_memo`-backed
/// int8 activation path, fuses `quant_q8` into the same dispatch (`rmsnorm_gate_q8`) and
/// populates `mmv_memo`.
pub(in crate::adapter) fn gated_rmsnorm(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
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
    let Op::GatedRmsNorm {
        x,
        weight,
        gate,
        dst,
        rows,
        n_head,
        head_dim,
        eps,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::GatedRmsNorm` here");
    };
    let (rows_n, n_head_n, head_dim_n) = (*rows as usize, *n_head as usize, *head_dim as usize);
    let flat_dim = n_head_n * head_dim_n;
    if rows_n > 0
        && n_head_n > 0
        && head_dim_n > 0
        && head_dim_n.is_multiple_of(32)
        && rows_n
            .checked_mul(n_head_n)
            .is_some_and(|r| u32::try_from(r).is_ok())
        && be_.tuning().rmsnorm_fuse_q8
        && be_.tuning().rmsnorm_q8_width_fuses(rows_n, head_dim_n)
        && be_.admits(
            crate::kernels::rmsnorm_gate_q8_spv(),
            crate::spec::Shape::Pinned(32),
        )
        && graph.desc(*x).dtype == infr_core::DType::F32
        && graph.desc(*gate).dtype == infr_core::DType::F32
        && graph.desc(*dst).dtype == infr_core::DType::F32
        && let Some(consumer) = next_linear_q8_consumer(
            be_, bindings, graph, fused_add, op_idx, *dst, rows_n, flat_dim,
        )
    {
        let q8 = alloc_q8_pooled(pool, be_, consumer.alloc_rows, flat_dim, consumer.tags)?;
        if let Some(lo_tags) = consumer.lo_tags {
            let (qlo, slo) = alloc_q8_lo_pooled(pool, be_, consumer.alloc_rows, flat_dim, lo_tags)?;
            rec.rmsnorm_gate_q8_lo(
                r(*x)?,
                r(*weight)?,
                r(*gate)?,
                r(*dst)?,
                pool[&q8.qa].as_ref(),
                pool[&q8.dact].as_ref(),
                pool[&q8.sact].as_ref(),
                pool[&qlo].as_ref(),
                pool[&slo].as_ref(),
                rows_n * n_head_n,
                head_dim_n,
                *eps,
            );
            *mmv_memo = Some(MmvMemo::mmq(
                *dst,
                rows_n,
                flat_dim,
                consumer.memo_tag,
                q8.qa,
                q8.dact,
                q8.sact,
                Some((qlo, slo)),
            ));
        } else {
            rec.rmsnorm_gate_q8(
                r(*x)?,
                r(*weight)?,
                r(*gate)?,
                r(*dst)?,
                pool[&q8.qa].as_ref(),
                pool[&q8.dact].as_ref(),
                pool[&q8.sact].as_ref(),
                rows_n * n_head_n,
                head_dim_n,
                *eps,
            );
            *mmv_memo = Some(MmvMemo::q8(*dst, rows_n, flat_dim, consumer.memo_tag, &q8));
        }
        return Ok(());
    }
    rec.rmsnorm_gate(
        r(*x)?,
        r(*weight)?,
        r(*gate)?,
        r(*dst)?,
        rows_n * n_head_n,
        head_dim_n,
        *eps,
    );
    Ok(())
}

pub(in crate::adapter) fn hyper_connect_mix(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::HyperConnectMix {
        mixes,
        scale,
        base,
        pre,
        gates,
        rows,
        hc,
        eps,
        n_iter,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::HyperConnectMix` here");
    };
    hyper_check_hc(*hc, "vulkan Op::HyperConnectMix")?;
    if *n_iter < 1 {
        return Err(be(format!(
            "vulkan Op::HyperConnectMix: n_iter {n_iter} — Sinkhorn runs at least one \
             normalisation over src"
        )));
    }
    let g = match gates {
        Some(infr_core::graph::HyperGates { post, comb }) => Some((r(*post)?, r(*comb)?)),
        None => None,
    };
    rec.hyper_mix(
        r(*mixes)?,
        r(*scale)?,
        r(*base)?,
        r(*pre)?,
        g,
        *rows,
        *hc,
        *eps,
        *n_iter,
    );
    Ok(())
}

pub(in crate::adapter) fn hyper_connect_pre(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::HyperConnectPre {
        x,
        weights,
        dst,
        rows,
        hc,
        n_embd,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::HyperConnectPre` here");
    };
    hyper_check_hc(*hc, "vulkan Op::HyperConnectPre")?;
    rec.hyper_pre(r(*x)?, r(*weights)?, r(*dst)?, *rows, *hc, *n_embd);
    Ok(())
}

pub(in crate::adapter) fn hyper_connect_post(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::HyperConnectPost {
        x,
        residual,
        post,
        comb,
        dst,
        rows,
        hc,
        n_embd,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::HyperConnectPost` here");
    };
    hyper_check_hc(*hc, "vulkan Op::HyperConnectPost")?;
    rec.hyper_post(
        r(*x)?,
        r(*residual)?,
        r(*post)?,
        r(*comb)?,
        r(*dst)?,
        *rows,
        *hc,
        *n_embd,
    );
    Ok(())
}
