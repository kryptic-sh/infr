//! `lower_op`'s arms for attention, the KV-cache write and the attention head gate. The
//! attention arm unpacks its op here, [`route`] chooses what serves it and [`record`] records it.
//!
//! Each op keeps one arm function of its own, so `lower_op` stays exhaustive over `Op`, and no arm
//! carries an `instrument` attribute, so each op records one profiler site.

use super::*;

mod record;
pub(in crate::adapter) mod route;

use record::Recording;

/// Mainline low-bit block quants the DECODE split-K kernel can dequant INLINE via a coalesced
/// block-amortized decoder (`attn_partial`'s `dqv4`, `attn_partial_ml_kernel`) — so decode reads
/// the compact cache directly instead of a dequant→f16 prepass.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn is_kv_inline_decode(dt: infr_core::DType) -> bool {
    use infr_core::DType::*;
    matches!(dt, Q4_0 | Q4_1 | Q5_0 | Q5_1 | Iq4Nl)
}

/// Low-bit block quants that also support record-once decode replay (`quant_kv_*_dyn` +
/// `attn_partial_dynac_ml_*_bda`) when `kv.inline_decode` is enabled.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::adapter) fn is_kv_inline_replay(dt: infr_core::DType) -> bool {
    use infr_core::DType::*;
    matches!(dt, Q4_0 | Q4_1 | Q5_0 | Q5_1 | Iq4Nl)
}

/// Widest head the scalar `attn_kv.comp` family serves: its `q_sh` shared array, and the
/// `acc` dims its 64 threads each own. The shader is built with this limit; the `Op::Attention`
/// arm ([`attention()`]) refuses a wider head.
pub(in crate::adapter) const ATTN_KV_MAX_HD: usize = crate::recorder::ATTN_KV_MAX_HD;

pub(in crate::adapter) fn attn_temp(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, mode, .. } = cx;
    let Op::AttnTemp {
        x,
        dst,
        rows,
        n,
        pos,
        floor_scale,
        scale,
        offset,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::AttnTemp` here");
    };
    if *floor_scale == 0 {
        return Err(be("vulkan Op::AttnTemp: floor_scale 0".to_string()));
    }
    let params = match mode {
        RopeMode::Static(_) => None,
        RopeMode::Dynamic(params) => Some(*params),
    };
    rec.attn_temp(
        r(*x)?,
        r(*dst)?,
        params,
        *rows as usize,
        *n as usize,
        *pos,
        *floor_scale,
        *scale,
        *offset,
    )?;
    Ok(())
}

/// Per-head position-dependent query scale (`Op::Ssmax`): static `ssmax` in Static mode, and
/// `ssmax_dyn` (reading `pos` from `params`) in Dynamic record-once replay mode.
pub(in crate::adapter) fn ssmax(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, mode, .. } = cx;
    let Op::Ssmax {
        x,
        s,
        b,
        dst,
        rows,
        n_head,
        head_dim,
        pos,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::Ssmax` here");
    };
    let params = match mode {
        RopeMode::Static(_) => None,
        RopeMode::Dynamic(params) => Some(*params),
    };
    rec.ssmax(
        r(*x)?,
        r(*s)?,
        r(*b)?,
        r(*dst)?,
        params,
        *rows as usize,
        *n_head as usize,
        *head_dim as usize,
        *pos,
    )?;
    Ok(())
}

/// Append a row into the persistent KV cache at row `pos`. store_f16 casts f32→f16 (the
/// common case: V / f32 K); an already-f16 source is a straight copy. In Dynamic mode the
/// write offset (pos*n) comes from `params` instead of the baked `pos`.
pub(in crate::adapter) fn write_kv(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        graph, rec, mode, ..
    } = cx;
    let Op::WriteKv {
        src,
        cache,
        rows,
        row_stride,
        pos,
        src_off,
        src_stride,
        bias,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::WriteKv` here");
    };
    let (rows, rs, pos) = (*rows as usize, *row_stride as usize, *pos as usize);
    let n = rows * rs;
    let (s, c) = (r(*src)?, r(*cache)?);
    // Q8_0 cache: quantize the row(s) into 34 B/32-elem blocks. The K-rope peephole fuses a
    // block-aligned Q8_0 K write into its producer, so a K WriteKv reaching here is the unfused
    // fallback (a wrap-crossing prefill write or an unsupported producer shape) alongside the V
    // write; both quantize from f16 K or f32 V (`src_f16` selects).
    let cache_dt = graph.desc(*cache).dtype;
    let cache_q8 = matches!(cache_dt, infr_core::DType::Q8_0);
    let src_f16 = matches!(graph.desc(*src).dtype, infr_core::DType::F16);
    // Planar scales region begins at byte `cap` = total cache elements.
    let cap = graph.desc(*cache).numel();
    // SWA ring cache: the write for position p lands at row p % cap_rows — the ring only
    // recycles rows whose positions the window mask already excludes (see the runner's
    // ring sizing). A batched prefill write crossing the wrap splits into two contiguous
    // segments `(src_row, dst_row, n_rows)`; a full-context cache never wraps (pos <
    // cap_rows), so segment 0 is exactly the old single write there. Only the f16 and Q8
    // cache formats can be ring-sized (the runner's gate); the low-bit/dense-alt/turbo
    // arms below keep the plain `pos * rs` offset, which is identical for their always-
    // full-context caches.
    let cap_rows = cap / rs.max(1);
    let pos_r = if cap_rows > 0 { pos % cap_rows } else { pos };
    let segs: [(usize, usize, usize); 2] = if cap_rows > 0 && pos_r + rows > cap_rows {
        let r1 = cap_rows - pos_r;
        [(0, pos_r, r1), (r1, 0, rows - r1)]
    } else {
        [(0, pos_r, rows), (0, 0, 0)]
    };
    // #74: the store kernels write the DEST cache `c` (always a KvCache, so it always exposes
    // a device address) by pointer. store_q8/quant_kv/store_kv_dense are BDA-only (slice 5) —
    // they read `c.device_addr()` internally; `c` still stays bound at its write slot so the
    // store→(later attention)read barrier survives. store_f16 keeps its bound/BDA fork below
    // (it also has a non-KV scratch caller), so `c_addr` is still computed for it.
    let c_addr = c.device_addr();
    // `store_q8` quantizes one Q8_0 block per workgroup from a block-aligned offset, so a
    // row that is not a whole number of blocks would straddle them.
    let q8_block = infr_core::decode_spec::block_layout(infr_core::DType::Q8_0).0;
    if cache_q8 && !rs.is_multiple_of(q8_block) {
        return Err(be(format!(
            "vulkan adapter: Op::WriteKv into a Q8_0 cache needs a row width that is a \
             multiple of the {q8_block}-element block, got {rs}"
        )));
    }
    let addressed = *src_off != 0 || *src_stride != 0 || bias.is_some();
    if addressed {
        let src_off_n = *src_off as usize;
        let eff_stride = if *src_stride == 0 {
            rs
        } else {
            *src_stride as usize
        };
        let bbuf = match bias {
            Some(b) => Some(r(*b)?),
            None => None,
        };
        if !matches!(graph.desc(*src).dtype, infr_core::DType::F32) {
            return Err(be(
                "vulkan adapter: addressed/bias WriteKv supports an f32 source only",
            ));
        }
        if cache_q8 {
            match mode {
                RopeMode::Static(_) => {
                    for &(sr, dr, nr) in segs.iter().filter(|&&(_, _, nr)| nr > 0) {
                        rec.store_q8_addressed(
                            s,
                            c,
                            bbuf,
                            nr * rs,
                            dr * rs,
                            cap,
                            src_off_n + sr * eff_stride,
                            eff_stride,
                            rs,
                        );
                    }
                }
                RopeMode::Dynamic(params) => {
                    rec.store_q8_addressed_dyn(
                        s, *params, c, bbuf, n, cap, src_off_n, eff_stride, rs,
                    );
                }
            }
            return Ok(());
        }
        if !matches!(cache_dt, infr_core::DType::F16) {
            return Err(be(
                "vulkan adapter: addressed/bias WriteKv supports F16/Q8_0 caches only",
            ));
        }
        match mode {
            RopeMode::Static(_) => {
                for &(sr, dr, nr) in segs.iter().filter(|&&(_, _, nr)| nr > 0) {
                    match c_addr {
                        Some(a) => rec.store_f16_addressed_at(
                            s,
                            c,
                            a,
                            bbuf,
                            nr * rs,
                            dr * rs,
                            src_off_n + sr * eff_stride,
                            eff_stride,
                            rs,
                        ),
                        None => rec.store_f16_addressed(
                            s,
                            c,
                            bbuf,
                            nr * rs,
                            dr * rs,
                            src_off_n + sr * eff_stride,
                            eff_stride,
                            rs,
                        ),
                    }
                }
            }
            RopeMode::Dynamic(params) => {
                rec.store_f16_addressed_dyn(
                    s, *params, c, c_addr, bbuf, n, cap_rows, src_off_n, eff_stride, rs,
                );
            }
        }
        return Ok(());
    }
    match mode {
        RopeMode::Static(_) if cache_q8 => {
            for &(sr, dr, nr) in segs.iter().filter(|&&(_, _, nr)| nr > 0) {
                rec.store_q8(s, c, nr * rs, dr * rs, cap, src_f16, sr * rs);
            }
        }
        RopeMode::Dynamic(params) if cache_q8 => rec.store_q8_dyn(s, *params, c, n, cap, src_f16),
        // Mainline low-bit KV quants: quantize into standard GGUF blocks. Static uses `quant_kv`;
        // Dynamic record-once replay uses `quant_kv_dyn` across all mainline formats (`Q4_0`,
        // `Q4_1`, `Q5_0`, `Q5_1`, `IQ4_NL`).
        RopeMode::Static(_) if is_kv_quant(cache_dt) => {
            rec.quant_kv(cache_dt, s, c, n, pos_r * rs, src_f16)
        }
        RopeMode::Dynamic(params) if is_kv_inline_replay(cache_dt) => {
            rec.quant_kv_dyn(cache_dt, s, *params, c, n, cap_rows, src_f16)
        }
        // Dense f32/bf16 cache: cast-store the row (static `store_kv_dense` / replay
        // `store_kv_dense_dyn`).
        RopeMode::Static(_) if is_kv_dense_alt(cache_dt) => {
            rec.store_kv_dense(cache_dt, s, c, n, pos_r * rs, src_f16)
        }
        RopeMode::Dynamic(params) if is_kv_dense_alt(cache_dt) => {
            rec.store_kv_dense_dyn(cache_dt, s, *params, c, n, cap_rows, src_f16)
        }
        // TurboQuant cache: WHT-quantize the row (static-only). NOT BDA-migrated (#74 slice 3
        // deferred turbo — its dequant read is byte-granular, outside the u32-word/f16 read
        // family; experimental, not in the gate suite).
        RopeMode::Static(_) if is_turbo(cache_dt) => {
            rec.quant_turbo(cache_dt, s, c, n, pos * rs, src_f16)
        }
        RopeMode::Static(_) => {
            for &(sr, dr, nr) in segs.iter().filter(|&&(_, _, nr)| nr > 0) {
                match graph.desc(*src).dtype {
                    infr_core::DType::F16 => rec.copy(s, sr * rs * 2, c, dr * rs * 2, nr * rs * 2),
                    _ => match c_addr {
                        Some(a) => rec.store_f16_off_at(s, c, a, nr * rs, dr * rs, sr * rs),
                        None => rec.store_f16_off(s, c, nr * rs, dr * rs, sr * rs),
                    },
                }
            }
        }
        RopeMode::Dynamic(params) => match graph.desc(*src).dtype {
            infr_core::DType::F16 => match c_addr {
                Some(a) => rec.store_f16_f16_dyn_at(s, *params, c, a, n, cap_rows),
                None => rec.store_f16_f16_dyn(s, *params, c, n, cap_rows),
            },
            _ => match c_addr {
                Some(a) => rec.store_f16_dyn_at(s, *params, c, a, n, cap_rows),
                None => rec.store_f16_dyn(s, *params, c, n, cap_rows),
            },
        },
    }
    Ok(())
}

/// One `Op::Attention`, unpacked: what the route choice and every recording read of it.
#[derive(Clone, Copy)]
pub(in crate::adapter) struct AttnCall<'o> {
    pub(in crate::adapter) q: &'o TensorId,
    pub(in crate::adapter) k_cache: &'o TensorId,
    pub(in crate::adapter) v_cache: &'o TensorId,
    pub(in crate::adapter) dst: &'o TensorId,
    pub(in crate::adapter) rows: usize,
    pub(in crate::adapter) kv_len: usize,
    pub(in crate::adapter) nh: usize,
    pub(in crate::adapter) nkv: usize,
    pub(in crate::adapter) hd: usize,
    pub(in crate::adapter) pos: usize,
    pub(in crate::adapter) scale: &'o f32,
    pub(in crate::adapter) mask: &'o AttnMask,
    /// Whether the K side is a planar Q8_0 cache.
    pub(in crate::adapter) k_q8: bool,
    /// Whether the V side is a planar Q8_0 cache.
    pub(in crate::adapter) v_q8: bool,
    /// Total elements of the K cache: where a planar Q8 cache's scales region starts.
    pub(in crate::adapter) cap: usize,
    /// Rows the bound cache holds.
    pub(in crate::adapter) att_cap_rows: usize,
    /// Whether the decode split-K combine should fuse `quant_q8` into the `Q8_TAGS_DECODE`
    /// (`"mmv"`) memo for the immediately following decode `Op::Linear`.
    pub(in crate::adapter) fuse_q8: bool,
    /// Optional per-head attention sinks `[nh]` (`Op::Attention::sinks`).
    pub(in crate::adapter) sinks: Option<TensorId>,
    /// Optional additive per-(row, key) score bias `[rows, kv_len]` (`Op::Attention::key_bias`).
    pub(in crate::adapter) key_bias: Option<TensorId>,
}

/// Whether the op immediately following an attention op at `op_idx` is a decode `Op::Linear`
/// (resident or fused-add) that reads `dst` via the `Q8_TAGS_DECODE` (`"mmv"`) memo path.
fn next_linear_uses_decode_q8(
    be_: &VulkanBackend,
    graph: &Graph,
    fused_add: &HashMap<usize, (TensorId, TensorId)>,
    op_idx: usize,
    dst: TensorId,
    in_f: usize,
) -> bool {
    let next_idx = op_idx + 1;
    let Some(Op::Linear {
        x,
        weight,
        m,
        in_f: lin_in_f,
        out_f,
        w_off,
        ..
    }) = graph.ops.get(next_idx)
    else {
        return false;
    };
    if *x != dst || *m != 1 || *lin_in_f as usize != in_f {
        return false;
    }
    let is_fused_add = fused_add.contains_key(&next_idx);
    if is_fused_add && *w_off != 0 {
        return false;
    }
    let dt = graph.desc(*weight).dtype;
    decode_linear_uses_q8_memo(
        be_,
        graph,
        dt,
        *lin_in_f as usize,
        *out_f as usize,
        *w_off as usize,
        is_fused_add,
    )
}

/// GQA scaled-dot-product attention over the KV cache. A compressed segment and a sinks/bias op
/// each have one scalar route; else Dynamic mode (record-once decode) takes [`route::replay`] and
/// Static mode [`route::static_route`].
pub(in crate::adapter) fn attention(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        be_,
        graph,
        op_idx,
        rec,
        fused_add,
        mode,
        live_kv_len,
        dyn_args,
        pool,
        mmv_memo,
        ..
    } = cx;
    let Op::Attention {
        q,
        k_cache,
        v_cache,
        dst,
        rows,
        kv_len,
        n_head,
        n_kv,
        head_dim,
        scale,
        mask,
        pos,
        sinks,
        key_bias,
        comp,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::Attention` here");
    };
    let (rows, kv_len, nh, nkv, hd, pos) = (
        *rows as usize,
        *kv_len as usize,
        *n_head as usize,
        *n_kv as usize,
        *head_dim as usize,
        *pos as usize,
    );
    // Planar Q8_0 KV cache, chosen PER-SIDE (K and V independent). The coalesced f16
    // flash/split kernels can't read Q8, so a Q8 side routes decode through the native-Q8
    // split (attn_partial_{k,v}q8) and prefill through a dequant→f16 prepass. A DECOUPLED
    // Q8 side forces STATIC decode (see decode_eligible); the Dynamic route sees
    // only coupled K==V==Q8 (or no Q8 at all).
    let k_q8 = matches!(graph.desc(*k_cache).dtype, infr_core::DType::Q8_0);
    let v_q8 = matches!(graph.desc(*v_cache).dtype, infr_core::DType::Q8_0);
    // Planar Q8 scales region base = total cache elements (K and V caches share numel).
    let cap = graph.desc(*k_cache).numel();
    // Row capacity of the bound cache. An SWA layer's cache may be a RING of fewer rows
    // than the live kv_len (window + ubatch, see the runner's ring sizing): position j
    // then lives at row j % att_cap_rows — the scalar/split kernels derive the same
    // mapping from their `cap` push constant; the coopmat tile kernels (flash/nonfa) and
    // the rows-batched mrows tier don't, so they're gated back to the split path once
    // kv_len (padded, for nonfa's 256-row tiles) outruns the rows actually present. On a
    // full-context cache kv_len <= att_cap_rows always, so none of these gates move.
    let att_cap_rows = cap / (nkv * hd).max(1);
    infr_core::graph::check_attention(graph, op).map_err(be)?;
    let fuse_q8 = rows == 1
        && hd > 0
        && hd.is_multiple_of(32)
        && graph.desc(*dst).dtype == infr_core::DType::F32
        && next_linear_uses_decode_q8(be_, graph, fused_add, op_idx, *dst, nh * hd);
    let a = AttnCall {
        q,
        k_cache,
        v_cache,
        dst,
        rows,
        kv_len,
        nh,
        nkv,
        hd,
        pos,
        scale,
        mask,
        k_q8,
        v_q8,
        cap,
        att_cap_rows,
        fuse_q8,
        sinks: *sinks,
        key_bias: *key_bias,
    };
    let out = Recording {
        be_,
        graph,
        rec,
        r,
        a,
    };
    // No tier serves a wider head, and every route below can reach the scalar kernel, whose
    // recorder entries only panic.
    if hd > ATTN_KV_MAX_HD {
        return Err(be(format!(
            "vulkan adapter: Op::Attention: head_dim {hd} exceeds the attn_kv bound \
             {ATTN_KV_MAX_HD}"
        )));
    }
    // DeepSeek V4's compressed key segment (`Op::Attention::comp`) is served by the
    // `-DCOMP` builds of the same scalar kernel the sinks route below takes, and nothing
    // else: no tier of the ladder knows the segment, and one that ignored it would be a
    // plausible softmax over half the keys.
    if let Some(c) = comp {
        return out.compressed(c, sinks);
    }
    // CSA top-k score bias (`Op::Attention::key_bias`, optionally combined with `sinks`) lives on
    // `attn_kv.comp`'s `-DBIAS` / `-DSINKS -DBIAS` static builds. Plain per-head `sinks` without
    // `key_bias` or `comp` takes the full fast tier ladder and record-once decode replay below.
    if key_bias.is_some() {
        return out.sinks_bias(sinks, key_bias);
    }
    if let RopeMode::Dynamic(params) = mode {
        let route = route::replay(be_, graph, &a);
        return out.replay(&route, *params, live_kv_len, dyn_args, pool, mmv_memo);
    }
    let route = route::static_route(be_, graph, &a);
    let keys = out.kv_prepass(pool, &route)?;
    out.static_tier(pool, &route, &keys, mmv_memo)
}

/// LFM3 attention output gate: one sigmoid per (row, head).
pub(in crate::adapter) fn head_gate(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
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
    let Op::HeadGate {
        x,
        gate,
        dst,
        rows,
        n_head,
        head_dim,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::HeadGate` here");
    };
    let (rows_n, nh, hd) = (*rows as usize, *n_head as usize, *head_dim as usize);
    let dim = nh * hd;
    let n = rows_n * dim;
    if rows_n > 0
        && hd > 0
        && dim > 0
        && dim.is_multiple_of(32)
        && rows_n
            .checked_mul(dim)
            .is_some_and(|total| u32::try_from(total).is_ok())
        && graph.desc(*x).dtype == infr_core::DType::F32
        && graph.desc(*gate).dtype == infr_core::DType::F32
        && graph.desc(*dst).dtype == infr_core::DType::F32
        && let Some(consumer) =
            next_linear_q8_consumer(be_, bindings, graph, fused_add, op_idx, *dst, rows_n, dim)
                .filter(|c| c.lo_tags.is_none())
    {
        let q8 = alloc_q8_pooled(pool, be_, consumer.alloc_rows, dim, consumer.tags)?;
        rec.head_gate_q8(
            r(*x)?,
            r(*gate)?,
            r(*dst)?,
            pool[&q8.qa].as_ref(),
            pool[&q8.dact].as_ref(),
            pool[&q8.sact].as_ref(),
            n,
            hd,
        );
        *mmv_memo = Some(MmvMemo::q8(*dst, rows_n, dim, consumer.memo_tag, &q8));
    } else {
        rec.head_gate(r(*x)?, r(*gate)?, r(*dst)?, n, hd);
    }
    Ok(())
}
