//! `lower_op`'s arms for `Op::Linear`.

use super::*;
use crate::recorder::MrowTie;

/// `dst = x · Wᵀ` — dispatch by weight dtype AND row count. Decode (m=1) uses the native
/// GEMV (or f16 GEMV). Prefill (m>1) with a native-quant weight uses the TILED coopmat GEMM
/// `matmul_native` (decode each weight element ONCE, reuse across the 64-row tile) instead
/// of the GEMV (which re-reads every weight row per output row) — the prefill perf win.
pub(in crate::adapter) fn linear(
    cx: LowerCtx<'_, '_>,
    op: &Op,
    memo_prev: Option<MmvMemo>,
) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        be_,
        graph,
        folds,
        op_idx,
        rec,
        fused_add,
        fused_softcap,
        pool,
        mmv_memo,
        wsub,
        ..
    } = cx;
    let Op::Linear {
        x,
        weight,
        dst,
        m,
        in_f,
        out_f,
        w_off,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::Linear` here");
    };
    let (m, in_f, out_f, w_off) = (
        *m as usize,
        *in_f as usize,
        *out_f as usize,
        *w_off as usize,
    );
    // INFR_PROF_OPS sub-attribution (no-op otherwise): the vocab-sized GEMMs (lm_head
    // logits, out_f = vocab; DiffusionGemma's SC soft-embedding, in_f = vocab) are 10-100x
    // the FLOPs of a per-layer projection but land in the same "matmul_proj" bucket,
    // which made the bucket un-actionable during the DG slice-7 comparative attribution
    // (llama.cpp's perf logger itemizes per shape; ours didn't). 65536 cleanly separates
    // every real vocab (gemma 262144, qwen 151936) from every hidden/FFN width.
    if out_f >= 65536 {
        rec.label_next("lin_vocab_out");
    } else if in_f >= 65536 {
        rec.label_next("lin_vocab_in");
    }
    let (w, xb, y) = (r(*weight)?, r(*x)?, r(*dst)?);
    let dt = graph.desc(*weight).dtype;
    // A fused in-place `Op::Softcap` after this `Linear` (`fusion.rs`'s `softcap` plan): the
    // route that has the `-DSOFTCAP` epilogue folds it; any other route records the pair split
    // (the Linear, then the standalone softcap below) so a device or dtype without the epilogue
    // stays correct.
    let softcap = fused_softcap.get(&op_idx).copied();
    let call = LinearCall {
        be_,
        graph,
        dt,
        w: (),
        w_off,
        x,
        xb,
        y,
        dst,
        m,
        in_f,
        out_f,
        rec,
        memo_prev,
        softcap: softcap.map(|(_, cap)| cap),
    };
    // An EXL3 trellis weight is resident and never streamed: the rotations around it are
    // graph ops, so this is the product in the rotated basis alone.
    if dt == infr_core::DType::Exl3 {
        if wsub.is_some() {
            return Err(be(
                "vulkan adapter: a streamed Linear weight is an EXL3 trellis",
            ));
        }
        let rotated = match folds.fold(op_idx) {
            Some(exl3_linear::Fold::Linear(f)) => Some(exl3_linear::RotatedBufs {
                x: r(f.x)?,
                suh: r(f.suh)?,
                svh: r(f.svh)?,
                res: f.res.map(r).transpose()?,
                dst: r(f.dst)?,
            }),
            _ => None,
        };
        return exl3_linear::exl3_linear(call.with_weight(w), pool, mmv_memo, rotated);
    }
    // Fused Linear+Add residual: one fused dispatch adds the residual in the epilogue when the
    // selected route has a residual build; otherwise the pair runs cleanly unfused (the Linear
    // into its scratch dst, then the absorbed Add with the graph's operand order).
    if let Some(&(residual, final_dst)) = fused_add.get(&op_idx) {
        let (rr, yf) = (r(residual)?, r(final_dst)?);
        if w_off == 0 {
            // Dense streaming reads the weight from its slot's 64-bit address, like a resident
            // weight's BDA, so both take the same fused `_at` recorders; only a weight without a
            // device address at all is refused.
            let w_addr = wsub.or_else(|| w.device_addr()).ok_or_else(|| {
                be("vulkan adapter: a fused Linear+Add weight without a device address")
            })?;
            let fused = FusedAddGemv {
                be_,
                graph,
                rec,
                dt,
                w_addr,
                wbuf: wsub.is_none().then_some(w),
                x: *x,
                xb,
                rr,
                yf,
                final_dst,
                m,
                in_f,
                out_f,
                memo_prev,
            };
            if fused_add_gemv(fused, pool, mmv_memo)? {
                return Ok(());
            }
        }
        linear_weighted(call, w, wsub, pool, mmv_memo)?;
        let n = m * out_f;
        let linear_is_a = matches!(
            graph.ops.get(op_idx + 1),
            Some(Op::Add { a, .. }) if *a == *dst
        );
        if linear_is_a {
            rec.add(y, rr, yf, n);
        } else {
            rec.add(rr, y, yf, n);
        }
        *mmv_memo = None;
        return Ok(());
    }
    let applied = linear_weighted(call, w, wsub, pool, mmv_memo)?;
    if let Some((sc_dst, cap)) = softcap
        && !applied
    {
        let yf = r(sc_dst)?;
        rec.softcap(yf, yf, cap, m * out_f);
    }
    Ok(())
}

/// The non-residual Linear routing: a streamed weight runs the arena-addressed route its
/// resident twin would for the same shape, device and switches, and a resident weight reads its
/// own BDA address (explicit refusal only when no device address exists). `true` when the route
/// recorded the fused in-place softcap epilogue (`LinearCall::softcap`), `false` otherwise.
fn linear_weighted(
    call: LinearCall<'_, '_, ()>,
    w: &dyn Buffer,
    wsub: Option<u64>,
    pool: &mut ScratchPool,
    mmv_memo: &mut Option<MmvMemo>,
) -> Result<bool> {
    let LinearCall { dt, .. } = call;
    // Dense layer streaming: the weight lives in a `bufferDeviceAddress` arena pool (see
    // the `LowerCtx::wsub` doc). The op reads the arena by 64-bit address (`arena_addr`),
    // with the op's own `w_off` (a fused-qkv slice offset, usually 0) riding on top as a
    // within-slot element offset. Every shape takes the kernel the resident path would pick
    // (arena-addressed), and ONLY arena-addressed kernels, never an unconverted SSBO one,
    // which is what lets the seam drop the pool caps.
    if let Some(arena_addr) = wsub {
        // A float weight runs the resident float dispatch with the slot's address in place
        // of the resident buffer's: the same kernels, the same routing, the same bytes.
        if matches!(dt, infr_core::DType::F16 | infr_core::DType::F32) {
            float_linear(
                call.with_weight(QuantWeight {
                    addr: arena_addr,
                    buffer: None,
                }),
                pool,
                mmv_memo,
                true,
            )?;
            return Ok(false);
        }
        // Placement admits only `dense_stream_supported` dtypes, and everything past the
        // float arm above is a native one — anything else here would read the wrong bytes.
        if !native_dense_supported(dt) {
            return Err(be("vulkan adapter: streamed Linear weight of a dtype \
                           without arena-addressed kernels"));
        }
        // The resident routing, reading the slot by address (see `quant_linear`).
        return quant_linear(
            call.with_weight(QuantWeight {
                addr: arena_addr,
                buffer: None,
            }),
            pool,
            mmv_memo,
        );
    }
    // Float weights take their own dispatch, shared with the streamed arm above. None of
    // the native-only tiers below has a float build (`float_weights_skip_native_tiers`).
    if matches!(dt, infr_core::DType::F16 | infr_core::DType::F32) {
        let w_addr = w
            .device_addr()
            .ok_or_else(|| be("vulkan adapter: a float Linear weight without a device address"))?;
        float_linear(
            call.with_weight(QuantWeight {
                addr: w_addr,
                buffer: Some(w),
            }),
            pool,
            mmv_memo,
            true,
        )?;
        return Ok(false);
    }
    let w_addr = w
        .device_addr()
        .ok_or_else(|| be("vulkan adapter: a quantised Linear weight without a device address"))?;
    quant_linear(
        call.with_weight(QuantWeight {
            addr: w_addr,
            buffer: Some(w),
        }),
        pool,
        mmv_memo,
    )
}

/// What [`fused_add_gemv`] records: the Linear's weight address and input, the residual it adds
/// and the buffer the sum goes to.
struct FusedAddGemv<'a, 'r> {
    be_: &'a VulkanBackend,
    graph: &'a Graph,
    rec: &'a Recorder<'r>,
    dt: infr_core::DType,
    w_addr: u64,
    wbuf: Option<&'a dyn Buffer>,
    x: TensorId,
    xb: &'a dyn Buffer,
    rr: &'a dyn Buffer,
    yf: &'a dyn Buffer,
    final_dst: TensorId,
    m: usize,
    in_f: usize,
    out_f: usize,
    memo_prev: Option<MmvMemo>,
}

/// Record the fused Linear+Add epilogue when the selected route has a residual build; `false`
/// when the route has none, so the caller records the Linear and the Add unfused. `m == 1` runs
/// the decode routes; multi-row routes take the multi-row GEMVs and tiled prefill GEMMs with
/// their own residual epilogues.
fn fused_add_gemv(
    cx: FusedAddGemv<'_, '_>,
    pool: &mut ScratchPool,
    mmv_memo: &mut Option<MmvMemo>,
) -> Result<bool> {
    let FusedAddGemv {
        be_,
        graph,
        rec,
        dt,
        w_addr,
        wbuf,
        x,
        xb,
        rr,
        yf,
        final_dst,
        m,
        in_f,
        out_f,
        memo_prev,
    } = cx;
    if m > 1 {
        if crate::recorder::bda_weight_breaches(dt, in_f, out_f, &be_.cfg().kernels.vulkan) {
            return Ok(false);
        }
        if native_dense_supported(dt) {
            if kq_warp_gemv(be_, graph, dt, m, in_f, out_f, 0).is_some()
                || kq_fma_gemv(be_, graph, dt, m, in_f, out_f, 0).is_some()
                || q2_warp_gemv(be_, graph, dt, m, in_f, out_f, 0).is_some()
            {
                return Ok(false);
            }
            // Multi-row GEMVs: the int8 mrow build quantizes the activation rows once, and the
            // dequant mrow build reads the f32 rows directly; both carry the residual epilogue.
            let route_caps = gemm_route_caps(
                be_.caps(),
                dt,
                be_.tuning().gemm_float_coopmat,
                be_.tuning().gemm_quant_coopmat,
                true,
            );
            let nc_tier = NcTier::with_caps(be_, &route_caps);
            let mrow_tier = mrow_tier_of(nc_tier, graph, m);
            match mrow_arm(mrow_tier, graph, dt, m, in_f, out_f) {
                Some(MrowArm::Int8) => {
                    let (q8, _) = quant_q8_pooled(
                        rec,
                        pool,
                        be_,
                        xb,
                        m,
                        in_f,
                        Q8_TAGS_VERIFY,
                        Some((memo_prev, x, "mmvr")),
                    )?;
                    *mmv_memo = Some(MmvMemo::q8(x, m, in_f, "mmvr", &q8));
                    rec.linear_mmv_mrow_rows_at(
                        dt,
                        w_addr,
                        0,
                        pool[&q8.qa].as_ref(),
                        pool[&q8.dact].as_ref(),
                        pool[&q8.sact].as_ref(),
                        Some(rr),
                        yf,
                        0,
                        m,
                        in_f,
                        out_f,
                        MrowTie::of(graph.mtp_verify),
                    );
                    return Ok(true);
                }
                Some(MrowArm::F32)
                    if (m <= crate::recorder::GEMV_MROW_ROWS
                        && crate::kernels::native_mrow_spv(dt, true).is_some())
                        || (m > crate::recorder::GEMV_MROW_ROWS
                            && crate::kernels::native_mrow_m16_spv(dt, true).is_some()) =>
                {
                    rec.linear_native_mrow_at(dt, w_addr, 0, xb, Some(rr), yf, m, in_f, out_f);
                    return Ok(true);
                }
                _ => {
                    if untiled_int8_chunk(mrow_tier, graph, dt, m, in_f, out_f).is_some()
                        || moe_verify_keep_float(be_.tuning(), graph, m)
                    {
                        return Ok(false);
                    }
                }
            }
            return fused_prefill_gemm(
                be_, graph, rec, dt, w_addr, wbuf, x, xb, rr, yf, final_dst, m, in_f, out_f,
                memo_prev, pool, mmv_memo,
            );
        }
        if dt == infr_core::DType::F16 {
            if f16_native_gemv_choice(
                be_.caps(),
                &be_.cfg().kernels.vulkan,
                be_.tuning(),
                m,
                in_f,
                out_f,
                w_addr,
            )
            .is_some()
            {
                return Ok(false);
            }
            return fused_prefill_gemm(
                be_, graph, rec, dt, w_addr, wbuf, x, xb, rr, yf, final_dst, m, in_f, out_f,
                memo_prev, pool, mmv_memo,
            );
        }
        return Ok(false);
    }
    if native_dense_supported(dt) {
        match kq_warp_gemv(be_, graph, dt, 1, in_f, out_f, 0) {
            Some((KqFma::Decode, crate::kernels::KqWarpAct::F32)) => {
                rec.linear_kq_warp_at(dt, w_addr, 0, xb, Some(rr), yf, in_f, out_f);
                return Ok(true);
            }
            Some((KqFma::Decode, crate::kernels::KqWarpAct::ExpInt8)) => {
                let (q8, _) = quant_q8_pooled(
                    rec,
                    pool,
                    be_,
                    xb,
                    1,
                    in_f,
                    Q8_TAGS_DECODE,
                    Some((memo_prev, x, "mmv")),
                )?;
                *mmv_memo = Some(MmvMemo::q8(x, 1, in_f, "mmv", &q8));
                rec.linear_exp_kq_warp_i8_at(
                    dt,
                    w_addr,
                    0,
                    pool[&q8.qa].as_ref(),
                    pool[&q8.dact].as_ref(),
                    Some(rr),
                    yf,
                    in_f,
                    out_f,
                );
                return Ok(true);
            }
            _ => {}
        }
        if kq_fma_gemv(be_, graph, dt, 1, in_f, out_f, 0) == Some(KqFma::Decode) {
            rec.linear_kq_fma_at(dt, w_addr, 0, xb, Some(rr), yf, in_f, out_f);
            return Ok(true);
        }
        if let Some(Q2Warp::Decode(mode)) = q2_warp_gemv(be_, graph, dt, 1, in_f, out_f, 0) {
            let (q8, _) = quant_q8_pooled(
                rec,
                pool,
                be_,
                xb,
                1,
                in_f,
                Q8_TAGS_DECODE,
                Some((memo_prev, x, "mmv")),
            )?;
            *mmv_memo = Some(MmvMemo::q8(x, 1, in_f, "mmv", &q8));
            rec.linear_mmv_q2_warp_mode_at(
                dt,
                w_addr,
                0,
                pool[&q8.qa].as_ref(),
                pool[&q8.dact].as_ref(),
                Some(rr),
                yf,
                in_f,
                out_f,
                mode,
            );
            return Ok(true);
        }
        // The int8 decode GEMV takes precedence where `mmv_mw_choice` offers it;
        // otherwise the scalar/old-mmv path.
        let mw = !moe_decode_float(be_, graph)
            && mmv_mw_choice(be_.caps(), be_.tuning(), dt, in_f, out_f, true);
        if mw {
            // FUSE_QUANT opt-in (`mmv_mw.fuse_quant`): inline activation
            // quantization, skip the separate quant_q8 dispatch. Only some dtypes
            // have that build (rows == 1 decode only).
            if be_.tuning().mmv_mw_fuse_quant
                && crate::recorder::mmv_mrow_fuseq_variant(
                    dt,
                    in_f,
                    true,
                    crate::recorder::MmvO4::of(be_.tuning()),
                )
                .is_some()
            {
                rec.linear_mmv_mrow_fuseq_at(dt, w_addr, 0, xb, Some(rr), yf, 1, in_f, out_f);
                return Ok(true);
            }
            let (q8, _) = quant_q8_pooled(
                rec,
                pool,
                be_,
                xb,
                1,
                in_f,
                Q8_TAGS_DECODE,
                Some((memo_prev, x, "mmv")),
            )?;
            *mmv_memo = Some(MmvMemo::q8(x, 1, in_f, "mmv", &q8));
            // Decode (m=1) dispatches the SAME kernel/reduction as the m>=3 verify
            // tier (`linear_mmv_mrow`, rows=1) — see `mmv_mw_choice`'s doc. This is
            // the fix for the mmv_mw/mrow reassociation gap (README footnote 3):
            // bit-identical to its m>=3 twin at the same position, unless
            // `mmv_mrow.m1_decode` gives decode a build of its own.
            rec.linear_mmv_mrow_at(
                dt,
                w_addr,
                0,
                pool[&q8.qa].as_ref(),
                pool[&q8.dact].as_ref(),
                pool[&q8.sact].as_ref(),
                Some(rr),
                yf,
                1,
                in_f,
                out_f,
            );
        } else if mmv_decode_admits(
            &be_.cfg().kernels.vulkan,
            be_.caps(),
            be_.tuning(),
            dt,
            in_f,
            out_f,
            true,
        ) {
            let (q8, _) = quant_q8_pooled(
                rec,
                pool,
                be_,
                xb,
                1,
                in_f,
                Q8_TAGS_DECODE,
                Some((memo_prev, x, "mmv")),
            )?;
            *mmv_memo = Some(MmvMemo::q8(x, 1, in_f, "mmv", &q8));
            rec.linear_add_mmv_at(
                dt,
                w_addr,
                pool[&q8.qa].as_ref(),
                pool[&q8.dact].as_ref(),
                pool[&q8.sact].as_ref(),
                rr,
                yf,
                in_f,
                out_f,
            );
        } else {
            rec.linear_add_native_at(dt, w_addr, xb, rr, yf, m, in_f, out_f);
        }
        return Ok(true);
    }
    if dt == infr_core::DType::F16 {
        if f16_fused_add_native_ok(be_.caps(), be_.tuning(), m, in_f, out_f, w_addr) {
            rec.linear_add_native_at(dt, w_addr, xb, rr, yf, m, in_f, out_f);
        } else {
            rec.linear_add_at(w_addr, xb, rr, yf, m, in_f, out_f);
        }
        return Ok(true);
    }
    Ok(false)
}

/// Fused prefill `Linear(m > 1)+Add`: record the selected tiled route with its residual epilogue
/// when that route has a residual build; `false` leaves the caller to run the pair unfused (the
/// Linear's route picks a build without the epilogue, so the standalone Add runs after it).
#[expect(
    clippy::too_many_arguments,
    reason = "the fused lowering call's inputs, residual operands and scratch context"
)]
fn fused_prefill_gemm(
    be_: &VulkanBackend,
    graph: &Graph,
    rec: &Recorder<'_>,
    dt: infr_core::DType,
    w_addr: u64,
    wbuf: Option<&dyn Buffer>,
    x: TensorId,
    xb: &dyn Buffer,
    rr: &dyn Buffer,
    yf: &dyn Buffer,
    final_dst: TensorId,
    m: usize,
    in_f: usize,
    out_f: usize,
    memo_prev: Option<MmvMemo>,
    pool: &mut ScratchPool,
    mmv_memo: &mut Option<MmvMemo>,
) -> Result<bool> {
    if matches!(dt, infr_core::DType::F16 | infr_core::DType::F32) {
        let is_f16 = dt == infr_core::DType::F16;
        // The f16 GEMV route (decode/multi-row) has no residual mrow build: keep its pair unfused.
        // The non-coopmat fma prefill tile does carry one, so take that when the routing picks it.
        if is_f16
            && f16_native_gemv_choice(
                be_.caps(),
                &be_.cfg().kernels.vulkan,
                be_.tuning(),
                m,
                in_f,
                out_f,
                w_addr,
            )
            .is_some()
        {
            return Ok(false);
        }
        let f32_small_mrow = !is_f16 && f32_small_mrow_ok(&be_.cfg().kernels.vulkan, m, in_f, 0);
        let route_caps = gemm_route_caps(
            be_.caps(),
            dt,
            be_.tuning().gemm_float_coopmat,
            be_.tuning().gemm_quant_coopmat,
            true,
        );
        let gemm_ok = !f32_small_mrow && out_f.is_multiple_of(64) && in_f.is_multiple_of(32);
        // The `_cm8_sg8` tile has no residual build: the pair stays unfused.
        if float_cm8_ok(
            be_.caps(),
            &be_.cfg().kernels.vulkan,
            be_.tuning(),
            graph,
            route_caps.as_ref(),
            dt,
            (m, in_f, out_f),
        ) {
            return Ok(false);
        }
        let cm8_ok = is_f16
            && cm8_gemm_ok(
                be_.caps(),
                be_.tuning(),
                &route_caps,
                dt,
                gemm_ok,
                wbuf.is_some(),
                in_f,
                out_f,
            );
        if cm8_ok {
            let call = LinearCall {
                be_,
                graph,
                dt,
                w: QuantWeight {
                    addr: w_addr,
                    buffer: wbuf,
                },
                w_off: 0,
                x: &x,
                xb,
                y: yf,
                dst: &final_dst,
                m,
                in_f,
                out_f,
                rec,
                memo_prev,
                softcap: None,
            };
            return coopmat_gemm_fused(call, cm8_ok, rr, pool, mmv_memo);
        }
        if is_f16 && gemm_ok && route_caps.is_none() && be_.caps().f16_coopmat() {
            return Ok(false);
        }
        let nc_tier = NcTier::with_caps(be_, &route_caps);
        if let Some(kind) = nc_gemm_choice(nc_tier, graph, dt, gemm_ok, m, in_f, out_f, 0) {
            let call = LinearCall {
                be_,
                graph,
                dt,
                w: w_addr,
                w_off: 0,
                x: &x,
                xb,
                y: yf,
                dst: &final_dst,
                m,
                in_f,
                out_f,
                rec,
                memo_prev,
                softcap: None,
            };
            return nc_prefill_gemm(call, kind, Some(rr), pool, mmv_memo);
        }
        return Ok(false);
    }
    if !native_dense_supported(dt) {
        return Ok(false);
    }
    let route_caps = gemm_route_caps(
        be_.caps(),
        dt,
        be_.tuning().gemm_float_coopmat,
        be_.tuning().gemm_quant_coopmat,
        true,
    );
    let nc_tier = NcTier::with_caps(be_, &route_caps);
    let gemm_ok = out_f.is_multiple_of(64) && in_f.is_multiple_of(32);
    let coopmat_gemm =
        gemm_ok && route_caps.is_none() && be_.caps().f16_coopmat() && native_dense_supported(dt);
    let cm8_ok = cm8_gemm_ok(
        be_.caps(),
        be_.tuning(),
        &route_caps,
        dt,
        gemm_ok,
        wbuf.is_some(),
        in_f,
        out_f,
    );
    // The 8x8x16 bf16 tile has no residual build: the pair stays unfused.
    if float_cm8_ok(
        be_.caps(),
        &be_.cfg().kernels.vulkan,
        be_.tuning(),
        graph,
        route_caps.as_ref(),
        dt,
        (m, in_f, out_f),
    ) {
        return Ok(false);
    }
    if coopmat_gemm || cm8_ok {
        let call = LinearCall {
            be_,
            graph,
            dt,
            w: QuantWeight {
                addr: w_addr,
                buffer: wbuf,
            },
            w_off: 0,
            x: &x,
            xb,
            y: yf,
            dst: &final_dst,
            m,
            in_f,
            out_f,
            rec,
            memo_prev,
            softcap: None,
        };
        return coopmat_gemm_fused(call, cm8_ok, rr, pool, mmv_memo);
    }
    if let Some(kind) = nc_gemm_choice(nc_tier, graph, dt, gemm_ok, m, in_f, out_f, 0) {
        let call = LinearCall {
            be_,
            graph,
            dt,
            w: w_addr,
            w_off: 0,
            x: &x,
            xb,
            y: yf,
            dst: &final_dst,
            m,
            in_f,
            out_f,
            rec,
            memo_prev,
            softcap: None,
        };
        return nc_prefill_gemm(call, kind, Some(rr), pool, mmv_memo);
    }
    // Per-row GEMV fallback route: the residual build is the same native GEMV with the residual
    // added in its epilogue, row-indexed by the shader.
    rec.linear_add_native_at(dt, w_addr, xb, rr, yf, m, in_f, out_f);
    Ok(true)
}
