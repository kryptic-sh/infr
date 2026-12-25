//! `lower_op`'s arms for `Op::Linear`.

use super::*;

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
        op_idx,
        rec,
        fused_add,
        transient,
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
    };
    // An EXL3 trellis weight is resident and never streamed: the rotations around it are
    // graph ops, so this is the product in the rotated basis alone.
    if dt == infr_core::DType::Exl3 {
        if wsub.is_some() {
            return Err(be(
                "vulkan adapter: a streamed Linear weight is an EXL3 trellis",
            ));
        }
        let rotated = match exl3_linear::fold_of(
            graph,
            op_idx,
            be_.tuning().exl3_mmv_fuse_had,
            be_.cfg().kernels.vulkan.fuse_add,
        ) {
            Some(exl3_linear::Fold::Linear(f)) => Some(exl3_linear::RotatedBufs {
                x: r(f.x)?,
                suh: r(f.suh)?,
                svh: r(f.svh)?,
                res: f.res.map(r).transpose()?,
                dst: r(f.dst)?,
            }),
            _ => None,
        };
        return exl3_linear::exl3_linear(call.with_weight(w), pool, transient, mmv_memo, rotated);
    }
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
            return float_linear(
                call.with_weight(arena_addr),
                pool,
                transient,
                mmv_memo,
                true,
            );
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
            transient,
            mmv_memo,
        );
    }
    // Fused Linear+Add (decode residual): one GEMV with the residual added in-kernel —
    // see linear_add_peephole. `y` (the Linear's scratch dst) is never written.
    if let Some((residual, final_dst)) = fused_add.get(&op_idx) {
        // Streamed weights are filtered OUT of `fused_add` before the op loop (the fused
        // kernels bake a zero weight offset); reaching here with a substitution means the
        // filter was bypassed — fail loudly, slot 0's `elem_base == 0` would otherwise
        // slip through the w_off check below.
        if wsub.is_some() {
            return Err(be(
                "vulkan adapter: streamed Linear reached the fused-add path",
            ));
        }
        if w_off != 0 {
            return Err(be("vulkan adapter: Linear w_off with fused residual"));
        }
        let (rr, yf) = (r(*residual)?, r(*final_dst)?);
        let cx = FusedAddGemv {
            be_,
            graph,
            rec,
            dt,
            w,
            x: *x,
            xb,
            rr,
            yf,
            m,
            in_f,
            out_f,
            memo_prev,
        };
        return fused_add_gemv(cx, pool, mmv_memo);
    }
    // Float weights take their own dispatch, shared with the streamed arm above. None of
    // the native-only tiers below has a float build (`float_weights_skip_native_tiers`).
    if matches!(dt, infr_core::DType::F16 | infr_core::DType::F32) {
        let w_addr = w
            .device_addr()
            .expect("resident-BDA weight: float Linear requires a u64 BDA address");
        return float_linear(call.with_weight(w_addr), pool, transient, mmv_memo, true);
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
        transient,
        mmv_memo,
    )?;
    Ok(())
}

/// What [`fused_add_gemv`] records: the Linear's weight and input, the residual it adds and the
/// buffer the sum goes to.
struct FusedAddGemv<'a, 'r> {
    be_: &'a VulkanBackend,
    graph: &'a Graph,
    rec: &'a Recorder<'r>,
    dt: infr_core::DType,
    w: &'a dyn Buffer,
    x: TensorId,
    xb: &'a dyn Buffer,
    rr: &'a dyn Buffer,
    yf: &'a dyn Buffer,
    m: usize,
    in_f: usize,
    out_f: usize,
    memo_prev: Option<MmvMemo>,
}

/// The GEMV of a fused Linear+Add: the kernel that adds the residual in place, by weight format
/// and tuning.
fn fused_add_gemv(
    cx: FusedAddGemv<'_, '_>,
    pool: &mut ScratchPool,
    mmv_memo: &mut Option<MmvMemo>,
) -> Result<()> {
    let FusedAddGemv {
        be_,
        graph,
        rec,
        dt,
        w,
        x,
        xb,
        rr,
        yf,
        m,
        in_f,
        out_f,
        memo_prev,
    } = cx;
    if native_dense_supported(dt) {
        match kq_warp_gemv(be_, graph, dt, 1, in_f, out_f, 0) {
            Some((KqFma::Decode, crate::kernels::KqWarpAct::F32)) => {
                rec.linear_kq_warp(dt, w, 0, xb, Some(rr), yf, in_f, out_f);
                return Ok(());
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
                rec.linear_exp_kq_warp_i8(
                    dt,
                    w,
                    0,
                    pool[&q8.qa].as_ref(),
                    pool[&q8.dact].as_ref(),
                    Some(rr),
                    yf,
                    in_f,
                    out_f,
                );
                return Ok(());
            }
            _ => {}
        }
        if kq_fma_gemv(be_, graph, dt, 1, in_f, out_f, 0) == Some(KqFma::Decode) {
            rec.linear_kq_fma(dt, w, 0, xb, Some(rr), yf, in_f, out_f);
            return Ok(());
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
            let arena_addr = w.device_addr().expect(
                "resident-BDA weight: linear_mmv_q2_warp_mode_at requires a u64 BDA \
                     device address",
            );
            rec.linear_mmv_q2_warp_mode_at(
                dt,
                arena_addr,
                0,
                pool[&q8.qa].as_ref(),
                pool[&q8.dact].as_ref(),
                Some(rr),
                yf,
                in_f,
                out_f,
                mode,
            );
            return Ok(());
        }
        // The int8 decode GEMV takes precedence where `mmv_mw_choice` offers it;
        // otherwise the scalar/old-mmv path.
        let mw = !moe_decode_float(be_, graph)
            && mmv_mw_choice(
                be_.caps(),
                &be_.cfg().kernels.vulkan,
                be_.tuning(),
                dt,
                in_f,
                out_f,
                true,
            );
        if mw {
            // FUSE_QUANT opt-in (`mmv_mw.fuse_quant`): inline activation
            // quantization, skip the separate quant_q8 dispatch. Only some dtypes
            // have that build.
            if be_.tuning().mmv_mw_fuse_quant
                && crate::recorder::mmv_mrow_fuseq_variant(
                    &be_.cfg().kernels.vulkan,
                    dt,
                    in_f,
                    true,
                    crate::recorder::MmvO4::of(be_.tuning()),
                )
                .is_some()
            {
                rec.linear_mmv_mrow_fuseq(dt, w, 0, xb, Some(rr), yf, 1, in_f, out_f);
                return Ok(());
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
            // bit-identical to its m>=3 twin at the same position.
            rec.linear_mmv_mrow(
                dt,
                w,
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
        } else if mmv_decode_enabled(&be_.cfg().kernels.vulkan)
            && be_.tuning().mmv_decode_enabled
            && be_.caps().i8_dot
            && in_f.is_multiple_of(32)
            && in_f * out_f >= MMV_MIN_ELEMS
            && crate::kernels::native_mmv_kernel_name(dt, true).is_some()
        {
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
            rec.linear_add_mmv(
                dt,
                w,
                pool[&q8.qa].as_ref(),
                pool[&q8.dact].as_ref(),
                pool[&q8.sact].as_ref(),
                rr,
                yf,
                in_f,
                out_f,
            );
        } else {
            rec.linear_add_native(dt, w, xb, rr, yf, m, in_f, out_f);
        }
    } else if dt == infr_core::DType::F16 {
        let w_addr = w
            .device_addr()
            .expect("resident-BDA weight: fused F16 Linear+Add requires a u64 BDA device address");
        if f16_fused_add_native_ok(be_.caps(), be_.tuning(), m, in_f, out_f, w_addr) {
            rec.linear_add_native_at(dt, w_addr, xb, rr, yf, m, in_f, out_f);
        } else {
            rec.linear_add_at(w_addr, xb, rr, yf, m, in_f, out_f);
        }
    } else {
        rec.linear_add(w, xb, rr, yf, m, in_f, out_f);
    }
    Ok(())
}
