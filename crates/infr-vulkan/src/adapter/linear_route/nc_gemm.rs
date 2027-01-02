//! Recording the non-coopmat tiled prefill GEMM, and the gates of its dp4a tiles.

use super::nc_tier::NcGemm;
use super::tiled::with_padded_dst;
use super::*;

/// Record one tiled non-coopmat prefill GEMM (`kind`: dp4a mmq, fma warptile or fp32 K-quant
/// tile) reading the weight at the 64-bit address
/// `call.w` (a resident weight's BDA, or a streamed slot's arena base) plus element offset `w_off`.
/// Same padded-dst dance as every tiled tier (`with_padded_dst`): the GEMM writes ceil(m/64)*64
/// rows. The caller has already checked the grid and `bda_weight_breaches` (refusing the op on the
/// resident path, keeping the GEMV on the streamed one). The dp4a arm quantizes `x` into the
/// pooled `mmq_*` scratch unless `memo_prev` says that scratch already holds it (the
/// `mmv_memo` protocol of `lower_op`), and records that it does.
pub(in crate::adapter) fn nc_prefill_gemm(
    call: LinearCall<'_, '_, u64>,
    kind: NcGemm,
    residual: Option<&dyn Buffer>,
    pool: &mut ScratchPool,
    mmv_memo: &mut Option<MmvMemo>,
) -> Result<bool> {
    let LinearCall {
        be_,
        graph,
        dt,
        w: w_addr,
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
        ..
    } = call;
    // The dp4a mmq arm's route is decided up front: the dense single-code tile is the one with
    // the `-DUSE_RES` residual epilogue, and a fused caller must fall back unfused before any
    // output copy is recorded when the selected tile has no residual build.
    let nblk = in_f / 32;
    let mpad = m.div_ceil(64) * 64;
    let kq = dp4a_kq_ok(be_.tuning(), dt, m, in_f, out_f, w_off);
    let kq_lo = kq
        && crate::kernels::native_gemm_dp4a_kq_lo_spv(dt).is_some()
        && crate::kernels::dp4a_kq_lo_shared_bytes(dt)
            <= be_.caps().max_shared_memory_bytes as usize;
    let mmq_lo =
        crate::kernels::native_gemm_mmq_lo_spv(dt, crate::kernels::LoForm::Split).is_some();
    let lo = be_.tuning().gemm_mmq_lo(dt)
        && (kq_lo || mmq_lo || !infr_core::tensor::moe_mmq_needs_sact(dt));
    let kq = if lo && !kq_lo && mmq_lo { false } else { kq };
    let wide = !kq
        && mmq_wide_ok(
            be_.tuning(),
            be_.caps().max_shared_memory_bytes as usize,
            dt,
            lo,
            m,
            in_f,
            out_f,
            w_off,
        );
    let fused = lo
        && if kq {
            kq_lo
        } else if wide {
            true
        } else {
            mmq_lo
        };
    if residual.is_some() {
        let supported = match kind {
            NcGemm::Mmq => !(kq || lo || wide),
            NcGemm::Fma => true,
            NcGemm::FmaWide { splits, .. } => splits == 1,
            NcGemm::KqFma { .. } => false,
        };
        if !supported {
            return Ok(false);
        }
    }
    with_padded_dst(be_, graph, rec, dst, y, m, out_f, pool, |pool, out| {
        match kind {
            NcGemm::Mmq => {
                // Same pooled scratch tags/sizes as the coopmat tier's Q4_K-mmq arm — one shape's
                // scratch serves both, and only one of them runs per Linear.
                let qa = pooled(pool, be_, "mmq_qa", mpad * in_f)?;
                let dact = pooled(pool, be_, "mmq_dact", mpad * nblk * 2)?;
                let sact = pooled(pool, be_, "mmq_sact", mpad * nblk * 2)?;
                // Two-code activations (tuning parameter `gemm.mmq_lo`, quant_q8.comp's `-DLO`):
                // the second code and its sum in scratch of their own. A dtype with a `-DACT_LO`
                // build that fits this device reads both codes in one dispatch; the others run
                // their plain GEMM once per code, the second pass on the first code's scale, and
                // add its output scaled down to the second code's step.
                // A format whose GEMM reads the block sum needs a fused build (the plain GEMM
                // cannot take the second code's sum on its scale): every such format has one.
                let lo_bufs = if lo {
                    Some((
                        pooled(pool, be_, "mmq_qlo", mpad * in_f)?,
                        pooled(pool, be_, "mmq_slo", mpad * nblk * 4)?,
                    ))
                } else {
                    None
                };
                // Only the two-pass arm needs a second output, so only it pools one.
                let lo_out = if lo && !fused {
                    Some(pooled(pool, be_, "mmq_lo_out", mpad * out_f * 4)?)
                } else {
                    None
                };
                // Its own memo tag: these buffers are sized to whole 64-row tiles, so they are
                // the int8 coopmat arm's (`"mmq"`) only when m happens to be a multiple of 64.
                // The two-code quantizer rounds its first code differently, so it has a tag too.
                let tag = if lo { "mmq_nc_lo" } else { "mmq_nc" };
                let memo_cur = MmvMemo::mmq(*x, m, in_f, tag, qa, dact, sact, lo_bufs);
                if !MmvMemo::can_reuse(memo_prev, memo_cur) {
                    match &lo_bufs {
                        Some((qlo, slo)) => rec.quant_q8_lo(
                            xb,
                            pool[&qa].as_ref(),
                            pool[&dact].as_ref(),
                            pool[&sact].as_ref(),
                            pool[qlo].as_ref(),
                            pool[slo].as_ref(),
                            m,
                            in_f,
                        ),
                        None => rec.quant_q8(
                            xb,
                            pool[&qa].as_ref(),
                            pool[&dact].as_ref(),
                            pool[&sact].as_ref(),
                            m,
                            in_f,
                        ),
                    }
                }
                *mmv_memo = Some(memo_cur);
                let (q, d, s) = (
                    pool[&qa].as_ref(),
                    pool[&dact].as_ref(),
                    pool[&sact].as_ref(),
                );
                if let (true, Some((qlo, slo))) = (fused, &lo_bufs) {
                    let (ql, sl) = (pool[qlo].as_ref(), pool[slo].as_ref());
                    if kq {
                        rec.matmul_dp4a_kq_lo(
                            dt,
                            [q, d, s],
                            [ql, sl],
                            w_addr,
                            w_off,
                            out,
                            m,
                            in_f,
                            out_f,
                        );
                    } else if wide {
                        rec.matmul_mmq_wide_lo_at(
                            dt,
                            be_.tuning().gemm_mmq_wide,
                            wide_lo_form(be_.tuning(), dt),
                            [q, d, s, ql, sl],
                            w_addr,
                            w_off,
                            out,
                            m,
                            in_f,
                            out_f,
                        );
                    } else {
                        rec.matmul_mmq_lo_at(
                            dt,
                            lo_form(be_.tuning(), dt),
                            [q, d, s, ql, sl],
                            w_addr,
                            w_off,
                            out,
                            m,
                            in_f,
                            out_f,
                        );
                    }
                    return Ok(());
                }
                // Each pass reads codes the two-code quantizer wrote where `lo`, so it declares
                // that quantizer: a plain declaration there is a dispatch inconsistent with its
                // inputs in the precision report. Only the 64x64 `mmq` tile runs two-pass: the
                // wide tile is fused whenever `lo`, and every format with a dp4a K-quant GEMM has
                // an `mmq` `_lo` build, which takes it off the dp4a arm above.
                debug_assert!(
                    !lo || !(kq || wide),
                    "the two-pass arm is the 64x64 mmq tile"
                );
                let quant = if lo {
                    crate::precision::Q8_TWO_CODE
                } else {
                    crate::precision::Q8_PLAIN
                };
                let gemm = |q: &dyn Buffer, d: &dyn Buffer, s: &dyn Buffer, o: &dyn Buffer| {
                    if kq {
                        rec.matmul_dp4a_kq(dt, q, d, s, w_addr, w_off, o, m, in_f, out_f);
                    } else if wide {
                        rec.matmul_mmq_wide_at(
                            dt,
                            be_.tuning().gemm_mmq_wide,
                            q,
                            d,
                            s,
                            w_addr,
                            w_off,
                            o,
                            m,
                            in_f,
                            out_f,
                        );
                    } else {
                        rec.matmul_mmq_quant_at(
                            dt, quant, q, d, s, w_addr, w_off, o, residual, m, in_f, out_f,
                        );
                    }
                };
                gemm(q, d, s, out);
                if let (Some((qlo, slo)), Some(lo_out)) = (&lo_bufs, &lo_out) {
                    let lo_out = pool[lo_out].as_ref();
                    gemm(pool[qlo].as_ref(), d, pool[slo].as_ref(), lo_out);
                    // The tiled GEMMs write whole 64-row tiles; only the m real rows are added.
                    rec.add_scaled(
                        lo_out,
                        out,
                        1.0 / crate::recorder::QUANT_Q8_LO_DIV,
                        m * out_f,
                    );
                }
            }
            NcGemm::Fma => {
                rec.matmul_fma_at(dt, xb, w_addr, w_off, out, residual, m, in_f, out_f);
            }
            NcGemm::FmaWide { bn, splits } => {
                if splits > 1 {
                    let pk = pooled(pool, be_, "kq_splitk_part", splits * mpad * out_f * 4)?;
                    rec.matmul_fma_wide_splitk_at(
                        dt,
                        bn,
                        xb,
                        w_addr,
                        w_off,
                        pool[&pk].as_ref(),
                        out,
                        m,
                        in_f,
                        out_f,
                        splits,
                    );
                } else {
                    rec.matmul_fma_wide_at(
                        dt, bn, xb, w_addr, w_off, out, residual, m, in_f, out_f,
                    );
                }
            }
            NcGemm::KqFma { bn, splits } => {
                if splits > 1 {
                    let pk = pooled(pool, be_, "kq_splitk_part", splits * mpad * out_f * 4)?;
                    rec.matmul_kq_fma_splitk_at(
                        dt,
                        bn,
                        xb,
                        w_addr,
                        w_off,
                        pool[&pk].as_ref(),
                        out,
                        m,
                        in_f,
                        out_f,
                        splits,
                    );
                } else {
                    rec.matmul_kq_fma_at(dt, bn, xb, w_addr, w_off, out, m, in_f, out_f);
                }
            }
        }
        Ok(())
    })?;
    Ok(true)
}

/// Does the non-coopmat tier's dp4a GEMM for `(dt, m, in_f, out_f, w_off)` take the K-quant
/// register-blocked kernel (`native_gemm_dp4a_kq.comp`) rather than the per-dtype
/// `native_gemm_mmq_*` tile? Only where the tuning parameter `gemm.dp4a_kq` is on. Its shape
/// contract is whole superblocks along k, whole tiles along n, and a 1-D grid inside the
/// guaranteed `maxComputeWorkGroupCount[0]`; at or below `gemm.dp4a_kq_min_rows` (default 64)
/// the smaller mmq tile wastes less.
pub(in crate::adapter) fn dp4a_kq_ok(
    t: &crate::tuning::Tuning,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
) -> bool {
    let tile = crate::kernels::DP4A_KQ_TILE;
    t.gemm_dp4a_kq
        && m > t.gemm_dp4a_kq_min_rows
        && crate::kernels::native_gemm_dp4a_kq_spv(dt).is_some()
        && in_f.is_multiple_of(256)
        && w_off.is_multiple_of(256)
        && (in_f / 32).is_multiple_of(tile.k_blocks)
        && out_f.is_multiple_of(tile.rows)
        && m.div_ceil(tile.tokens) * (out_f / tile.rows) <= Recorder::MAX_GROUP_COUNT_X as usize
}

/// `gemm.mmq_lo_joint`: how the dense 64x64 mmq tile takes two codes per activation. A format
/// without a joint build (`Q4_0`, `IQ4_XS`) keeps [`crate::kernels::LoForm::Split`].
pub(in crate::adapter) fn lo_form(
    t: &crate::tuning::Tuning,
    dt: infr_core::DType,
) -> crate::kernels::LoForm {
    let form = if t.gemm_mmq_lo_joint {
        crate::kernels::LoForm::Joint
    } else {
        crate::kernels::LoForm::Split
    };
    if crate::kernels::native_gemm_mmq_lo_spv(dt, form).is_some() {
        form
    } else {
        crate::kernels::LoForm::Split
    }
}

/// [`lo_form`] for the wide tile `gemm.mmq_wide` picks: `LoForm::Split` where that tile has no
/// joint build for `dt`.
fn wide_lo_form(t: &crate::tuning::Tuning, dt: infr_core::DType) -> crate::kernels::LoForm {
    let form = lo_form(t, dt);
    if crate::kernels::native_gemm_mmq_wide_spv(dt, t.gemm_mmq_wide, Some(form)).is_some() {
        form
    } else {
        crate::kernels::LoForm::Split
    }
}

/// Does the non-coopmat tier's dp4a GEMM take the wide, low-register `native_gemm_mmq_wide` tile
/// (`gemm.mmq_wide`)? Requires `gemm.mmq_wide != off`, `m >= gemm.mmq_wide_min_m`, `in_f` aligned
/// to 128 (`PQ2_0`, `Q1_0`, `PTQ1_0`), 256 (`TQ1_0`, `IQ4_XS`), or 64 (all other formats),
/// `out_f % bn == 0`, `w_off` aligned to 256 (`Q4_K`, `Q5_K`, `Q6_K`, `TQ1_0`, `IQ4_XS`,
/// `IQ2_S`, `IQ3_S`), 128
/// (`PQ2_0`, `Q1_0`, `PTQ1_0`), 64 (`Q2_0`, `PQ1_0`), or 32 (`Q5_0`, `Q5_1`, `Q8_0`, `Q4_0`,
/// `Q4_1`, `IQ4_NL`, `MXFP4`), a compiled build for `(dt, tile, lo)`, and shared memory within
/// the device's
/// `max_shared_bytes`.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of this routing decision"
)]
pub(in crate::adapter) fn mmq_wide_ok(
    t: &crate::tuning::Tuning,
    max_shared_bytes: usize,
    dt: infr_core::DType,
    lo: bool,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
) -> bool {
    let Some(bn) = t.gemm_mmq_wide.bn() else {
        return false;
    };
    let lo = lo.then(|| wide_lo_form(t, dt));
    let w_align = match dt {
        infr_core::DType::Q4K
        | infr_core::DType::Q5K
        | infr_core::DType::Q6K
        | infr_core::DType::Tq1_0
        | infr_core::DType::Iq4Xs
        | infr_core::DType::Iq2S
        | infr_core::DType::Iq3S => 256,
        infr_core::DType::Pq2_0 | infr_core::DType::Q1_0 | infr_core::DType::Ptq1_0 => 128,
        infr_core::DType::Q2_0 | infr_core::DType::Pq1_0 => 64,
        _ => 32,
    };
    let k_align = match dt {
        infr_core::DType::Pq2_0 | infr_core::DType::Q1_0 | infr_core::DType::Ptq1_0 => 128,
        infr_core::DType::Tq1_0 | infr_core::DType::Iq4Xs => 256,
        _ => 64,
    };
    m >= t.gemm_mmq_wide_min_m
        && in_f != 0
        && out_f != 0
        && in_f.is_multiple_of(k_align)
        && out_f.is_multiple_of(bn)
        && w_off.is_multiple_of(w_align)
        && crate::kernels::native_gemm_mmq_wide_spv(dt, t.gemm_mmq_wide, lo).is_some()
        && crate::kernels::mmq_wide_shared_bytes(dt, t.gemm_mmq_wide, lo) <= max_shared_bytes
}
