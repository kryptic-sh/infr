//! `Op::Linear` on a native quantized weight.

use super::f32_prefill::mrow_tier_of;
use super::mrow::{mrow_arm, untiled_int8_chunk, MrowArm};
use super::nc_gemm::nc_prefill_gemm;
use super::nc_tier::{gemm_route_caps, nc_gemm_choice, NcTier};
use super::q8::{quant_q8_pooled, Q8_TAGS_DECODE, Q8_TAGS_VERIFY};
use super::tiled::{native_warp_gemm, with_padded_dst};
use super::*;

/// A quantised `Op::Linear` weight: where its bytes start, and the buffer holding them when it
/// is resident.
#[derive(Clone, Copy)]
pub(in crate::adapter) struct QuantWeight<'a> {
    /// The weight's first byte as a 64-bit device address: a resident weight's BDA, or the arena
    /// slot a dense-streaming pool staged it into.
    pub(in crate::adapter) addr: u64,
    /// The resident weight's buffer, for the few tiers whose kernel binds the weight as a
    /// descriptor rather than reading it by address; `None` for a streamed slot, which those
    /// tiers skip.
    pub(in crate::adapter) buffer: Option<&'a dyn Buffer>,
}

/// One [`quant_linear`] call: what the op names and where it records. The route functions take it
/// whole and each reads the parts it needs.
#[derive(Clone, Copy)]
struct QuantCall<'a, 'r> {
    be_: &'a VulkanBackend,
    graph: &'a Graph,
    dt: infr_core::DType,
    w: QuantWeight<'a>,
    w_off: usize,
    x: &'a TensorId,
    xb: &'a dyn Buffer,
    y: &'a dyn Buffer,
    dst: &'a TensorId,
    m: usize,
    in_f: usize,
    out_f: usize,
    rec: &'a Recorder<'r>,
    memo_prev: Option<(TensorId, usize, usize, &'static str)>,
}

/// `Op::Linear` on a native quantised weight (`native_dense_supported`, plus any dtype the
/// non-coopmat fma tier reads), resident or streamed: the one routing both take, so a streamed
/// weight runs the kernel its resident twin would for the same shape, device and switches, and
/// only the weight's address differs. Not reached for F16/F32 (`float_linear`) or a fused
/// Linear+Add.
///
/// Where a streamed weight (`w.buffer` is `None`) cannot follow the resident route:
///  • the tiers whose kernel binds the weight buffer — every one of them opt-in: the `_cm8`
///    warptile, the fp8, bf16 and int8 Q8_0 coopmat GEMMs (the last has an arena-addressed build,
///    compiled for its parity test only) — are skipped, and the Linear takes the next tier down
///    (the non-coopmat tier where `_cm8` would run);
///  • the narrow Q4_K dp4a GEMM reads the slot through the arena-addressed build of the same
///    shader (`matmul_mmq_at`);
///  • a tiled GEMM it cannot take (a weight past the u32 addressing cap) keeps the per-row GEMV,
///    where the resident Linear fails loudly.
///
/// The quantised-activation memo (see `LowerCtx::mmv_memo`) holds `quant_q8(x)` only, keyed by
/// the activation tensor and shape, so it is independent of the weight and of where it lives.
/// Staging a streamed weight between two Linears that share `x` records a copy into the arena
/// and nothing that writes the pooled quant scratch, and a segment cut or ring rotation in
/// between keeps that scratch (the pool lives for the whole forward) and orders the new
/// segment after the old with a seeded barrier.
#[allow(clippy::too_many_arguments)]
pub(in crate::adapter) fn quant_linear(
    be_: &VulkanBackend,
    graph: &Graph,
    dt: infr_core::DType,
    w: QuantWeight<'_>,
    w_off: usize,
    x: &TensorId,
    xb: &dyn Buffer,
    y: &dyn Buffer,
    dst: &TensorId,
    m: usize,
    in_f: usize,
    out_f: usize,
    rec: &Recorder<'_>,
    pool: &mut ScratchPool,
    transient: &mut Vec<Box<dyn Buffer>>,
    memo_prev: Option<(TensorId, usize, usize, &'static str)>,
    mmv_memo: &mut Option<(TensorId, usize, usize, &'static str)>,
) -> Result<()> {
    let call = QuantCall {
        be_,
        graph,
        dt,
        w,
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
    // Prefill (m>1): a TILED GEMM writes ceil(m/64)*64 rows DIRECTLY into `y` (Internal
    // buffers are row-padded to 64 up front, so no temp/copy). Needs n%64==0, k%32==0.
    //  • Q4_K → mmq (dp4a int8): quantize activations once, integer matmul on the raw
    //    blocks (no per-GEMM weight dequant) — the u4 prefill default.
    //  • other native quants → coopmat `matmul_native` (in-shader dequant).
    //  • f16 (float weights are uploaded as f16) → f16 coopmat `matmul_proj`.
    // Decode (m=1) and non-tileable shapes fall through to the GEMV.
    // Small multi-row batches (m = 2..8: spec-decode verify rows, a short chat-turn
    // suffix prefill) take the multi-row GEMV first — the single-M-tile coopmat GEMM
    // launches only n/64 workgroups (underfills the GPU: measured 51-182 GB/s effective
    // weight stream vs the GEMV class's 292-651 on a 7900 XTX), and the plain GEMV
    // re-streams the weight per row. 7900 XTX, 8B Q4_K shapes: m=2 is 5.6-8.3x the GEMM
    // route, m=4 1.4-4.1x, m=8 1.7-2.6x — EXCEPT very wide n at m>=5 (gate+up n=24576:
    // 384 tiles fill the GPU and the mrow's per-thread m*32-FMA inner loop turns
    // ALU-bound on some shapes), so m=5..8 gates on `out_f <= mmv_mrow.wide_out_f_max`
    // (default 65536). Writes exactly m rows (no padded-dst dance). Formats without an mrow
    // build fall through to the GEMM; INFR_NO_MROW forces the old route (A/B).
    // The multi-row GEMV tier's decision (the row bands, and the int8 kernel's own gates — see
    // `mrow_arm`) is shared with `prefill_is_f32_only`, so the f32-only prefill gate reads the
    // same bands this routing takes.
    // The fp32 K-quant GEMVs (`gemv.kq_fma`): the decode row and the MTP verify batch are
    // dispatched HERE, from one predicate and ahead of every int8 route, so the two cannot land
    // on different numerics. The verify twin is bit-identical to the decode kernel row for row;
    // an int8 decode tier taken first for the same weight (as `mmv_mw_choice` below would, for
    // every weight of 2M elements up on a device with an int8 dot) would leave verify fp32 and
    // decode int8-quantized. The int8 bands' own gates (an accelerated dot, a weight size
    // floor, an output width cutoff) likewise say nothing about what decode took.
    if kq_float_gemv(call, pool, mmv_memo)? {
        return Ok(());
    }
    if q2_warp_route(call, pool, mmv_memo)? {
        return Ok(());
    }
    // The multi-row GEMVs index the weight in u32 and are not chunked, so a weight past the
    // addressing cap leaves this tier for the chunked per-row GEMV (`mrow_arm` declines it).
    // `gemm.float_coopmat` off sees a bf16 weight's device as one without f16 coopmat, and
    // `gemm.quant_coopmat` off does the same for every other native format, so the non-coopmat
    // tier takes them (`nc_gemm_choice`).
    let route_caps = gemm_route_caps(
        be_.caps(),
        dt,
        be_.tuning().gemm_float_coopmat,
        be_.tuning().gemm_quant_coopmat,
        true,
    );
    let nc_tier = NcTier::with_caps(be_, &route_caps);
    let mrow_tier = mrow_tier_of(nc_tier, graph, m);
    if mrow_route(call, mrow_tier, pool, mmv_memo)? {
        return Ok(());
    }
    let gemm_ok = m > 1 && out_f.is_multiple_of(64) && in_f.is_multiple_of(32);
    // The whole GEMM tier below (matmul_native*/matmul_proj, the coopmat tiled prefill
    // GEMM) dispatches ONLY coopmat SPIR-V — RADV still executes it on hardware without
    // the feature (silent, no fault), so gating is required, not optional (issue: coopmat
    // dispatch on a device that lacks VK_KHR_cooperative_matrix segfaults on some
    // drivers). `!caps.f16_coopmat` routes to the NON-COOPMAT GEMM tier below (`nc_mmq`/
    // `nc_fma` — real tiled GEMMs with no coopmat SPIR-V), and only past that to the
    // scalar `else` arms (`linear_native`/`linear`/`linear_f32` — the SAME scalar
    // dequant-in-shader kernels the m==1 decode GEMV already uses, generalized to
    // `rows=m`; they dispatch `rows*out_f` (or row-tiled) workgroups with no upper bound
    // on `rows`, so they are a drop-in, just without any weight-reuse-across-rows win).
    // Bit-identical to before when caps are all true.
    // ── 8x8x16 coopmat prefill GEMM tier (Intel Arc/ANV XMX; `caps.f16_coopmat_8x8()` is
    // true only when the device enumerates the 8x8x16 f16 shape AND `gemm.cm8` is on —
    // NEVER on RADV, which enumerates 16x16x16 and keeps the full tier below untouched).
    // Only `native_gemm_warp`'s `_cm8` builds exist at this shape: one fixed
    // NARROW_N+BM32 tile (BN=128, BK=64 → n%128, k%64) over the hot k-quants + Q8_0.
    // Anything it can't cover (dtype without a `_cm8` build, non-dividing shape) keeps
    // falling to the nc_mmq/nc_fma tier — the Arc default this knob A/Bs against.
    // Its kernel binds the weight as a descriptor, so a streamed slot (no buffer) never takes it.
    let cm8_ok = gemm_ok
        && w.buffer.is_some()
        && be_.caps().f16_coopmat_8x8()
        && out_f.is_multiple_of(128)
        && in_f.is_multiple_of(64)
        && crate::gemm::native_gemm_warp_cm8_build_spv(dt).is_some();
    let is_gemm = cm8_ok
        || (gemm_ok
            && route_caps.is_none()
            && be_.caps().f16_coopmat()
            && native_dense_supported(dt));
    // ── NON-COOPMAT prefill GEMM tier (never taken when `caps.f16_coopmat`, except for a bf16
    // weight with `gemm.float_coopmat` off, or a quantized one with `gemm.quant_coopmat` off —
    // zero effect on coopmat-capable defaults). The Intel Arc A770 (Mesa ANV) enumerates f16
    // coopmat only at M=8,N=8,K=16 — `caps.f16_coopmat()` is false there (see
    // init/capabilities.rs) — but HAS packed int8 dot, and prefill GEMMs previously fell all the
    // way to the per-row scalar GEMVs (the field-measured 10-30x prefill gap; decode was already
    // at parity).
    // This tier remains the Arc DEFAULT; the opt-in `cm8_ok` XMX tier above takes only
    // the Linears it covers, and only under `gemm.cm8`.
    // Three arms (`nc_gemm_choice`), same padded-dst convention as `is_gemm`:
    //  • `NcGemm::KqFma`: the tuning parameter `gemm.kq_fma` (off unless set; see its rule)
    //    and a Q4_0/Q4_K/Q6_K weight whose plan fits the device (`kq_fma_plan`) → the fp32
    //    K-quant tile (`matmul_kq_fma_at`, native_gemm_kq_fma.comp — f32 activations, no int8
    //    prepass).
    //    A shape it declines takes the arms below.
    //  • `NcGemm::Mmq` (`nc_mmq`): weight dtype in `infr_core::tensor::MOE_MMQ_DTYPES` +
    //    `caps.i8_dot` → the DENSE dp4a mmq GEMM family (`matmul_mmq_at` — the same shader
    //    code the batched MoE expert path already gates on `i8_dot` alone, base-grid
    //    build), fed by the same `quant_q8` activation prepass the coopmat tier's Q4_K-mmq
    //    arm uses.
    //  • `NcGemm::Fma` (`nc_fma`): f16/bf16/f32 weights (no integer codes to dp4a) → the
    //    shared-memory fma warptile (`matmul_fma_at`, native_gemm_fma.comp — no subgroup
    //    ops, no f16 exts; bf16 reads stay native, no f32 upconvert).
    // All read the weight by 64-bit address, so a streamed weight takes the same tier.
    // Exercisable on coopmat hardware via INFR_NO_COOPMAT=1 (init/capabilities.rs's force-disable
    // test knob — drops the device feature itself, a faithful simulation). INFR_NO_MMQ_FALLBACK=1
    // disables the WHOLE tier (every arm) for A/B against the scalar floor.
    let nc = nc_gemm_choice(nc_tier, graph, dt, gemm_ok, m, in_f, out_f, w_off);
    // A `>= 2^32`-element weight (a big-vocab lm_head/embed) can only take the CHUNKED GEMV
    // (decode m=1, or the per-input-row GEMV) — the tiled coopmat/nc GEMMs below decode a
    // 64-row weight tile that can't be split into single input rows, so a breach on this
    // path (a multi-row lm_head: MTP speculative verify or all-position logits) must fail
    // loudly, never wrap. Issue #77: covered classes chunk; everything else stays loud.
    let vk = &be_.cfg().kernels.vulkan;
    let tiled = is_gemm || nc.is_some();
    if tiled
        && crate::recorder::bda_weight_breaches(dt, in_f, out_f, vk)
        && (w.buffer.is_none() || m <= MROW_BANDS[MROW16_BAND].max_m)
    {
        // The chunked per-row GEMV instead of failing: it chunks a breaching weight and has no
        // grid cap. A streamed weight takes it at any row count — the route a streamed prefill
        // ran on before it took the tiled GEMMs — and a resident one in the multi-row band,
        // whose own kernels declined the breaching weight above. A resident tiled GEMM past
        // that band stays loud.
        rec.linear_native_routed_at(dt, w.addr, w_off, xb, y, m, in_f, out_f);
        return Ok(());
    }
    if tiled && crate::recorder::bda_weight_breaches(dt, in_f, out_f, vk) {
        return Err(be(format!(
            "vulkan adapter: output-projection tiled GEMM (m={m}, in_f={in_f}, \
             out_f={out_f}, {dt:?}) reads a >= 2^32-element weight — chunked dispatch \
             covers only m=1 decode and the per-row GEMV (issue #77). This is a multi-row \
             lm_head (speculative verify / all-position logits) on a big-vocab model."
        )));
    }
    if is_gemm {
        coopmat_gemm(call, cm8_ok, pool, transient, mmv_memo)?;
    } else if let Some(kind) = nc {
        // Non-coopmat prefill GEMM tier (see the NON-COOPMAT doc above), reading the weight by
        // address.
        nc_prefill_gemm(
            be_, graph, kind, dt, w.addr, w_off, x, xb, y, dst, m, in_f, out_f, rec, pool,
            transient, memo_prev, mmv_memo,
        )?;
    } else if native_dense_supported(dt) {
        per_row_gemv(call, pool, mmv_memo)?;
    } else {
        // F16/F32 returned through `float_linear` above; nothing else has a Linear kernel.
        return Err(be(format!(
            "vulkan adapter: no Linear kernel reads a {dt:?} weight"
        )));
    }
    Ok(())
}

/// The fp32 K-quant GEMVs (`gemv.kq_warp`, then `gemv.kq_fma`) of a resident weight; `false`
/// records nothing.
fn kq_float_gemv(
    c: QuantCall<'_, '_>,
    pool: &mut ScratchPool,
    mmv_memo: &mut Option<(TensorId, usize, usize, &'static str)>,
) -> Result<bool> {
    let QuantCall {
        be_,
        graph,
        dt,
        w,
        w_off,
        x,
        xb,
        y,
        m,
        in_f,
        out_f,
        rec,
        memo_prev,
        ..
    } = c;
    if let Some(wb) = w.buffer {
        if let Some((mode, act)) = kq_warp_gemv(be_, graph, dt, m, in_f, out_f, w_off) {
            let decode = mode == KqFma::Decode;
            match act {
                crate::gemm::KqWarpAct::F32 if decode => {
                    rec.linear_kq_warp(dt, wb, w_off, xb, None, y, in_f, out_f);
                }
                crate::gemm::KqWarpAct::F32 => {
                    rec.linear_kq_warp_mrow(dt, wb, w_off, xb, y, m, in_f, out_f);
                }
                crate::gemm::KqWarpAct::ExpInt8 => {
                    let (tags, memo_tag) = if decode {
                        (Q8_TAGS_DECODE, "mmv")
                    } else {
                        (Q8_TAGS_VERIFY, "mmvr")
                    };
                    // Same x already quantized by the Linear before it? Reuse it (`mmv_memo`).
                    let q8 = quant_q8_pooled(
                        rec,
                        pool,
                        be_,
                        xb,
                        m,
                        in_f,
                        tags,
                        memo_prev == Some((*x, m, in_f, memo_tag)),
                    )?;
                    *mmv_memo = Some((*x, m, in_f, memo_tag));
                    if decode {
                        rec.linear_exp_kq_warp_i8(
                            dt,
                            wb,
                            w_off,
                            pool[&q8.qa].as_ref(),
                            pool[&q8.dact].as_ref(),
                            None,
                            y,
                            in_f,
                            out_f,
                        );
                    } else {
                        rec.linear_exp_kq_warp_mrow_i8(
                            dt,
                            wb,
                            w_off,
                            pool[&q8.qa].as_ref(),
                            pool[&q8.dact].as_ref(),
                            y,
                            m,
                            in_f,
                            out_f,
                        );
                    }
                }
            }
            return Ok(true);
        }
        match kq_fma_gemv(be_, graph, dt, m, in_f, out_f, w_off) {
            Some(KqFma::Decode) => {
                rec.linear_kq_fma(dt, wb, w_off, xb, None, y, in_f, out_f);
                return Ok(true);
            }
            Some(KqFma::Verify) => {
                rec.linear_kq_fma_mrow(dt, wb, w_off, xb, y, m, in_f, out_f);
                return Ok(true);
            }
            None => {}
        }
    }
    Ok(false)
}

/// The int8 `Q2_0` warp GEMVs, one row or the verify rows; `false` records nothing.
fn q2_warp_route(
    c: QuantCall<'_, '_>,
    pool: &mut ScratchPool,
    mmv_memo: &mut Option<(TensorId, usize, usize, &'static str)>,
) -> Result<bool> {
    let QuantCall {
        be_,
        graph,
        dt,
        w,
        w_off,
        x,
        xb,
        y,
        m,
        in_f,
        out_f,
        rec,
        memo_prev,
        ..
    } = c;
    match q2_warp_gemv(be_, graph, dt, m, in_f, out_f, w_off) {
        Some(Q2Warp::Decode(mode)) => {
            let nblk = in_f / 32;
            let qa = pooled(pool, be_, "mmv_qa", in_f)?;
            let dact = pooled(pool, be_, "mmv_dact", nblk * 2)?;
            let sact = pooled(pool, be_, "mmv_sact", nblk * 2)?;
            if memo_prev != Some((*x, 1, in_f, "mmv")) {
                rec.quant_q8(
                    xb,
                    pool[&qa].as_ref(),
                    pool[&dact].as_ref(),
                    pool[&sact].as_ref(),
                    1,
                    in_f,
                );
            }
            *mmv_memo = Some((*x, 1, in_f, "mmv"));
            rec.linear_mmv_q2_warp_mode_at(
                dt,
                w.addr,
                w_off,
                pool[&qa].as_ref(),
                pool[&dact].as_ref(),
                None,
                y,
                in_f,
                out_f,
                mode,
            );
            return Ok(true);
        }
        Some(Q2Warp::Verify(mode)) => {
            let nblk = in_f / 32;
            let qa = pooled(pool, be_, "mmvr_qa", m * in_f)?;
            let dact = pooled(pool, be_, "mmvr_dact", m * nblk * 2)?;
            let sact = pooled(pool, be_, "mmvr_sact", m * nblk * 2)?;
            if memo_prev != Some((*x, m, in_f, "mmvr")) {
                rec.quant_q8(
                    xb,
                    pool[&qa].as_ref(),
                    pool[&dact].as_ref(),
                    pool[&sact].as_ref(),
                    m,
                    in_f,
                );
            }
            *mmv_memo = Some((*x, m, in_f, "mmvr"));
            rec.linear_mmv_q2_warp_mrow_mode_at(
                dt,
                w.addr,
                w_off,
                pool[&qa].as_ref(),
                pool[&dact].as_ref(),
                y,
                m,
                in_f,
                out_f,
                mode,
            );
            return Ok(true);
        }
        None => {}
    }
    Ok(false)
}

/// The multi-row GEMVs: the band arm `mrow_tier` picks, or past the bands the chunked int8 one;
/// `false` records nothing.
fn mrow_route(
    c: QuantCall<'_, '_>,
    mrow_tier: NcTier<'_>,
    pool: &mut ScratchPool,
    mmv_memo: &mut Option<(TensorId, usize, usize, &'static str)>,
) -> Result<bool> {
    let QuantCall {
        be_,
        graph,
        dt,
        w,
        w_off,
        x,
        xb,
        y,
        m,
        in_f,
        out_f,
        rec,
        memo_prev,
        ..
    } = c;
    if let Some(arm) = mrow_arm(mrow_tier, graph, dt, m, in_f, out_f) {
        // Int8 dp4a multi-row GEMV: quantize the m activation rows once (`quant_q8`), then
        // integer-dot the raw weight blocks against ALL rows — the dequant mrow's
        // per-sub-block scalar byte-extract dequant is the m-batch GEMV cost on ALU-bound
        // shapes (E2B pp4@d4096: GEMV class 21.0 → 17.0us/op, pp4 366 → 383 t/s). Dtype
        // eligibility is `mrow_int8_dtype_ok(tuning, dt, graph.mtp_verify)`: an MTP-verify
        // batch (`Graph::mtp_verify`) is gated to the SAME dtype set as the m=1 decode
        // tier (`mmv_mw.decode_int8`) — int8 in both streams or in neither, never
        // split (that split IS the Q5_K token-divergence bug; `mmv_mrow_symmetric_q2k_q3k`
        // proves the two kernels agree once both are on). Ordinary prefill instead reads
        // `mmv_mrow.prefill_int8` (default `mrow_int8_prefill_dtypes`: every measured win),
        // independent of the decode set.
        // Gates (tunable via `mmv_mrow.min_m`, `mmv_mrow.min_elems`, `mmv_mrow.max_out_f`,
        // `mmv_mrow.wide_out_f_max`, `mmv_mrow.m16_wide_out_f_max`):
        //  • m >= mmv_mrow.min_m (default 2): admits every multi-row shape including m=2.
        //  • weight >= mmv_mrow.min_elems (default 0): no element-count floor by default.
        //  • out_f < mmv_mrow.max_out_f (default 65536): keeps vocab-sized lm_head projections
        //    off the int8 multi-row GEMV by default.
        //  • out_f <= mmv_mrow.wide_out_f_max (default 65536) for m = 5..=8, and
        //    out_f <= mmv_mrow.m16_wide_out_f_max (default 65536) for m = 9..=16: controls whether
        //    wide projections (such as fused gate+up) stay on multi-row GEMV or move to tiled GEMM.
        // Same INFR_NO_MMV escape as the m=1 mmv (A/B).
        if arm == MrowArm::Int8 {
            let nblk = in_f / 32;
            let qa = pooled(pool, be_, "mmvr_qa", m * in_f)?;
            let dact = pooled(pool, be_, "mmvr_dact", m * nblk * 2)?;
            let sact = pooled(pool, be_, "mmvr_sact", m * nblk * 2)?;
            // Same x already quantized by the immediately-preceding Linear(s)? Reuse it
            // (see `mmv_memo`'s doc — the take()/restore protocol guarantees nothing
            // rewrote x or the pooled qa in between).
            if memo_prev != Some((*x, m, in_f, "mmvr")) {
                rec.quant_q8(
                    xb,
                    pool[&qa].as_ref(),
                    pool[&dact].as_ref(),
                    pool[&sact].as_ref(),
                    m,
                    in_f,
                );
            }
            *mmv_memo = Some((*x, m, in_f, "mmvr"));
            rec.linear_mmv_mrow_at(
                dt,
                w.addr,
                w_off,
                pool[&qa].as_ref(),
                pool[&dact].as_ref(),
                pool[&sact].as_ref(),
                None,
                y,
                m,
                in_f,
                out_f,
            );
            return Ok(true);
        }
        rec.linear_native_mrow_at(dt, w.addr, w_off, xb, y, m, in_f, out_f);
        return Ok(true);
    }
    // Past the bands, on a shape the tiled tier cannot take: the same int8 kernel and activation
    // prepass over the rows in chunks (`untiled_int8_chunk`), not the per-row f32 GEMV, so a phase
    // without a cooperative matrix tier does not mix data types.
    if let Some(chunk) = untiled_int8_chunk(mrow_tier, graph, dt, m, in_f, out_f) {
        let nblk = in_f / 32;
        let qa = pooled(pool, be_, "mmvr_qa", m * in_f)?;
        let dact = pooled(pool, be_, "mmvr_dact", m * nblk * 2)?;
        let sact = pooled(pool, be_, "mmvr_sact", m * nblk * 2)?;
        if memo_prev != Some((*x, m, in_f, "mmvr")) {
            rec.quant_q8(
                xb,
                pool[&qa].as_ref(),
                pool[&dact].as_ref(),
                pool[&sact].as_ref(),
                m,
                in_f,
            );
        }
        *mmv_memo = Some((*x, m, in_f, "mmvr"));
        rec.linear_mmv_mrow_chunked_at(
            dt,
            w.addr,
            w_off,
            pool[&qa].as_ref(),
            pool[&dact].as_ref(),
            pool[&sact].as_ref(),
            y,
            m,
            chunk,
            in_f,
            out_f,
        );
        return Ok(true);
    }
    Ok(false)
}

/// The coopmat tiled prefill GEMM tier: which kernel, in the order its conditions are tried,
/// recorded into a padded destination (`with_padded_dst`).
fn coopmat_gemm(
    c: QuantCall<'_, '_>,
    cm8_ok: bool,
    pool: &mut ScratchPool,
    transient: &mut Vec<Box<dyn Buffer>>,
    mmv_memo: &mut Option<(TensorId, usize, usize, &'static str)>,
) -> Result<()> {
    let QuantCall {
        be_,
        graph,
        dt,
        w,
        w_off,
        xb,
        y,
        dst,
        m,
        in_f,
        out_f,
        rec,
        ..
    } = c;
    // GEMM writes ceil(m/64)*64 rows; `with_padded_dst` writes an Internal (row-padded)
    // `dst` direct and a non-Internal dst (the lm_head `logits` Output) via a padded
    // temp + copy of the m real rows. Same dance as the nc tier.
    with_padded_dst(be_, graph, rec, dst, y, m, out_f, transient, |out| {
        // Q4_K: the 8-warp warptile coopmat GEMM (native_gemm_warp, in-shader dequant)
        // beats mmq dp4a at prefill shapes (161 vs 417µs on [512,1024]×[1024,6144] — the
        // wide tile amortizes staging; RADV can't use int8 WMMA). mmq stays for shapes NO
        // warp tile can cover — n%128≠0 (the NARROW_N tile covers n%128; gemma3-1b's
        // ne=1152 projections sat on scalar mmq at ~10 TF under the old n%256 gate).
        // `gemm.mmq` off also skips mmq for A/B.
        let warp_ok = out_f.is_multiple_of(128)
            && crate::gemm::native_gemm_warp_kernel_name(dt).is_some()
            && be_.cfg().kernels.vulkan.gemm_warp;
        // int8 cooperative-matrix (WMMA) prefill GEMM — MEASUREMENT path, Q8_0 only
        // (crates/infr-vulkan/shaders/native_gemm_i8cm_q8_0.comp). `caps.i8_coopmat` is
        // hardware detection only (see its doc); this dispatch ALSO requires
        // `gemm.i8_coopmat_q8` (default off) because int8 coopmat hung the GPU on an older Mesa
        // despite enumerating fine there too (commit ad82a77) — the toggle keeps that
        // regression class opt-in until a Mesa-version-gated default is warranted. Default
        // behavior (unset) is completely unaffected: this is a new, additive branch ahead of
        // the existing Q4_K-mmq / warp-coopmat / off-tier arms below, which are untouched.
        // fp8 (E4M3) cooperative-matrix (WMMA) prefill GEMM — Q8_0 only
        // (crates/infr-vulkan/shaders/native_gemm_f8cm_q8_0.comp). `caps.f8_coopmat` is
        // hardware enumeration only (RDNA4/Navi44 confirmed, see `coopmat_f8` in
        // init/capabilities.rs); this dispatch ALSO requires `gemm_f8cm.enabled = true`
        // (default off) because — unlike `i8cm_ok` below — this kernel hasn't been run/measured
        // on real fp8-coopmat hardware at all yet (this dev box has none), so the opt-in stays
        // until an RDNA4 pass validates correctness. Checked AHEAD of `i8cm_ok`: both are
        // Q8_0-only measurement tiers, so when a caller opts into fp8 it takes priority.
        // Default behavior (unset) is completely unaffected — new, additive branch ahead of the
        // i8cm / Q4_K-mmq / warp-coopmat / off-tier arms below, which are untouched.
        //
        // Shape gate mirrors `warp_ok`'s f16 warptile pick: WIDE (BN=256, BK=32) needs
        // out_f%256==0 && in_f%32==0; NARROW_N (BN=128, BK=64) needs out_f%128==0 &&
        // in_f%64==0 for shapes the wide tile can't cover (n%128 not n%256 — see
        // native_gemm_f8cm_q8_0.comp's -DNARROW_N). Neither divides (e.g. out_f%128!=0, or
        // out_f%128==0 with in_f%64!=0 so narrow's BK=64 can't stage either) -> f8cm_ok is
        // false and the shape falls through to i8cm/mmq/native below, unaffected.
        let f8_wide = out_f.is_multiple_of(256) && in_f.is_multiple_of(32);
        let f8_narrow = !f8_wide && out_f.is_multiple_of(128) && in_f.is_multiple_of(64);
        let f8cm_ok = matches!(dt, infr_core::DType::Q8_0)
            && be_.caps().f8_coopmat()
            && (f8_wide || f8_narrow)
            && be_.tuning().gemm_f8cm_enabled;
        // `i8_coopmat_ready` is `caps.i8_coopmat()` AND the `gemm.i8_coopmat_q8` opt-in AND the
        // accumulator-layout known-answer probe at init having recognised this driver's layout
        // (see `VulkanBackend::verify_i8_coopmat_layout`): the kernel's in-fragment descale
        // reads accumulator elements at a mapping that is fixed per implementation, so
        // enumeration alone does not make it safe to dispatch, and the recognised layout picks
        // the build the recorder dispatches.
        let i8cm_ok = matches!(dt, infr_core::DType::Q8_0) && be_.i8_coopmat_ready();
        // NATIVE bf16 cooperative-matrix (WMMA) prefill GEMM — the `-DBF16CM` build of the
        // SAME production kernel (crates/infr-vulkan/shaders/native_gemm_warp.comp) that
        // `native_gemm_warp_bf16` (the f16-operand path below) already uses; only the
        // coopmat A/B operand type differs, so it should match that kernel's speed while
        // keeping bf16's full exponent range. `caps.bf16_coopmat` is hardware enumeration only
        // (RDNA4/Navi44 confirmed, see `coopmat_bf16` in init/capabilities.rs); this dispatch
        // ALSO requires `gemm_bf16cm.enabled = true` (default off) because this variant hasn't
        // been run/measured on real bf16-coopmat hardware at all yet (this dev box has none),
        // so the opt-in stays until an RDNA4 pass validates correctness. Default behavior
        // (unset) is completely unaffected: Bf16 keeps routing through the existing
        // `native_dense_supported` arm below (`native_gemm_warp_bf16`, the f16-operand path),
        // byte-identical to before this branch existed. Shape gate mirrors
        // `f8_wide`/`f8_narrow`: WIDE (BN=256, BK=32) needs out_f%256==0 && in_f%32==0;
        // NARROW_N (BN=128, BK=64) needs out_f%128==0 && in_f%64==0.
        let bf16cm_wide = out_f.is_multiple_of(256) && in_f.is_multiple_of(32);
        let bf16cm_narrow = !bf16cm_wide && out_f.is_multiple_of(128) && in_f.is_multiple_of(64);
        let bf16cm_ok = matches!(dt, infr_core::DType::Bf16)
            && be_.caps().bf16_coopmat()
            && (bf16cm_wide || bf16cm_narrow)
            && be_.tuning().gemm_bf16cm_enabled;
        let i8cm_kq_tile = if be_.i8cm_kq_ready() {
            i8cm_kq_choice(
                dt,
                m,
                in_f,
                out_f,
                w_off,
                be_.caps().compute_units,
                be_.tuning().i8cm_kq_l_fill_per_cu,
            )
        } else {
            None
        };
        // The tiers below that bind the weight buffer run only on a resident weight.
        let bound = |ok: bool| w.buffer.filter(|_| ok);
        if let Some(wb) = bound(cm8_ok) {
            // 8x8x16 `_cm8` warptile (see the `cm8_ok` doc above). First in the chain:
            // when it's true, `caps.f16_coopmat()` is false (the shapes are mutually
            // exclusive), so every 16x16x16 branch below would mis-dispatch — none of
            // their SPIR-V exists at the device's fragment shape.
            rec.matmul_native_cm8(dt, xb, wb, w_off, out, m, in_f, out_f);
        } else if let Some(wb) = bound(f8cm_ok) {
            f8cm_q8_gemm(c, wb, out, pool)?;
        } else if let Some(wb) = bound(i8cm_ok) {
            i8cm_q8_gemm(c, wb, out, pool)?;
        } else if let Some(wb) = bound(bf16cm_ok) {
            rec.matmul_bf16cm(xb, wb, w_off, out, m, in_f, out_f);
        } else if let Some(tile) = i8cm_kq_tile {
            i8cm_kq_gemm(c, tile, out, pool, mmv_memo)?;
        } else if matches!(dt, infr_core::DType::Q4K)
            && !warp_ok
            && be_.caps().i8_dot
            && be_.tuning().gemm_mmq
        {
            mmq_q4k_gemm(c, out, pool)?;
        } else {
            // A_GLOBAL f16-A cast / narrow-n split-K / direct tile (`native_warp_gemm`),
            // reading the weight by address. Occupancy note: dropping the As stage shrinks
            // LDS to Bs-only → ~1.5x on the 8B prefill shapes (o proj 29→44 TF). Pool pad
            // rows may hold stale garbage; GEMM rows are independent, and dst pad rows are
            // never read.
            native_warp_gemm(be_, dt, w.addr, w_off, xb, out, m, in_f, out_f, rec, pool)?;
        }
        Ok(())
    })
}

/// `quant_linear`'s fp8 (E4M3) cooperative-matrix `Q8_0` GEMM.
fn f8cm_q8_gemm(
    c: QuantCall<'_, '_>,
    wb: &dyn Buffer,
    out: &dyn Buffer,
    pool: &mut ScratchPool,
) -> Result<()> {
    let QuantCall {
        be_,
        w_off,
        xb,
        m,
        in_f,
        out_f,
        rec,
        ..
    } = c;
    // E4M3's range is tiny (max normal 448) — unscaled f32 activations overflow to
    // inf/NaN on cast, which is what produced garbage output on the first RDNA4
    // run. `quant_f8_row` pre-scales activations into E4M3's range (one amax/scale
    // per row) before the coopmat GEMM, which descales the output by that same
    // per-row scale in its epilogue. Q8_0 weights are unscaled (see
    // native_gemm_f8cm_q8_0.comp doc — their post-dequant magnitude is expected to
    // already fit E4M3).
    let qa = pooled(pool, be_, "f8cm_qa", m * in_f)?;
    let srow = pooled(pool, be_, "f8cm_srow", m * 4)?;
    rec.quant_f8_row(xb, pool[&qa].as_ref(), pool[&srow].as_ref(), m, in_f);
    // INFR_F8_PREPACK=1 (requires gemm_f8cm.enabled=true too, since it only takes
    // effect inside this arm): bakes the Q8_0 block scale into an E4M3 weight
    // buffer ONCE via `repack_q8_to_f8`, then the GEMM's Bs staging reads that
    // buffer DIRECTLY — no in-shader dqblk. Isolates whether removing the
    // dequant-ALU bottleneck (the SAME cost f16 pays; fp8-dqblk measured 0.73x
    // f16 on RDNA4) lets fp8's 2x WMMA rate win. The E4M3 buffer is pooled
    // per-shape scratch (like every other tier here) and re-repacked on EVERY
    // forward call — a real deployment would cache the repack at load time, not
    // redo it per Linear; this is a per-op profiling isolation path, not the
    // proposed production shape. Unset (default): unchanged dqblk path below,
    // byte-identical to before this branch existed.
    if be_.cfg().kernels.vulkan.f8_prepack {
        let f8_w8 = pooled(pool, be_, "f8_w8", out_f * in_f)?;
        rec.repack_q8_to_f8(wb, w_off, pool[&f8_w8].as_ref(), out_f, in_f);
        rec.matmul_f8cm_q8_0_prepacked(
            pool[&qa].as_ref(),
            pool[&srow].as_ref(),
            pool[&f8_w8].as_ref(),
            out,
            m,
            in_f,
            out_f,
        );
    } else {
        let use_cm2 = crate::gemm::f8cm_coopmat2_ok(be_.caps(), be_.tuning());
        rec.matmul_f8cm_q8_0(
            pool[&qa].as_ref(),
            pool[&srow].as_ref(),
            wb,
            w_off,
            out,
            m,
            in_f,
            out_f,
            use_cm2,
        );
    }
    Ok(())
}

/// `quant_linear`'s int8 cooperative-matrix `Q8_0` GEMM.
fn i8cm_q8_gemm(
    c: QuantCall<'_, '_>,
    wb: &dyn Buffer,
    out: &dyn Buffer,
    pool: &mut ScratchPool,
) -> Result<()> {
    let QuantCall {
        be_,
        w_off,
        xb,
        m,
        in_f,
        out_f,
        rec,
        ..
    } = c;
    // "Idea 2" measurement (INFR_I8_ROW_SCALE=1, requires the int8 coopmat opt-in too):
    // whole-row (block-invariant) activation scale instead of quant_q8's
    // per-32-block scale — see native_gemm_i8cm_q8_0.comp #ifdef ROW_SCALE /
    // quant_q8_row.comp. Separate pool tag (different buffer size/layout) and a
    // separate kernel pair, so this can be measured and reverted independently of
    // the i8cm baseline path above.
    if be_.cfg().kernels.vulkan.i8_row_scale {
        let qa = pooled(pool, be_, "i8cm_qa_row", m * in_f)?;
        let dact_row = pooled(pool, be_, "i8cm_dact_row", m * 2)?;
        rec.quant_q8_row(xb, pool[&qa].as_ref(), pool[&dact_row].as_ref(), m, in_f);
        rec.matmul_i8cm_q8_0_rowscale(
            pool[&qa].as_ref(),
            pool[&dact_row].as_ref(),
            wb,
            w_off,
            out,
            m,
            in_f,
            out_f,
        );
    } else {
        let nblk = in_f / 32;
        let qa = pooled(pool, be_, "mmq_qa", m * in_f)?;
        let dact = pooled(pool, be_, "mmq_dact", m * nblk * 2)?;
        let sact = pooled(pool, be_, "mmq_sact", m * nblk * 2)?;
        rec.quant_q8(
            xb,
            pool[&qa].as_ref(),
            pool[&dact].as_ref(),
            pool[&sact].as_ref(),
            m,
            in_f,
        );
        rec.matmul_i8cm_q8_0(
            pool[&qa].as_ref(),
            pool[&dact].as_ref(),
            wb,
            w_off,
            out,
            m,
            in_f,
            out_f,
        );
    }
    Ok(())
}

/// `quant_linear`'s int8 cooperative-matrix K-quant GEMM.
fn i8cm_kq_gemm(
    c: QuantCall<'_, '_>,
    tile: crate::gemm::I8cmTile,
    out: &dyn Buffer,
    pool: &mut ScratchPool,
    mmv_memo: &mut Option<(TensorId, usize, usize, &'static str)>,
) -> Result<()> {
    let QuantCall {
        be_,
        dt,
        w,
        w_off,
        x,
        xb,
        m,
        in_f,
        out_f,
        rec,
        memo_prev,
        ..
    } = c;
    // int8 cooperative-matrix K-quant GEMM (see `i8cm_kq_choice`): quantize
    // the activations to int8 per 32-block once, then integer WMMA on the
    // raw weight blocks.
    let nblk = in_f / 32;
    let qa = pooled(pool, be_, "mmq_qa", m * in_f)?;
    let dact = pooled(pool, be_, "mmq_dact", m * nblk * 2)?;
    let sact = pooled(pool, be_, "mmq_sact", m * nblk * 2)?;
    if memo_prev != Some((*x, m, in_f, "mmq")) {
        be_.note_i8cm_kq(crate::I8cmKqEvent::QuantPass);
        rec.quant_q8(
            xb,
            pool[&qa].as_ref(),
            pool[&dact].as_ref(),
            pool[&sact].as_ref(),
            m,
            in_f,
        );
    }
    *mmv_memo = Some((*x, m, in_f, "mmq"));
    rec.matmul_i8cm_kq(
        dt,
        tile,
        pool[&qa].as_ref(),
        pool[&dact].as_ref(),
        pool[&sact].as_ref(),
        w.addr,
        w_off,
        out,
        m,
        in_f,
        out_f,
    );
    Ok(())
}

/// `quant_linear`'s dp4a mmq GEMM for a `Q4_K` shape no warp tile covers.
fn mmq_q4k_gemm(c: QuantCall<'_, '_>, out: &dyn Buffer, pool: &mut ScratchPool) -> Result<()> {
    let QuantCall {
        be_,
        dt,
        w,
        w_off,
        xb,
        m,
        in_f,
        out_f,
        rec,
        ..
    } = c;
    // mmq (dp4a int8): quantize activations once, integer matmul on raw blocks.
    // Scratch is pooled — every same-shape Linear in the graph reuses one set.
    // Sized to whole 64-row tiles: the mmq shaders stage every row of the last
    // tile, and only the `m` real rows are quantized.
    let nblk = in_f / 32;
    let mpad = m.div_ceil(64) * 64;
    let qa = pooled(pool, be_, "mmq_qa", mpad * in_f)?;
    let dact = pooled(pool, be_, "mmq_dact", mpad * nblk * 2)?;
    let sact = pooled(pool, be_, "mmq_sact", mpad * nblk * 2)?;
    rec.quant_q8(
        xb,
        pool[&qa].as_ref(),
        pool[&dact].as_ref(),
        pool[&sact].as_ref(),
        m,
        in_f,
    );
    // A streamed slot reads through the arena-addressed build of the same shader.
    match w.buffer {
        Some(wb) => rec.matmul_mmq_q4k(
            pool[&qa].as_ref(),
            pool[&dact].as_ref(),
            pool[&sact].as_ref(),
            wb,
            w_off,
            out,
            m,
            in_f,
            out_f,
        ),
        None => rec.matmul_mmq_at(
            dt,
            pool[&qa].as_ref(),
            pool[&dact].as_ref(),
            pool[&sact].as_ref(),
            w.addr,
            w_off,
            out,
            m,
            in_f,
            out_f,
        ),
    }
    Ok(())
}

/// The GEMV of a `Linear` no other route took: the int8 decode tiers of one row, else the
/// dequantising GEMV.
fn per_row_gemv(
    c: QuantCall<'_, '_>,
    pool: &mut ScratchPool,
    mmv_memo: &mut Option<(TensorId, usize, usize, &'static str)>,
) -> Result<()> {
    let QuantCall {
        be_,
        graph,
        dt,
        w,
        w_off,
        x,
        xb,
        y,
        m,
        in_f,
        out_f,
        rec,
        memo_prev,
        ..
    } = c;
    // Decode (m=1) on int-dot-capable K-quants → mmv (see the fused-add branch above).
    // The int8 decode GEMV goes first where `mmv_mw_choice` offers it; otherwise the
    // scalar GEMV (default) or the old mmv (INFR_MMV_DECODE=1).
    // A `>= 2^32`-element lm_head is chunk-covered on the native dequant GEMV
    // (`linear_native`, the `else` below) but NOT on this multi-warp int8 dp4a mmv
    // route — route a breaching weight to the chunked path rather than wrap its u32
    // index (issue #77). Which weights breach depends on the chunk caps
    // (`bda_chunk_caps`): at the default caps only lm_head/embed do, a lowered cap
    // can make any dense weight breach.
    let mw = m == 1
        && !crate::recorder::bda_weight_breaches(dt, in_f, out_f, &be_.cfg().kernels.vulkan)
        && !moe_decode_float(be_, graph)
        && mmv_mw_choice(
            be_.caps(),
            &be_.cfg().kernels.vulkan,
            be_.tuning(),
            dt,
            in_f,
            out_f,
            false,
        );
    if mw {
        // FUSE_QUANT opt-in (`mmv_mw.fuse_quant`): inline activation quantization, skip
        // the separate quant_q8 dispatch. Only some dtypes have that build.
        if be_.tuning().mmv_mw_fuse_quant
            && crate::recorder::mmv_mrow_fuseq_variant(
                &be_.cfg().kernels.vulkan,
                dt,
                in_f,
                false,
                crate::recorder::MmvO4::of(be_.tuning()),
            )
            .is_some()
        {
            rec.linear_mmv_mrow_fuseq_at(dt, w.addr, w_off, xb, None, y, 1, in_f, out_f);
            return Ok(());
        }
        let nblk = in_f / 32;
        let qa = pooled(pool, be_, "mmv_qa", in_f)?;
        let dact = pooled(pool, be_, "mmv_dact", nblk * 2)?;
        let sact = pooled(pool, be_, "mmv_sact", nblk * 2)?;
        if memo_prev != Some((*x, 1, in_f, "mmv")) {
            rec.quant_q8(
                xb,
                pool[&qa].as_ref(),
                pool[&dact].as_ref(),
                pool[&sact].as_ref(),
                1,
                in_f,
            );
        }
        *mmv_memo = Some((*x, 1, in_f, "mmv"));
        // Same kernel/reduction as the m>=3 verify tier, dispatched at rows=1 — see the
        // fused-add branch above and `mmv_mw_choice`'s doc.
        rec.linear_mmv_mrow_at(
            dt,
            w.addr,
            w_off,
            pool[&qa].as_ref(),
            pool[&dact].as_ref(),
            pool[&sact].as_ref(),
            None,
            y,
            1,
            in_f,
            out_f,
        );
    } else if m == 1
            && mmv_decode_enabled(&be_.cfg().kernels.vulkan)
            && be_.tuning().mmv_decode_enabled
            && be_.caps().i8_dot
            && in_f.is_multiple_of(32)
            && in_f * out_f >= MMV_MIN_ELEMS
            && crate::gemm::native_mmv_kernel_name(dt, false).is_some()
            // A `>= 2^32`-element lm_head is chunk-covered on the native dequant GEMV
            // (`linear_native`, below) but NOT on this int8 dp4a mmv tier — route a
            // breaching weight to the chunked path rather than wrap its u32 index (issue
            // #77). Which weights breach depends on the chunk caps (`bda_chunk_caps`): at the
            // default caps only lm_head/embed do, a lowered cap can make any dense weight breach.
            && !crate::recorder::bda_weight_breaches(dt, in_f, out_f, &be_.cfg().kernels.vulkan)
    {
        let nblk = in_f / 32;
        let qa = pooled(pool, be_, "mmv_qa", in_f)?;
        let dact = pooled(pool, be_, "mmv_dact", nblk * 2)?;
        let sact = pooled(pool, be_, "mmv_sact", nblk * 2)?;
        rec.quant_q8(
            xb,
            pool[&qa].as_ref(),
            pool[&dact].as_ref(),
            pool[&sact].as_ref(),
            1,
            in_f,
        );
        rec.linear_mmv_at(
            dt,
            w.addr,
            w_off,
            pool[&qa].as_ref(),
            pool[&dact].as_ref(),
            pool[&sact].as_ref(),
            y,
            in_f,
            out_f,
        );
    } else {
        rec.linear_native_routed_at(dt, w.addr, w_off, xb, y, m, in_f, out_f);
    }
    Ok(())
}
