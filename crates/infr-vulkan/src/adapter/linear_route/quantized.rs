//! `Op::Linear` on a native quantized weight.

use super::coopmat_gemm::{cm8_gemm_ok, coopmat_gemm};
use super::f32_prefill::mrow_tier_of;
use super::float_cm8::float_cm8_ok;
use super::mrow::{
    MrowArm, moe_verify_keep_float, mrow_arm, untiled_int8_chunk, untiled_int8_two_code,
};
use super::nc_gemm::{dp4a_kq_ok, nc_prefill_gemm};
use super::nc_tier::{NcGemm, NcTier, gemm_route_caps, nc_gemm_choice};
use super::q8::{
    Q8_LO_TAGS_MMQ, Q8_LO_TAGS_VERIFY, Q8_TAGS_DECODE, Q8_TAGS_MMQ, Q8_TAGS_VERIFY, Q8Act,
    alloc_q8_lo_pooled, alloc_q8_pooled, quant_q8_pooled,
};
use super::*;
use crate::recorder::MrowTie;

/// The int8 activation scratch layout an `Op::Linear` consumer expects from `mmv_memo`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::adapter) struct Q8Consumer {
    /// Pool tags `(qa, dact, sact)` for [`ScratchPool`] allocation.
    pub(in crate::adapter) tags: (&'static str, &'static str, &'static str),
    /// Optional two-code pool tags `(qlo, slo)` when the consumer runs `gemm.mmq_lo`.
    pub(in crate::adapter) lo_tags: Option<(&'static str, &'static str)>,
    /// [`MmvMemo::tag`] distinguishing disjoint pools and padded layouts.
    pub(in crate::adapter) memo_tag: &'static str,
    /// Row count allocated in the pool (`m` for unpadded consumers, `m.div_ceil(64) * 64` for
    /// 64-row-padded MMQ consumers).
    pub(in crate::adapter) alloc_rows: usize,
}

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

/// One [`quant_linear`] call. The route functions take it whole and each reads the parts it needs.
pub(super) type QuantCall<'a, 'r> = LinearCall<'a, 'r, QuantWeight<'a>>;

/// `Op::Linear` on a native quantised weight (`native_dense_supported`, plus any dtype the
/// non-coopmat fma tier reads), resident or streamed: the one routing both take, so a streamed
/// weight runs the kernel its resident twin would for the same shape, device and switches, and
/// only the weight's address differs. Not reached for F16/F32 (`float_linear`) or a fused
/// Linear+Add.
///
/// Where a streamed weight (`call.w.buffer` is `None`) cannot follow the resident route:
///  • the tiers whose kernel binds the weight buffer — every one of them opt-in: the `_cm8`
///    warptile, the fp8, bf16 and int8 Q8_0 coopmat GEMMs (the last has an arena-addressed build,
///    compiled for its parity test only) — are skipped, and the Linear takes the next tier down
///    (the non-coopmat tier where `_cm8` would run). The bf16 `_cm8` GEMM of `gemm.float_cm8`
///    reads by address and is not one of them;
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
pub(in crate::adapter) fn quant_linear(
    call: QuantCall<'_, '_>,
    pool: &mut ScratchPool,
    mmv_memo: &mut Option<MmvMemo>,
) -> Result<bool> {
    let QuantCall {
        be_,
        graph,
        dt,
        w,
        w_off,
        xb,
        y,
        m,
        in_f,
        out_f,
        rec,
        ..
    } = call;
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
    // build fall through to the GEMM; INFR_MROW=0 forces the old route (A/B).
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
    if kq_gemv_route(call, pool, mmv_memo)? {
        return Ok(false);
    }
    if q2_warp_route(call, pool, mmv_memo)? {
        return Ok(false);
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
        return Ok(false);
    }
    let gemm_ok = m > 1
        && !moe_verify_keep_float(be_.tuning(), graph, m)
        && out_f.is_multiple_of(64)
        && in_f.is_multiple_of(32);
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
    // true only when the device enumerates the 8x8x16 f16 shape AND a parameter with `_cm8`
    // builds is on — NEVER on RADV, which enumerates 16x16x16 and keeps the full tier below
    // untouched). `cm8_gemm_ok` therefore reads `gemm.cm8` too, the parameter of this tier.
    // `native_gemm_warp`'s `_cm8` builds are the only quantized GEMMs at this shape: one fixed
    // NARROW_N+BM32 tile (BN=128, BK=64 → n%128, k%64). Anything it can't cover (dtype
    // without a `_cm8` build, non-dividing shape, or coopmat disabled) keeps falling to
    // the nc_mmq/nc_fma tier — the Arc default this knob A/Bs against.
    // Its kernel binds the weight as a descriptor, so a streamed slot (no buffer) never takes it.
    let cm8_ok = cm8_gemm_ok(
        be_.caps(),
        be_.tuning(),
        &route_caps,
        dt,
        gemm_ok,
        w.buffer.is_some(),
        in_f,
        out_f,
    );
    // The BF16 half of `gemm.float_cm8`: any shape `mrow_route` left, resident or streamed (it
    // reads by address).
    let bf16_cm8_ok = float_cm8_ok(
        be_.caps(),
        &be_.cfg().kernels.vulkan,
        be_.tuning(),
        graph,
        route_caps.as_ref(),
        dt,
        (m, in_f, out_f),
    );
    let is_gemm = cm8_ok
        || bf16_cm8_ok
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
    // This tier remains the Arc DEFAULT; the opt-in `cm8_ok` and `bf16_cm8_ok` XMX tiers above
    // take only the Linears they cover, and only under `gemm.cm8` and `gemm.float_cm8`.
    // Three arms (`nc_gemm_choice`), same padded-dst convention as `is_gemm`:
    //  • `NcGemm::KqFma`: the tuning parameter `gemm.kq_fma` (off unless set; see its rule)
    //    and a weight it covers (`kq_fma_covers`, `native_gemm_kq_fma_block`'s formats) → the fp32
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
    // Exercisable on coopmat hardware via INFR_COOPMAT=0 (init/capabilities.rs's force-disable
    // test knob — drops the device feature itself, a faithful simulation). `gemm.mmq_fallback=false`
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
        return Ok(false);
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
        return coopmat_gemm(call, cm8_ok, bf16_cm8_ok, pool, mmv_memo);
    } else if let Some(kind) = nc {
        // Non-coopmat prefill GEMM tier (see the NON-COOPMAT doc above), reading the weight by
        // address.
        nc_prefill_gemm(call.with_weight(w.addr), kind, None, pool, mmv_memo)?;
    } else if native_dense_supported(dt) {
        per_row_gemv(call, pool, mmv_memo)?;
    } else {
        // F16/F32 returned through `float_linear` above; nothing else has a Linear kernel.
        return Err(be(format!(
            "vulkan adapter: no Linear kernel reads a {dt:?} weight"
        )));
    }
    Ok(false)
}

/// The K-quant GEMVs: `gemv.kq_warp`, on fp32 activations or, with `gemv.kq_warp_act = exp_int8`,
/// on int8 ones, then the fp32 `gemv.kq_fma`. `false` records nothing. Each reads the weight at
/// `QuantWeight::addr`, so a streamed one takes them too: skipping it would decode it on int8
/// while its resident twin runs fp32.
fn kq_gemv_route(
    c: QuantCall<'_, '_>,
    pool: &mut ScratchPool,
    mmv_memo: &mut Option<MmvMemo>,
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
    if let Some((mode, act)) = kq_warp_gemv(be_, graph, dt, m, in_f, out_f, w_off) {
        let decode = mode == KqFma::Decode;
        match act {
            crate::kernels::KqWarpAct::F32 if decode => {
                rec.linear_kq_warp_at(dt, w.addr, w_off, xb, None, y, in_f, out_f);
            }
            crate::kernels::KqWarpAct::F32 => {
                rec.linear_kq_warp_mrow_at(dt, w.addr, w_off, xb, y, m, in_f, out_f);
            }
            crate::kernels::KqWarpAct::ExpInt8 => {
                let (tags, memo_tag) = if decode {
                    (Q8_TAGS_DECODE, "mmv")
                } else {
                    (Q8_TAGS_VERIFY, "mmvr")
                };
                // Same x already quantized by the Linear before it? Reuse it (`mmv_memo`).
                let (q8, _) = quant_q8_pooled(
                    rec,
                    pool,
                    be_,
                    xb,
                    m,
                    in_f,
                    tags,
                    Some((memo_prev, *x, memo_tag)),
                )?;
                *mmv_memo = Some(MmvMemo::q8(*x, m, in_f, memo_tag, &q8));
                if decode {
                    rec.linear_exp_kq_warp_i8_at(
                        dt,
                        w.addr,
                        w_off,
                        pool[&q8.qa].as_ref(),
                        pool[&q8.dact].as_ref(),
                        None,
                        y,
                        in_f,
                        out_f,
                    );
                } else {
                    rec.linear_exp_kq_warp_mrow_i8_at(
                        dt,
                        w.addr,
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
            rec.linear_kq_fma_at(dt, w.addr, w_off, xb, None, y, in_f, out_f);
            return Ok(true);
        }
        Some(KqFma::Verify) => {
            rec.linear_kq_fma_mrow_at(dt, w.addr, w_off, xb, y, m, in_f, out_f);
            return Ok(true);
        }
        None => {}
    }
    Ok(false)
}

/// The int8 `Q2_0` warp GEMVs, one row or the verify rows; `false` records nothing.
fn q2_warp_route(
    c: QuantCall<'_, '_>,
    pool: &mut ScratchPool,
    mmv_memo: &mut Option<MmvMemo>,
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
            let (q8, _) = quant_q8_pooled(
                rec,
                pool,
                be_,
                xb,
                1,
                in_f,
                Q8_TAGS_DECODE,
                Some((memo_prev, *x, "mmv")),
            )?;
            *mmv_memo = Some(MmvMemo::q8(*x, 1, in_f, "mmv", &q8));
            rec.linear_mmv_q2_warp_mode_at(
                dt,
                w.addr,
                w_off,
                pool[&q8.qa].as_ref(),
                pool[&q8.dact].as_ref(),
                None,
                y,
                in_f,
                out_f,
                mode,
            );
            return Ok(true);
        }
        Some(Q2Warp::Verify(mode)) => {
            let (q8, _) = quant_q8_pooled(
                rec,
                pool,
                be_,
                xb,
                m,
                in_f,
                Q8_TAGS_VERIFY,
                Some((memo_prev, *x, "mmvr")),
            )?;
            *mmv_memo = Some(MmvMemo::q8(*x, m, in_f, "mmvr", &q8));
            rec.linear_mmv_q2_warp_mrow_mode_at(
                dt,
                w.addr,
                w_off,
                pool[&q8.qa].as_ref(),
                pool[&q8.dact].as_ref(),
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
    mmv_memo: &mut Option<MmvMemo>,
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
        // Same INFR_MMV=0 escape as the m=1 mmv (A/B).
        if arm == MrowArm::Int8 {
            // Same x already quantized by the immediately-preceding Linear(s)? Reuse it
            // (see `mmv_memo`'s doc — the take()/restore protocol guarantees nothing
            // rewrote x or the pooled qa in between).
            let (q8, _) = quant_q8_pooled(
                rec,
                pool,
                be_,
                xb,
                m,
                in_f,
                Q8_TAGS_VERIFY,
                Some((memo_prev, *x, "mmvr")),
            )?;
            *mmv_memo = Some(MmvMemo::q8(*x, m, in_f, "mmvr", &q8));
            rec.linear_mmv_mrow_rows_at(
                dt,
                w.addr,
                w_off,
                pool[&q8.qa].as_ref(),
                pool[&q8.dact].as_ref(),
                pool[&q8.sact].as_ref(),
                None,
                y,
                0,
                m,
                in_f,
                out_f,
                MrowTie::of(graph.mtp_verify),
            );
            return Ok(true);
        }
        rec.linear_native_mrow_at(dt, w.addr, w_off, xb, None, y, m, in_f, out_f);
        return Ok(true);
    }
    // Past the bands, on a shape the tiled tier cannot take: the same int8 kernel and activation
    // prepass over all the rows (`untiled_int8_chunk`), not the per-row f32 GEMV, so a phase
    // without a cooperative matrix tier does not mix data types.
    if let Some(chunk) = untiled_int8_chunk(mrow_tier, graph, dt, m, in_f, out_f) {
        if untiled_int8_two_code(be_.tuning(), dt) {
            let q8 = alloc_q8_pooled(pool, be_, m, in_f, Q8_TAGS_VERIFY)?;
            let (qlo, slo) = alloc_q8_lo_pooled(pool, be_, m, in_f, Q8_LO_TAGS_VERIFY)?;
            let memo = MmvMemo::mmq(
                *x,
                m,
                in_f,
                "mmvr_lo",
                q8.qa,
                q8.dact,
                q8.sact,
                Some((qlo, slo)),
            );
            let (dact, sact) = (pool[&q8.dact].as_ref(), pool[&q8.sact].as_ref());
            if !MmvMemo::can_reuse(memo_prev, memo) {
                rec.quant_q8_lo(
                    xb,
                    pool[&q8.qa].as_ref(),
                    dact,
                    sact,
                    pool[&qlo].as_ref(),
                    pool[&slo].as_ref(),
                    m,
                    in_f,
                );
            }
            *mmv_memo = Some(memo);
            rec.linear_mmv_mrow_row_tiles_at(
                dt,
                crate::recorder::RowTileCodes::Two {
                    qlo: pool[&qlo].as_ref(),
                },
                w.addr,
                w_off,
                pool[&q8.qa].as_ref(),
                dact,
                y,
                m,
                in_f,
                out_f,
            );
            return Ok(true);
        }
        let (q8, _) = quant_q8_pooled(
            rec,
            pool,
            be_,
            xb,
            m,
            in_f,
            Q8_TAGS_VERIFY,
            Some((memo_prev, *x, "mmvr")),
        )?;
        *mmv_memo = Some(MmvMemo::q8(*x, m, in_f, "mmvr", &q8));
        rec.linear_mmv_mrow_chunks_at(
            dt,
            w.addr,
            w_off,
            pool[&q8.qa].as_ref(),
            pool[&q8.dact].as_ref(),
            pool[&q8.sact].as_ref(),
            y,
            m,
            chunk,
            in_f,
            out_f,
            MrowTie::of(graph.mtp_verify),
        );
        return Ok(true);
    }
    Ok(false)
}

/// Pure version of [`decode_linear_uses_q8_memo`] taking explicit capabilities, config, and tuning.
#[expect(
    clippy::too_many_arguments,
    reason = "device/config/tuning inputs plus the op's shape and fusion flag"
)]
pub(in crate::adapter) fn decode_linear_uses_q8_memo_for(
    caps: &infr_core::backend::Capabilities,
    vk: &infr_core::config::VulkanCfg,
    tuning: &crate::tuning::Tuning,
    graph: &Graph,
    dt: infr_core::DType,
    in_f: usize,
    out_f: usize,
    w_off: usize,
    is_fused_add: bool,
) -> bool {
    if is_fused_add && w_off != 0 {
        return false;
    }
    if dt == infr_core::DType::Exl3
        || matches!(dt, infr_core::DType::F16 | infr_core::DType::F32)
        || !native_dense_supported(dt)
    {
        return false;
    }
    let breaches = crate::recorder::bda_weight_breaches(dt, in_f, out_f, vk);
    let moe_float = tuning.mmv_mw_moe_float && graph.has_routed_experts();
    let act = kq_warp_act_for(caps, vk, tuning, dt, moe_float);
    if let Some(mode) = kq_warp_choice(
        tuning.gemv_kq_warp,
        tuning.gemv_kq_warp_rows,
        act,
        dt,
        1,
        in_f,
        w_off,
        graph.mtp_verify,
        breaches,
    ) {
        return mode == KqFma::Decode && act == crate::kernels::KqWarpAct::ExpInt8;
    }
    if kq_fma_choice(
        tuning.gemv_kq_fma,
        dt,
        1,
        in_f,
        w_off,
        graph.mtp_verify,
        breaches,
    )
    .is_some()
    {
        return false;
    }
    if matches!(
        q2_warp_choice(
            caps,
            vk,
            tuning,
            dt,
            1,
            in_f,
            out_f,
            w_off,
            graph.mtp_verify,
            moe_float,
            breaches,
        ),
        Some(Q2Warp::Decode(_))
    ) {
        return true;
    }
    let mw = (is_fused_add || !breaches)
        && !moe_float
        && mmv_mw_choice(caps, tuning, dt, in_f, out_f, is_fused_add);
    if mw {
        return !(tuning.mmv_mw_fuse_quant
            && crate::recorder::mmv_mrow_fuseq_variant(
                dt,
                in_f,
                is_fused_add,
                crate::recorder::MmvO4::of(tuning),
            )
            .is_some());
    }
    is_fused_add && mmv_decode_admits(vk, caps, tuning, dt, in_f, out_f, true)
}

/// Whether an `Op::Linear` at decode (`m == 1`) with weight dtype `dt` (resident or fused-add
/// when `is_fused_add` is true) consumes the `Q8_TAGS_DECODE` (`"mmv"`) int8 activation memo
/// (`mmv_memo`).
pub(in crate::adapter) fn decode_linear_uses_q8_memo(
    be_: &VulkanBackend,
    graph: &Graph,
    dt: infr_core::DType,
    in_f: usize,
    out_f: usize,
    w_off: usize,
    is_fused_add: bool,
) -> bool {
    decode_linear_uses_q8_memo_for(
        be_.caps(),
        &be_.cfg().kernels.vulkan,
        be_.tuning(),
        graph,
        dt,
        in_f,
        out_f,
        w_off,
        is_fused_add,
    )
}

/// Pure prediction of the [`Q8Consumer`] scratch layout an `Op::Linear` consumes from `mmv_memo`,
/// or `None` when the route does not consume plain single-code `quant_q8` activations from
/// `mmv_memo` (for example float/F16/EXL3, fused-quant decode, `i8cm_q8` unmemoized, or two-code
/// `gemm.mmq_lo`).
#[expect(
    clippy::too_many_arguments,
    reason = "device/config/tuning inputs plus the op's shape, residency and fusion flags"
)]
pub(in crate::adapter) fn linear_q8_consumer_for(
    caps: &infr_core::backend::Capabilities,
    vk: &infr_core::config::VulkanCfg,
    tuning: &crate::tuning::Tuning,
    max_x: u32,
    i8_coopmat_ready: bool,
    i8cm_kq_ready: bool,
    graph: &Graph,
    dt: infr_core::DType,
    resident_buf: bool,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
    is_fused_add: bool,
) -> Option<Q8Consumer> {
    if m == 0
        || dt == infr_core::DType::Exl3
        || matches!(dt, infr_core::DType::F16 | infr_core::DType::F32)
        || !native_dense_supported(dt)
    {
        return None;
    }
    if m == 1 {
        // `w_off != 0` skips the fused residual epilogue in `lower::linear` and runs the unfused
        // pair, so the Linear consumes the memo as its unfused route does.
        let fused = is_fused_add && w_off == 0;
        return decode_linear_uses_q8_memo_for(
            caps, vk, tuning, graph, dt, in_f, out_f, w_off, fused,
        )
        .then_some(Q8Consumer {
            tags: Q8_TAGS_DECODE,
            lo_tags: None,
            memo_tag: "mmv",
            alloc_rows: 1,
        });
    }
    // Prefill (`m > 1`): a fused `Linear + Add` runs either the fused `_res` twin of the same
    // route (same int8 activation memo) or, where that route has no residual build (or `w_off`
    // is set), falls back to the unfused Linear + Add, which runs these same steps. So
    // `is_fused_add` does not change which memo the Linear consumes at `m > 1`.

    let breaches = crate::recorder::bda_weight_breaches(dt, in_f, out_f, vk);
    let moe_float = tuning.mmv_mw_moe_float && graph.has_routed_experts();

    // 1. K-quant GEMVs (`kq_gemv_route`).
    let kq_act = kq_warp_act_for(caps, vk, tuning, dt, moe_float);
    if let Some(mode) = kq_warp_choice(
        tuning.gemv_kq_warp,
        tuning.gemv_kq_warp_rows,
        kq_act,
        dt,
        m,
        in_f,
        w_off,
        graph.mtp_verify,
        breaches,
    ) {
        if kq_act == crate::kernels::KqWarpAct::ExpInt8 {
            return Some(if mode == KqFma::Decode {
                Q8Consumer {
                    tags: Q8_TAGS_DECODE,
                    lo_tags: None,
                    memo_tag: "mmv",
                    alloc_rows: 1,
                }
            } else {
                Q8Consumer {
                    tags: Q8_TAGS_VERIFY,
                    lo_tags: None,
                    memo_tag: "mmvr",
                    alloc_rows: m,
                }
            });
        }
        return None;
    }
    if kq_fma_choice(
        tuning.gemv_kq_fma,
        dt,
        m,
        in_f,
        w_off,
        graph.mtp_verify,
        breaches,
    )
    .is_some()
    {
        return None;
    }

    // 2. Q2 warp GEMVs (`q2_warp_route`).
    if let Some(q2) = q2_warp_choice(
        caps,
        vk,
        tuning,
        dt,
        m,
        in_f,
        out_f,
        w_off,
        graph.mtp_verify,
        moe_float,
        breaches,
    ) {
        return Some(match q2 {
            Q2Warp::Decode(_) => Q8Consumer {
                tags: Q8_TAGS_DECODE,
                lo_tags: None,
                memo_tag: "mmv",
                alloc_rows: 1,
            },
            Q2Warp::Verify(_) => Q8Consumer {
                tags: Q8_TAGS_VERIFY,
                lo_tags: None,
                memo_tag: "mmvr",
                alloc_rows: m,
            },
        });
    }

    // 3. Multi-row GEMVs (`mrow_route`).
    let route_caps = gemm_route_caps(
        caps,
        dt,
        tuning.gemm_float_coopmat,
        tuning.gemm_quant_coopmat,
        true,
    );
    let nc_tier = NcTier {
        caps: route_caps.as_ref().unwrap_or(caps),
        vk,
        tuning,
        max_x,
        demote_int8_mrow: false,
    };
    let mrow_tier = mrow_tier_of(nc_tier, graph, m);
    if let Some(arm) = mrow_arm(mrow_tier, graph, dt, m, in_f, out_f) {
        return (arm == MrowArm::Int8).then_some(Q8Consumer {
            tags: Q8_TAGS_VERIFY,
            lo_tags: None,
            memo_tag: "mmvr",
            alloc_rows: m,
        });
    }
    if untiled_int8_chunk(mrow_tier, graph, dt, m, in_f, out_f).is_some() {
        let lo = untiled_int8_two_code(tuning, dt);
        return Some(Q8Consumer {
            tags: Q8_TAGS_VERIFY,
            lo_tags: lo.then_some(Q8_LO_TAGS_VERIFY),
            memo_tag: if lo { "mmvr_lo" } else { "mmvr" },
            alloc_rows: m,
        });
    }

    // 4. Tiled prefill GEMM eligibility.
    let gemm_ok = m > 1
        && !moe_verify_keep_float(tuning, graph, m)
        && out_f.is_multiple_of(64)
        && in_f.is_multiple_of(32);
    let cm8_ok = cm8_gemm_ok(
        caps,
        tuning,
        &route_caps,
        dt,
        gemm_ok,
        resident_buf,
        in_f,
        out_f,
    );
    let bf16_cm8_ok = float_cm8_ok(
        caps,
        vk,
        tuning,
        graph,
        route_caps.as_ref(),
        dt,
        (m, in_f, out_f),
    );
    let is_gemm = cm8_ok
        || bf16_cm8_ok
        || (gemm_ok && route_caps.is_none() && caps.f16_coopmat() && native_dense_supported(dt));
    let nc = nc_gemm_choice(nc_tier, graph, dt, gemm_ok, m, in_f, out_f, w_off);
    if (is_gemm || nc.is_some()) && breaches {
        return None;
    }

    // 5. Coopmat tiled GEMM (`coopmat_gemm`).
    if is_gemm {
        if bf16_cm8_ok || (resident_buf && cm8_ok) {
            return None;
        }
        let f8_wide = out_f.is_multiple_of(256) && in_f.is_multiple_of(32);
        let f8_narrow = !f8_wide && out_f.is_multiple_of(128) && in_f.is_multiple_of(64);
        let f8cm_ok = matches!(dt, infr_core::DType::Q8_0)
            && caps.f8_coopmat()
            && (f8_wide || f8_narrow)
            && tuning.gemm_f8cm_enabled;
        if resident_buf && f8cm_ok {
            return None;
        }
        let i8cm_ok = matches!(dt, infr_core::DType::Q8_0)
            && tuning.int8_coopmat_allowed()
            && i8_coopmat_ready;
        if resident_buf && i8cm_ok {
            return None;
        }
        let bf16cm_wide = out_f.is_multiple_of(256) && in_f.is_multiple_of(32);
        let bf16cm_narrow = !bf16cm_wide && out_f.is_multiple_of(128) && in_f.is_multiple_of(64);
        let bf16cm_ok = matches!(dt, infr_core::DType::Bf16)
            && caps.bf16_coopmat()
            && (bf16cm_wide || bf16cm_narrow)
            && tuning.gemm_bf16cm_enabled;
        if resident_buf && bf16cm_ok {
            return None;
        }
        let i8cm_kq_tile = if tuning.int8_coopmat_allowed() && i8cm_kq_ready {
            i8cm_kq_choice(
                dt,
                m,
                in_f,
                out_f,
                w_off,
                caps.compute_units,
                tuning.i8cm_kq_l_fill_per_cu,
            )
        } else {
            None
        };
        if i8cm_kq_tile.is_some() {
            return Some(Q8Consumer {
                tags: Q8_TAGS_MMQ,
                lo_tags: None,
                memo_tag: "mmq",
                alloc_rows: m,
            });
        }
        let warp_ok = ((out_f.is_multiple_of(128)
            && crate::kernels::native_gemm_warp_kernel_name(dt).is_some())
            || (out_f.is_multiple_of(64)
                && crate::kernels::native_gemm_warp_n64_kernel_name(dt).is_some()))
            && tuning.gemm_warp_enabled;
        if matches!(dt, infr_core::DType::Q4K)
            && !warp_ok
            && tuning.int8_dot_active(caps)
            && tuning.gemm_mmq
        {
            return Some(Q8Consumer {
                tags: Q8_TAGS_MMQ,
                lo_tags: None,
                memo_tag: "mmq_nc",
                alloc_rows: m.div_ceil(64) * 64,
            });
        }
        return None;
    }

    // 6. Non-coopmat tiled GEMM (`nc_prefill_gemm`).
    if let Some(NcGemm::Mmq) = nc {
        let kq = dp4a_kq_ok(tuning, dt, m, in_f, out_f, w_off);
        let kq_lo = kq
            && crate::kernels::native_gemm_dp4a_kq_lo_spv(dt).is_some()
            && crate::kernels::dp4a_kq_lo_shared_bytes(dt) <= caps.max_shared_memory_bytes as usize;
        let mmq_lo =
            crate::kernels::native_gemm_mmq_lo_spv(dt, crate::kernels::LoForm::Split).is_some();
        let lo = tuning.gemm_mmq_lo(dt)
            && (kq_lo || mmq_lo || !infr_core::tensor::moe_mmq_needs_sact(dt));
        return Some(Q8Consumer {
            tags: Q8_TAGS_MMQ,
            lo_tags: lo.then_some(Q8_LO_TAGS_MMQ),
            memo_tag: if lo { "mmq_nc_lo" } else { "mmq_nc" },
            alloc_rows: m.div_ceil(64) * 64,
        });
    }

    None
}

/// Whether the op immediately following a producer op at `op_idx` is an `Op::Linear` that reads
/// `dst` (of shape `[rows, dim]`) via an `mmv_memo`-backed int8 activation path, and if so the
/// exact [`Q8Consumer`] scratch layout it expects.
#[expect(
    clippy::too_many_arguments,
    reason = "backend, bindings, graph, fusion map, and producer op identity/shape"
)]
pub(in crate::adapter) fn next_linear_q8_consumer(
    be_: &VulkanBackend,
    bindings: &Bindings,
    graph: &Graph,
    fused_add: &HashMap<usize, (TensorId, TensorId)>,
    op_idx: usize,
    dst: TensorId,
    rows: usize,
    dim: usize,
) -> Option<Q8Consumer> {
    next_linear_q8_consumer_at(be_, bindings, graph, fused_add, op_idx + 1, dst, rows, dim)
}

/// Like [`next_linear_q8_consumer`], but checks the consumer op at an explicit `next_idx` (used
/// when a fused producer absorbs the following op, e.g. `Add + RmsNorm` consuming at `op_idx + 2`).
#[expect(
    clippy::too_many_arguments,
    reason = "backend, bindings, graph, fusion map, and consumer op index/identity/shape"
)]
pub(in crate::adapter) fn next_linear_q8_consumer_at(
    be_: &VulkanBackend,
    bindings: &Bindings,
    graph: &Graph,
    fused_add: &HashMap<usize, (TensorId, TensorId)>,
    next_idx: usize,
    dst: TensorId,
    rows: usize,
    dim: usize,
) -> Option<Q8Consumer> {
    let Op::Linear {
        x,
        weight,
        m,
        in_f,
        out_f,
        w_off,
        ..
    } = graph.ops.get(next_idx)?
    else {
        return None;
    };
    if *x != dst || *m as usize != rows || *in_f as usize != dim {
        return None;
    }
    let is_fused_add = fused_add.contains_key(&next_idx);
    let streamed = be_.dense_paged()
        && bindings.get(*weight).is_some_and(|w| {
            let wid = crate::pager::buffer_identity(w);
            be_.dense_pager()
                .lock()
                .expect("dense pager poisoned")
                .as_ref()
                .is_some_and(|s| s.is_streamed(wid))
        });
    linear_q8_consumer_for(
        be_.caps(),
        &be_.cfg().kernels.vulkan,
        be_.tuning(),
        NcTier::of(be_).max_x,
        be_.i8_coopmat_ready(),
        be_.i8cm_kq_ready(),
        graph,
        graph.desc(*weight).dtype,
        !streamed,
        rows,
        dim,
        *out_f as usize,
        *w_off as usize,
        is_fused_add,
    )
}

/// The GEMV of a `Linear` no other route took: the int8 decode tiers of one row, else the
/// dequantising GEMV.
fn per_row_gemv(
    c: QuantCall<'_, '_>,
    pool: &mut ScratchPool,
    mmv_memo: &mut Option<MmvMemo>,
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
    // scalar GEMV (default) or the old mmv (`mmv_decode.enabled=true`).
    // A `>= 2^32`-element lm_head is chunk-covered on the native dequant GEMV
    // (`linear_native`, the `else` below) but NOT on this multi-warp int8 dp4a mmv
    // route — route a breaching weight to the chunked path rather than wrap its u32
    // index (issue #77). Which weights breach depends on the chunk caps
    // (`bda_chunk_caps`): at the default caps only lm_head/embed do, a lowered cap
    // can make any dense weight breach.
    let mw = m == 1
        && !crate::recorder::bda_weight_breaches(dt, in_f, out_f, &be_.cfg().kernels.vulkan)
        && !moe_decode_float(be_, graph)
        && mmv_mw_choice(be_.caps(), be_.tuning(), dt, in_f, out_f, false);
    if mw {
        // FUSE_QUANT opt-in (`mmv_mw.fuse_quant`): inline activation quantization, skip
        // the separate quant_q8 dispatch. Only some dtypes have that build.
        if be_.tuning().mmv_mw_fuse_quant
            && crate::recorder::mmv_mrow_fuseq_variant(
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
        let (q8, _) = quant_q8_pooled(
            rec,
            pool,
            be_,
            xb,
            1,
            in_f,
            Q8_TAGS_DECODE,
            Some((memo_prev, *x, "mmv")),
        )?;
        *mmv_memo = Some(MmvMemo::q8(*x, 1, in_f, "mmv", &q8));
        // Same kernel/reduction as the m>=3 verify tier, dispatched at rows=1 — see the
        // fused-add branch above and `mmv_mw_choice`'s doc.
        rec.linear_mmv_mrow_at(
            dt,
            w.addr,
            w_off,
            pool[&q8.qa].as_ref(),
            pool[&q8.dact].as_ref(),
            pool[&q8.sact].as_ref(),
            None,
            y,
            1,
            in_f,
            out_f,
        );
    } else if m == 1
            && mmv_decode_admits(
                &be_.cfg().kernels.vulkan,
                be_.caps(),
                be_.tuning(),
                dt,
                in_f,
                out_f,
                false,
            )
            // A `>= 2^32`-element lm_head is chunk-covered on the native dequant GEMV
            // (`linear_native`, below) but NOT on this int8 dp4a mmv tier — route a
            // breaching weight to the chunked path rather than wrap its u32 index (issue
            // #77). Which weights breach depends on the chunk caps (`bda_chunk_caps`): at the
            // default caps only lm_head/embed do, a lowered cap can make any dense weight breach.
            && !crate::recorder::bda_weight_breaches(dt, in_f, out_f, &be_.cfg().kernels.vulkan)
    {
        let (Q8Act { qa, dact, sact }, _) =
            quant_q8_pooled(rec, pool, be_, xb, 1, in_f, Q8_TAGS_DECODE, None)?;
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
