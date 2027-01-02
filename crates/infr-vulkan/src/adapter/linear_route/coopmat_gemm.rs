//! The quantized `Linear`'s coopmat tiled prefill GEMM tier: which kernel, and its recording.

use super::q8::{Q8_TAGS_MMQ, Q8Act, quant_q8_pooled};
use super::quantized::QuantCall;
use super::tiled::{padded_dst_direct, with_padded_dst};
use super::*;

/// Whether `a` and `b` touch any overlapping byte range of the same underlying `VkBuffer`.
fn buffers_overlap(a: &dyn Buffer, b: &dyn Buffer) -> bool {
    let (Some(a), Some(b)) = (
        a.as_any().downcast_ref::<crate::buffer::VkBuffer>(),
        b.as_any().downcast_ref::<crate::buffer::VkBuffer>(),
    ) else {
        // Unknown buffer types may alias; assume they do.
        return true;
    };
    if a.buffer != b.buffer {
        return false;
    }
    let (a_start, a_end) = (a.sub_offset, a.sub_offset.saturating_add(a.size));
    let (b_start, b_end) = (b.sub_offset, b.sub_offset.saturating_add(b.size));
    a_start < b_end && b_start < a_end
}

/// Whether the 8x8x16 `_cm8` cooperative-matrix prefill tile (Intel Arc/Xe2 XMX) takes this
/// `Op::Linear`. Requires a resident weight buffer (`resident_buf`), `gemm.cm8`, which device init
/// turned off where it cannot engage, and `caps.f16_coopmat_8x8()`. The tile in `caps` is not
/// enough: another parameter with `_cm8` builds may have picked it. Also requires
/// `route_caps.is_none()` (respecting `gemm.float_coopmat` / `gemm.quant_coopmat` /
/// `exl3_prefill_coopmat`), shape alignment (`out_f % 128 == 0 && in_f % 64 == 0`), and a compiled
/// `_cm8` SPIR-V for `dt`.
#[expect(
    clippy::too_many_arguments,
    reason = "each is one input of the shared predicate"
)]
pub(in crate::adapter) fn cm8_gemm_ok(
    caps: &infr_core::backend::Capabilities,
    tuning: &crate::tuning::Tuning,
    route_caps: &Option<infr_core::backend::Capabilities>,
    dt: infr_core::DType,
    gemm_ok: bool,
    resident_buf: bool,
    in_f: usize,
    out_f: usize,
) -> bool {
    gemm_ok
        && resident_buf
        && route_caps.is_none()
        && tuning.gemm_cm8
        && caps.f16_coopmat_8x8()
        && out_f.is_multiple_of(128)
        && in_f.is_multiple_of(64)
        && crate::kernels::native_gemm_warp_cm8_build_spv(dt).is_some()
}

/// The coopmat GEMM tier's shared eligibility predicates and tile picks, evaluated once by both
/// the unfused [`coopmat_gemm`] and fused [`coopmat_gemm_fused`] entry points.
struct GemmEligibility {
    warp_ok: bool,
    f8cm_ok: bool,
    i8cm_ok: bool,
    bf16cm_ok: bool,
    i8cm_kq_tile: Option<crate::kernels::I8cmTile>,
}

fn gemm_eligibility(c: &QuantCall<'_, '_>) -> GemmEligibility {
    let be_ = c.be_;
    let dt = c.dt;
    let w_off = c.w_off;
    let m = c.m;
    let in_f = c.in_f;
    let out_f = c.out_f;
    let warp_n128 = out_f.is_multiple_of(128)
        && (crate::kernels::native_gemm_warp_kernel_name(dt).is_some()
            || (crate::kernels::native_gemm_warp_on(be_.tuning(), dt)
                && crate::kernels::native_gemm_warp_ag_kernel_name(dt).is_some()));
    let warp_n64 = out_f.is_multiple_of(64)
        && (crate::kernels::native_gemm_warp_n64_kernel_name(dt).is_some()
            || (crate::kernels::native_gemm_warp_on(be_.tuning(), dt)
                && crate::kernels::native_gemm_warp_n64_ag_kernel_name(dt).is_some()));
    let warp_ok = (warp_n128 || warp_n64) && be_.tuning().gemm_warp_enabled;
    let f8_wide = out_f.is_multiple_of(256) && in_f.is_multiple_of(32);
    let f8_narrow = !f8_wide && out_f.is_multiple_of(128) && in_f.is_multiple_of(64);
    let f8cm_ok = matches!(dt, infr_core::DType::Q8_0)
        && be_.caps().f8_coopmat()
        && (f8_wide || f8_narrow)
        && be_.tuning().gemm_f8cm_enabled;
    let i8cm_ok = matches!(dt, infr_core::DType::Q8_0) && be_.i8_coopmat_ready();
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
    GemmEligibility {
        warp_ok,
        f8cm_ok,
        i8cm_ok,
        bf16cm_ok,
        i8cm_kq_tile,
    }
}

/// The coopmat tiled prefill GEMM tier: which kernel, in the order its conditions are tried,
/// recorded into a padded destination (`with_padded_dst`).
pub(super) fn coopmat_gemm(
    c: QuantCall<'_, '_>,
    cm8_ok: bool,
    bf16_cm8_ok: bool,
    pool: &mut ScratchPool,
    mmv_memo: &mut Option<MmvMemo>,
) -> Result<bool> {
    coopmat_gemm_inner(c, cm8_ok, bf16_cm8_ok, None, pool, mmv_memo)
}

/// Fused `Linear+Add` coopmat prefill GEMM: the selected coopmat route with its `-DUSE_RES`
/// residual epilogue. `false` when the selected route has no residual build (the f8/int8-Q8_0/
/// bf16 coopmat tiles, the Q4_K dp4a mmq fallback, or split-K), leaving the caller to record the
/// pair unfused.
pub(in crate::adapter) fn coopmat_gemm_fused(
    c: QuantCall<'_, '_>,
    cm8_ok: bool,
    residual: &dyn Buffer,
    pool: &mut ScratchPool,
    mmv_memo: &mut Option<MmvMemo>,
) -> Result<bool> {
    let QuantCall {
        be_,
        dt,
        graph,
        dst,
        y,
        xb,
        w,
        m,
        in_f,
        out_f,
        ..
    } = c;
    let el = gemm_eligibility(&c);
    // A direct `out` (an Internal `dst` written in place) must not alias a buffer the fused
    // epilogue reads before writing, or the GEMM overwrites its own operands.
    let out_is_direct = padded_dst_direct(graph, dst, m, out_f);
    let out_overlaps = |other: &dyn Buffer| out_is_direct && buffers_overlap(y, other);
    if w.buffer.is_some() {
        if cm8_ok {
            if out_overlaps(residual) || out_overlaps(xb) {
                return Ok(false);
            }
            return coopmat_gemm_inner(c, cm8_ok, false, Some(residual), pool, mmv_memo)
                .map(|_| true);
        }
        if el.f8cm_ok || el.i8cm_ok || el.bf16cm_ok {
            return Ok(false);
        }
    }
    if el.i8cm_kq_tile.is_none() {
        // i8cm_kq skips the out_overlaps guard: accumulators stay in registers until the epilogue
        // reads res[off] before writing c[off], and xb is pre-quantized into pool buffers. Those do
        // not overlap `y` because the arena keeps them apart (`collect_extra_scratch_with`).
        if matches!(dt, infr_core::DType::Q4K)
            && !el.warp_ok
            && be_.tuning().int8_dot_active(be_.caps())
            && be_.tuning().gemm_mmq
        {
            return Ok(false);
        }
        let splits = be_.split_k_splits(m, in_f, out_f);
        let split_tile = crate::kernels::native_gemm_warp_sk_kernel_name(dt).or_else(|| {
            (crate::kernels::native_gemm_warp_on(be_.tuning(), dt)
                && crate::kernels::native_gemm_warp_ag_on(be_.tuning(), dt))
            .then(|| crate::kernels::native_gemm_warp_sk_ag_kernel_name(dt))
            .flatten()
        });
        if splits > 1
            && out_f.is_multiple_of(128)
            && in_f.is_multiple_of(64)
            && split_tile.is_some()
        {
            return Ok(false);
        }
        // The `_res` twins exist only for `native_gemm_warp` builds: the recorder must pick a
        // warp tile, not the 64x64 `native_gemm` fallback, and in-place aliasing is unsafe here
        // (the kernel overwrites `c` before reading `res`).
        let recorder_picks_warp = in_f.is_multiple_of(64)
            || (out_f.is_multiple_of(256)
                && in_f.is_multiple_of(32)
                && crate::recorder::gemm_warp_use_wide_off(be_.tuning(), m, out_f));
        if !el.warp_ok || !recorder_picks_warp || out_overlaps(residual) || out_overlaps(xb) {
            return Ok(false);
        }
    }
    coopmat_gemm_inner(c, cm8_ok, false, Some(residual), pool, mmv_memo).map(|_| true)
}

fn coopmat_gemm_inner(
    c: QuantCall<'_, '_>,
    cm8_ok: bool,
    bf16_cm8_ok: bool,
    residual: Option<&dyn Buffer>,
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
        dst,
        m,
        in_f,
        out_f,
        rec,
        ..
    } = c;
    // GEMM writes ceil(m/64)*64 rows; `with_padded_dst` writes the dst direct when its buffer
    // holds those rows (`padded_dst_direct`: an Internal scratch, or a whole-pad Output) and
    // otherwise via the padded temp + copy of the m real rows. Same dance as the nc tier.
    with_padded_dst(be_, graph, rec, dst, y, m, out_f, pool, |pool, out| {
        let el = gemm_eligibility(&c);
        // The tiers below that bind the weight buffer run only on a resident weight.
        let bound = |ok: bool| w.buffer.filter(|_| ok);
        if bf16_cm8_ok {
            // The 8x8x16 bf16 tile (`gemm.float_cm8`), which reads the weight by address, so a
            // streamed one takes it too. Like the arm below it excludes every 16x16x16 branch.
            rec.matmul_float_cm8_at(dt, xb, w.addr, w_off, out, m, in_f, out_f);
            Ok(false)
        } else if let Some(wb) = bound(cm8_ok) {
            // 8x8x16 `_cm8` warptile (see the doc above `let cm8_ok` in quantized.rs).
            // Ahead of the rest of the chain: when it's true, `caps.f16_coopmat()` is false (the
            // shapes are mutually exclusive), so every 16x16x16 branch below would mis-dispatch —
            // none of their SPIR-V exists at the device's fragment shape.
            match residual {
                Some(r) => rec.matmul_native_cm8_res(dt, xb, wb, w_off, out, r, m, in_f, out_f),
                None => rec.matmul_native_cm8(dt, xb, wb, w_off, out, m, in_f, out_f),
            }
            Ok(false)
        } else if let Some(wb) = bound(el.f8cm_ok) {
            f8cm_q8_gemm(c, wb, out, pool)?;
            Ok(false)
        } else if let Some(wb) = bound(el.i8cm_ok) {
            i8cm_q8_gemm(c, wb, out, pool)?;
            Ok(false)
        } else if let Some(wb) = bound(el.bf16cm_ok) {
            rec.matmul_bf16cm(xb, wb, w_off, out, m, in_f, out_f);
            Ok(false)
        } else if let Some(tile) = el.i8cm_kq_tile {
            i8cm_kq_gemm(c, tile, out, residual, pool, mmv_memo)?;
            Ok(false)
        } else if matches!(dt, infr_core::DType::Q4K)
            && !el.warp_ok
            && be_.tuning().int8_dot_active(be_.caps())
            && be_.tuning().gemm_mmq
        {
            mmq_q4k_gemm(c, out, pool, mmv_memo)?;
            Ok(false)
        } else {
            // A_GLOBAL f16-A cast / narrow-n split-K / direct tile (`native_warp_gemm`),
            // reading the weight by address. Occupancy note: dropping the As stage shrinks
            // LDS to Bs-only → ~1.5x on the 8B prefill shapes (o proj 29→44 TF). Pool pad
            // rows may hold stale garbage; GEMM rows are independent, and dst pad rows are
            // never read.
            native_warp_gemm(c, out, residual, pool, mmv_memo)
        }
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
        let use_cm2 = crate::kernels::f8cm_coopmat2_ok(be_.caps(), be_.tuning());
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
        let (Q8Act { qa, dact, .. }, _) =
            quant_q8_pooled(rec, pool, be_, xb, m, in_f, Q8_TAGS_MMQ, None)?;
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
    tile: crate::kernels::I8cmTile,
    out: &dyn Buffer,
    residual: Option<&dyn Buffer>,
    pool: &mut ScratchPool,
    mmv_memo: &mut Option<MmvMemo>,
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
    let (q8, reused) = quant_q8_pooled(
        rec,
        pool,
        be_,
        xb,
        m,
        in_f,
        Q8_TAGS_MMQ,
        Some((memo_prev, *x, "mmq")),
    )?;
    if !reused {
        be_.note_i8cm_kq(crate::I8cmKqEvent::QuantPass);
    }
    *mmv_memo = Some(MmvMemo::q8(*x, m, in_f, "mmq", &q8));
    match residual {
        Some(r) => rec.matmul_i8cm_kq_res(
            dt,
            tile,
            pool[&q8.qa].as_ref(),
            pool[&q8.dact].as_ref(),
            pool[&q8.sact].as_ref(),
            w.addr,
            w_off,
            r,
            out,
            m,
            in_f,
            out_f,
        ),
        None => rec.matmul_i8cm_kq(
            dt,
            tile,
            pool[&q8.qa].as_ref(),
            pool[&q8.dact].as_ref(),
            pool[&q8.sact].as_ref(),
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

/// `quant_linear`'s dp4a mmq GEMM for a `Q4_K` shape no warp tile covers.
fn mmq_q4k_gemm(
    c: QuantCall<'_, '_>,
    out: &dyn Buffer,
    pool: &mut ScratchPool,
    mmv_memo: &mut Option<MmvMemo>,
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
    // mmq (dp4a int8): quantize activations once, integer matmul on raw blocks.
    // Scratch is pooled — every same-shape Linear in the graph reuses one set.
    // Sized to whole 64-row tiles: the mmq shaders stage every row of the last
    // tile, and only the `m` real rows are quantized.
    let nblk = in_f / 32;
    let mpad = m.div_ceil(64) * 64;
    let qa = pooled(pool, be_, "mmq_qa", mpad * in_f)?;
    let dact = pooled(pool, be_, "mmq_dact", mpad * nblk * 2)?;
    let sact = pooled(pool, be_, "mmq_sact", mpad * nblk * 2)?;
    let memo_cur = MmvMemo::mmq(*x, m, in_f, "mmq_nc", qa, dact, sact, None);
    if !MmvMemo::can_reuse(memo_prev, memo_cur) {
        rec.quant_q8(
            xb,
            pool[&qa].as_ref(),
            pool[&dact].as_ref(),
            pool[&sact].as_ref(),
            m,
            in_f,
        );
    }
    *mmv_memo = Some(memo_cur);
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

/// Compute or reuse the per-row power-of-two f16 activation scale buffer (`lin_srow`) for
/// `x` (`xb`) via `row_scale_f16` (`store_f16.comp -DMAX_ONLY`), memoized in `mmv_memo` so
/// consecutive staged cooperative-matrix Linears sharing `x` dispatch the reduction once.
#[expect(
    clippy::too_many_arguments,
    reason = "backend, recorder, activation identity/buffers, destination, pool, and memo"
)]
pub(super) fn row_scale_f16_memo(
    be_: &VulkanBackend,
    rec: &Recorder<'_>,
    x: TensorId,
    xb: &dyn Buffer,
    dst: TensorId,
    y: &dyn Buffer,
    m: usize,
    in_f: usize,
    pool: &mut ScratchPool,
    memo_prev: Option<MmvMemo>,
    mmv_memo: &mut Option<MmvMemo>,
) -> Result<ScratchKey> {
    let sk = pooled(pool, be_, "lin_srow", m * 4)?;
    let memo_cur = MmvMemo::srow(x, m, in_f, sk);
    if !MmvMemo::can_reuse(memo_prev, memo_cur) {
        rec.row_scale_f16(xb, pool[&sk].as_ref(), m, in_f);
    }
    if dst != x && !buffers_overlap(xb, y) {
        *mmv_memo = Some(memo_cur);
    }
    Ok(sk)
}

/// The coopmat-warp prefill GEMM tile selection of `quant_linear`'s coopmat tier: the A_GLOBAL
/// f16-A cast, the narrow-n split-K (`split_k_plan`), or the direct tile — reading the weight by
/// address (the resident weight's BDA, or the streamed pool-arena base). Callers pass the padded
/// `out` (see `with_padded_dst`).
fn native_warp_gemm(
    c: QuantCall<'_, '_>,
    out: &dyn Buffer,
    residual: Option<&dyn Buffer>,
    pool: &mut ScratchPool,
    mmv_memo: &mut Option<MmvMemo>,
) -> Result<bool> {
    let QuantCall {
        be_,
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
        softcap,
        ..
    } = c;
    let w_addr = w.addr;
    // A_GLOBAL: convert A to f16 ONCE (a cheap cast-copy — the warp kernels rounded A to f16 in
    // their staging loop anyway, so numerics are identical) and let the warptiles coopMatLoad it
    // straight from global. Dropping the As stage shrinks LDS to Bs-only → higher occupancy.
    // `gemm_warp.direct_a`: skip the store_f16 pass — the _direct kernel variants read f32
    // activations directly and cast to f16 in As staging (saves one dispatch + barrier per GEMM
    // at the cost of reintroducing As shared memory).
    // The narrow (BN=128) tiles behind the direct, A_GLOBAL and split-K routes stage k 64 at a
    // time with no tail guard, so an `in_f` that is only a multiple of 32 must take
    // `matmul_native_off`, which falls back to a BK=32 tile.
    let k64 = in_f.is_multiple_of(64);
    let direct_a = be_.tuning().gemm_warp_direct_a;
    let use_direct = direct_a
        && out_f.is_multiple_of(128)
        && k64
        && crate::kernels::native_gemm_warp_n128_direct_kernel_name(dt).is_some();
    // Q2_0 and PQ2_0 take these tiles only under `gemm.q2_warp`, and have no warp tile but
    // these: without `use_ag` they end in `matmul_native_off`'s 64x64 tile.
    let use_ag = !use_direct
        && crate::kernels::native_gemm_warp_on(be_.tuning(), dt)
        && crate::kernels::native_gemm_warp_ag_on(be_.tuning(), dt)
        && k64
        && ((out_f.is_multiple_of(128)
            && crate::kernels::native_gemm_warp_ag_kernel_name(dt).is_some())
            || (out_f.is_multiple_of(64)
                && crate::kernels::native_gemm_warp_n64_ag_kernel_name(dt).is_some()))
        && be_.tuning().gemm_warp_enabled;
    let act_scale_row = be_.tuning().gemm_act_scale.is_row();
    let a16 = if use_ag {
        let mpad = m.div_ceil(64) * 64;
        let key = pooled(pool, be_, "lin_a16", mpad * in_f * 2)?;
        let srow = if act_scale_row {
            Some(pooled(pool, be_, "lin_a16_srow", m * 4)?)
        } else {
            None
        };
        let memo_cur = MmvMemo::f16(*x, m, in_f, key, srow);
        if !MmvMemo::can_reuse(memo_prev, memo_cur) {
            if let Some(sk) = srow {
                rec.store_f16_row(xb, pool[&key].as_ref(), pool[&sk].as_ref(), m, in_f);
            } else {
                rec.store_f16(xb, pool[&key].as_ref(), m * in_f, 0);
            }
        }
        if *dst != *x && !buffers_overlap(xb, y) {
            *mmv_memo = Some(memo_cur);
        }
        Some((key, srow))
    } else {
        None
    };
    let staged_srow = if !use_ag && !use_direct && act_scale_row {
        Some(row_scale_f16_memo(
            be_, rec, *x, xb, *dst, y, m, in_f, pool, memo_prev, mmv_memo,
        )?)
    } else {
        None
    };
    let splits = be_.split_k_splits(m, in_f, out_f);
    // The split-K tile the recorder takes for this A: the f16 one, else the f32 one.
    let split_tile = match a16 {
        Some(_) => crate::kernels::native_gemm_warp_sk_ag_kernel_name(dt),
        None => crate::kernels::native_gemm_warp_sk_kernel_name(dt),
    };
    if splits > 1 && out_f.is_multiple_of(128) && k64 && split_tile.is_some() {
        let mpad = m.div_ceil(64) * 64;
        let pk = pooled(pool, be_, "splitk_part", splits * mpad * out_f * 4)?;
        let a: &dyn Buffer = match &a16 {
            Some((k16, _)) => pool[k16].as_ref(),
            None => xb,
        };
        let srow = a16.and_then(|(_, sk)| sk).or(staged_srow);
        if let Some(sk) = srow {
            rec.matmul_native_splitk_scaled(
                dt,
                a,
                pool[&sk].as_ref(),
                w_addr,
                w_off,
                pool[&pk].as_ref(),
                out,
                m,
                in_f,
                out_f,
                splits,
                a16.is_some(),
            );
        } else {
            rec.matmul_native_splitk(
                dt,
                a,
                w_addr,
                w_off,
                pool[&pk].as_ref(),
                out,
                m,
                in_f,
                out_f,
                splits,
                a16.is_some(),
            );
        }
    } else if use_direct {
        match residual {
            Some(r) => {
                rec.matmul_native_f32a_res(dt, xb, w_addr, w_off, out, r, m, in_f, out_f);
            }
            None => rec.matmul_native_f32a(dt, xb, w_addr, w_off, out, m, in_f, out_f),
        }
    } else if let Some((k16, srow)) = &a16 {
        // Fused in-place softcap epilogue (`Linear → Softcap`), only where the route is the plain
        // BM=64 n128 A_GLOBAL tile whose `-DSOFTCAP` build exists; every other A_GLOBAL route
        // (wide/BK32, BM=16/32, split-K, `_direct`) returns `false` and the caller records the
        // standalone `Op::Softcap`.
        if residual.is_none()
            && let Some(cap) = softcap
            && crate::recorder::gemm_warp_softcap_tile(be_.tuning(), dt, m, out_f)
        {
            match srow {
                Some(sk) => rec.matmul_native_f16a_softcap_scaled(
                    dt,
                    pool[k16].as_ref(),
                    pool[sk].as_ref(),
                    w_addr,
                    w_off,
                    out,
                    m,
                    in_f,
                    out_f,
                    cap,
                ),
                None => rec.matmul_native_f16a_softcap(
                    dt,
                    pool[k16].as_ref(),
                    w_addr,
                    w_off,
                    out,
                    m,
                    in_f,
                    out_f,
                    cap,
                ),
            }
            return Ok(true);
        }
        match (residual, srow) {
            (Some(r), Some(sk)) => {
                rec.matmul_native_f16a_res_scaled(
                    dt,
                    pool[k16].as_ref(),
                    pool[sk].as_ref(),
                    w_addr,
                    w_off,
                    out,
                    r,
                    m,
                    in_f,
                    out_f,
                );
            }
            (Some(r), None) => {
                rec.matmul_native_f16a_res(
                    dt,
                    pool[k16].as_ref(),
                    w_addr,
                    w_off,
                    out,
                    r,
                    m,
                    in_f,
                    out_f,
                );
            }
            (None, Some(sk)) => {
                rec.matmul_native_f16a_scaled(
                    dt,
                    pool[k16].as_ref(),
                    pool[sk].as_ref(),
                    w_addr,
                    w_off,
                    out,
                    m,
                    in_f,
                    out_f,
                );
            }
            (None, None) => {
                rec.matmul_native_f16a(dt, pool[k16].as_ref(), w_addr, w_off, out, m, in_f, out_f)
            }
        }
    } else {
        match (residual, staged_srow) {
            (Some(r), Some(sk)) => {
                rec.matmul_native_off_res_scaled(
                    dt,
                    xb,
                    pool[&sk].as_ref(),
                    w_addr,
                    w_off,
                    out,
                    r,
                    m,
                    in_f,
                    out_f,
                );
            }
            (Some(r), None) => {
                rec.matmul_native_off_res(dt, xb, w_addr, w_off, out, r, m, in_f, out_f);
            }
            (None, Some(sk)) => {
                rec.matmul_native_off_scaled(
                    dt,
                    xb,
                    pool[&sk].as_ref(),
                    w_addr,
                    w_off,
                    out,
                    m,
                    in_f,
                    out_f,
                );
            }
            (None, None) => rec.matmul_native_off(dt, xb, w_addr, w_off, out, m, in_f, out_f),
        }
    }
    Ok(false)
}
