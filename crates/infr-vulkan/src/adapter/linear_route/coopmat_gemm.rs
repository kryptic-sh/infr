//! The quantized `Linear`'s coopmat tiled prefill GEMM tier: which kernel, and its recording.

use super::quantized::QuantCall;
use super::tiled::with_padded_dst;
use super::*;

/// The coopmat tiled prefill GEMM tier: which kernel, in the order its conditions are tried,
/// recorded into a padded destination (`with_padded_dst`).
pub(super) fn coopmat_gemm(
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
            && crate::kernels::native_gemm_warp_kernel_name(dt).is_some()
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
            // 8x8x16 `_cm8` warptile (see the doc above `let cm8_ok` in quantized.rs).
            // First in the chain: when it's true, `caps.f16_coopmat()` is false (the shapes are
            // mutually exclusive), so every 16x16x16 branch below would mis-dispatch — none of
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
    tile: crate::kernels::I8cmTile,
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

/// The coopmat-warp prefill GEMM tile selection of `quant_linear`'s coopmat tier: the A_GLOBAL
/// f16-A cast, the narrow-n split-K (`split_k_plan`), or the direct tile — reading the weight from
/// `w_addr` (the resident weight's BDA, or the streamed pool-arena base). Callers pass the padded
/// `out` (see `with_padded_dst`).
#[allow(clippy::too_many_arguments)]
fn native_warp_gemm(
    be_: &VulkanBackend,
    dt: infr_core::DType,
    w_addr: u64,
    w_off: usize,
    xb: &dyn Buffer,
    out: &dyn Buffer,
    m: usize,
    in_f: usize,
    out_f: usize,
    rec: &Recorder<'_>,
    pool: &mut ScratchPool,
) -> Result<()> {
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
    let use_ag = !use_direct
        && out_f.is_multiple_of(128)
        && k64
        && crate::kernels::native_gemm_warp_ag_kernel_name(dt).is_some()
        && be_.cfg().kernels.vulkan.gemm_warp;
    let a16 = if use_ag {
        let mpad = m.div_ceil(64) * 64;
        let key = pooled(pool, be_, "lin_a16", mpad * in_f * 2)?;
        rec.store_f16(xb, pool[&key].as_ref(), m * in_f, 0);
        Some(key)
    } else {
        None
    };
    let splits = be_.split_k_splits(m, in_f, out_f);
    if splits > 1 && k64 && crate::kernels::native_gemm_warp_sk_kernel_name(dt).is_some() {
        let mpad = m.div_ceil(64) * 64;
        let pk = pooled(pool, be_, "splitk_part", splits * mpad * out_f * 4)?;
        let a: &dyn Buffer = match &a16 {
            Some(k16) => pool[k16].as_ref(),
            None => xb,
        };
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
    } else if use_direct {
        rec.matmul_native_f32a(dt, xb, w_addr, w_off, out, m, in_f, out_f);
    } else if let Some(k16) = &a16 {
        rec.matmul_native_f16a(dt, pool[k16].as_ref(), w_addr, w_off, out, m, in_f, out_f);
    } else {
        rec.matmul_native_off(dt, xb, w_addr, w_off, out, m, in_f, out_f);
    }
    Ok(())
}
