//! `Op::Linear` on an F16 or F32 weight.

use super::coopmat_gemm::{cm8_gemm_ok, row_scale_f16_memo};
use super::float_cm8::float_cm8_ok;
use super::nc_gemm::nc_prefill_gemm;
use super::nc_tier::{NcTier, gemm_route_caps, nc_gemm_choice};
use super::quantized::QuantWeight;
use super::tiled::with_padded_dst;
use super::*;

/// `Op::Linear` on an F16 or F32 weight whose bytes start at `call.w`: a resident weight's own
/// BDA address, or the arena slot a dense-streaming pool staged it into. Both callers go through
/// here, so a streamed float weight runs exactly the kernels its resident twin would, in the same
/// routing. Every kernel here takes its weight's base as a 64-bit address — which is why the slot
/// address is all a streamed weight needs — and the split-K warptile and the fma GEMM also take
/// an element offset (`w_off`) on top of it; the GEMVs and `native_gemm_f16` take none.
///
/// Routing, in order:
///  • f16 decode (`m == 1`) and small multi-row (`2 <= m <= GEMV_MROW_M16_ROWS`) when
///    `in_f % 32 == 0` and the device can pin a subgroup width of 32 or 64
///    ([`f16_native_gemv_choice`]): the coalesced `native_gemv_bf16.comp` F16 builds
///    (`linear_native_at` / `linear_native_mrow_at`, widths from `gemv.f16_rows` for `m <= 8` and
///    `native_mrow_f16_m16` with 1 output row per workgroup for `m = 9..=16`). Opt-in
///    `gemv.coopvec` at `m == 1` still falls through to `linear_at`, and `m` in `2..=16` skips
///    `linear_native_mrow_at` when `INFR_MROW=0` or the weight breaches the u32 BDA chunk cap.
///  • f16 prefill on a coopmat device with `gemm.float_coopmat` on (`m > 1`, `out_f % 64`,
///    `in_f % 32`): the narrow-grid split-K warptile where `split_k_plan` asks for it (the
///    DiffusionGemma SC soft-embedding, m=256, k=262144, n=2816: 58 ms/step on the BN=64
///    `native_gemm_f16` tile at ~6.5 TFLOPS against llama.cpp's 14.1 ms; the F16 decode is exact,
///    see native_decode.glsl FMT_F16), else the coopmat `matmul_proj`.
///  • f16 prefill of any shape the multi-row GEMV above does not take, on a device whose f16
///    coopmat tile is 8x8x16, with `gemm.float_cm8` and `gemm.float_coopmat` on
///    ([`float_cm8_ok`]): the SIMD8 `matmul_float_cm8_at`.
///  • any float prefill without coopmat, or with `gemm.float_coopmat` off (past the small-m
///    multi-row GEMV bands: `m > 16` for f16, `m > 8` for f32 when `vk.mrow` is on): the
///    non-coopmat fma warptile (`nc_gemm_choice`, `NcGemm::Fma` or `NcGemm::FmaWide` from
///    `gemm.fma_wide_min_m`).
///  • everything else: the f32 GEMV (`native_gemv_f32` family) or the f16 fallback GEMV
///    (`native_gemv_f16_anyk` — and opt-in `native_f16_coopvec` — or `native_gemv_f16_anyk_noext`
///    on a device without `shaderFloat16`).
///
/// `w_off` (`Op::Linear::w_off`, a row-aligned slice): F32 shifts the base address (DeepSeek V4's
/// grouped output projection, `w_off = g * o_lora_rank * in_f`, is the caller; the synthetic V4
/// fixture's f32 `wo_a` is what the CPU-vs-Vulkan parity test runs). F16 is refused rather than
/// approximated: nothing in the tree produces an f16 `w_off`. `native_gemv_f16_anyk` and
/// `native_gemm_f16` have no offset field, so it would be a shifted base address, and
/// `native_gemm_f16` and `native_gemv_f16_anyk_noext` read the weight as u32 words (4-byte
/// `buffer_reference_align`), which an odd-element shift breaks — an alignment rule every route
/// would have to carry, with nothing to test it.
pub(in crate::adapter) fn float_linear(
    call: LinearCall<'_, '_, QuantWeight<'_>>,
    pool: &mut ScratchPool,
    mmv_memo: &mut Option<MmvMemo>,
    coopmat: bool,
) -> Result<()> {
    let LinearCall {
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
        ..
    } = call;
    let w_addr = w.addr;
    let is_f16 = match dt {
        infr_core::DType::F16 => true,
        infr_core::DType::F32 => false,
        _ => {
            return Err(be(format!(
                "vulkan adapter: float Linear dispatch reached with a {dt:?} weight"
            )));
        }
    };
    if w_off != 0 && is_f16 {
        return Err(be(format!(
            "vulkan adapter: Linear w_off on a {dt:?} weight — the f16 Linear routes take no \
             weight offset (see `float_linear`)"
        )));
    }
    if is_f16
        && let Some(route) = f16_native_gemv_choice(
            be_.caps(),
            &be_.cfg().kernels.vulkan,
            be_.tuning(),
            m,
            in_f,
            out_f,
            w_addr,
        )
    {
        match route {
            F16NativeGemv::OneRow => {
                rec.linear_native_at(dt, w_addr, 0, xb, y, m, in_f, out_f);
            }
            F16NativeGemv::MultiRow => {
                rec.linear_native_mrow_at(dt, w_addr, 0, xb, None, y, m, in_f, out_f);
            }
        }
        return Ok(());
    }
    let f32_small_mrow = !is_f16 && f32_small_mrow_ok(&be_.cfg().kernels.vulkan, m, in_f, w_off);
    let gemm_ok = m > 1 && !f32_small_mrow && out_f.is_multiple_of(64) && in_f.is_multiple_of(32);
    // Only f16 has a coopmat GEMM (`native_gemm_f16` stages the weight as f16 for the matrix
    // cores); an f32 prefill on a coopmat device with `gemm.float_coopmat` on keeps the row-tiled
    // f32 GEMV.
    //
    // A caller that turned the coopmat tier off, or `gemm.float_coopmat` off for an f16 or f32
    // weight, sees the device as one without it, so the non-coopmat tier (the f32-activation fma
    // GEMM / wide fma GEMM) takes the rows past the small-m GEMV band.
    let route_caps = gemm_route_caps(
        be_.caps(),
        dt,
        be_.tuning().gemm_float_coopmat,
        be_.tuning().gemm_quant_coopmat,
        coopmat,
    );
    let float_cm8 = float_cm8_ok(
        be_.caps(),
        &be_.cfg().kernels.vulkan,
        be_.tuning(),
        graph,
        route_caps.as_ref(),
        dt,
        (m, in_f, out_f),
    );
    let cm8_ok = !float_cm8
        && is_f16
        && cm8_gemm_ok(
            be_.caps(),
            be_.tuning(),
            &route_caps,
            dt,
            gemm_ok,
            w.buffer.is_some(),
            in_f,
            out_f,
        );
    let is_gemm = cm8_ok || (is_f16 && gemm_ok && route_caps.is_none() && be_.caps().f16_coopmat());
    let nc = nc_gemm_choice(
        NcTier::with_caps(be_, &route_caps),
        graph,
        dt,
        gemm_ok,
        m,
        in_f,
        out_f,
        w_off,
    );
    // The tiled GEMMs decode a 64-row weight tile that cannot be split into single input rows, so a
    // `>= 2^32`-element weight fails loudly there rather than wrap (issue #77).
    // `float_cm8_ok` has already declined one.
    if (is_gemm || nc.is_some())
        && crate::recorder::bda_weight_breaches(dt, in_f, out_f, &be_.cfg().kernels.vulkan)
    {
        return Err(be(format!(
            "vulkan adapter: output-projection tiled GEMM (m={m}, in_f={in_f}, out_f={out_f}, \
             {dt:?}) reads a >= 2^32-element weight — chunked dispatch covers only m=1 decode and \
             the per-row GEMV (issue #77). This is a multi-row lm_head (speculative verify / \
             all-position logits) on a big-vocab model."
        )));
    }
    if float_cm8 {
        return with_padded_dst(be_, graph, rec, dst, y, m, out_f, pool, |_, out| {
            rec.matmul_float_cm8_at(dt, xb, w_addr, 0, out, m, in_f, out_f);
            Ok(())
        });
    }
    if is_gemm {
        // Same padded-dst dance as every other tiled GEMM (`with_padded_dst`).
        with_padded_dst(be_, graph, rec, dst, y, m, out_f, pool, |pool, out| {
            if let Some(wb) = w.buffer.filter(|_| cm8_ok) {
                rec.matmul_native_cm8(dt, xb, wb, w_off, out, m, in_f, out_f);
                return Ok(());
            }
            let srow = if be_.tuning().gemm_act_scale.is_row() {
                Some(row_scale_f16_memo(
                    be_, rec, *x, xb, *dst, y, m, in_f, pool, memo_prev, mmv_memo,
                )?)
            } else {
                None
            };
            let splits = be_.split_k_splits(m, in_f, out_f);
            if splits > 1
                && in_f.is_multiple_of(64)
                && crate::kernels::native_gemm_warp_sk_kernel_name(dt).is_some()
                && be_.tuning().gemm_warp_enabled
            {
                let mpad = m.div_ceil(64) * 64;
                let pk = pooled(pool, be_, "splitk_part", splits * mpad * out_f * 4)?;
                if let Some(sk) = srow {
                    rec.matmul_native_splitk_scaled(
                        dt,
                        xb,
                        pool[&sk].as_ref(),
                        w_addr,
                        w_off,
                        pool[&pk].as_ref(),
                        out,
                        m,
                        in_f,
                        out_f,
                        splits,
                        false,
                    );
                } else {
                    rec.matmul_native_splitk(
                        dt,
                        xb,
                        w_addr,
                        w_off,
                        pool[&pk].as_ref(),
                        out,
                        m,
                        in_f,
                        out_f,
                        splits,
                        false,
                    );
                }
            } else if let Some(sk) = srow {
                rec.matmul_proj_at_scaled(xb, pool[&sk].as_ref(), w_addr, out, m, in_f, out_f);
            } else {
                rec.matmul_proj_at(xb, w_addr, out, m, in_f, out_f);
            }
            Ok(())
        })
    } else if let Some(kind) = nc {
        nc_prefill_gemm(call.with_weight(w_addr), kind, None, pool, mmv_memo)?;
        Ok(())
    } else if !is_f16 {
        // Full-precision projection weight (gemma4 E2B per-layer inp_gate/proj, DeepSeek V4's
        // grouped output projection, an all-f32 checkpoint): the f16 GEMV would read the f32 bytes
        // as f16 garbage.
        //
        // A `w_off` is a row-aligned slice of the weight (`w_off % in_f == 0`, `Op::Linear::w_off`'s
        // contract) expressed as a shifted base ADDRESS, because `native_gemv_f32.comp` has no
        // offset field. Alignment: the vec4 variant declares a 16-byte-aligned buffer_reference and
        // is only chosen when `in_f % 4 == 0`, and `w_off` is a whole multiple of `in_f`, so
        // `w_off * 4` bytes is a multiple of 16 exactly when that variant can run. The scalar
        // variants need 4, which any f32 element offset satisfies. Asserted rather than assumed —
        // a violation would read misaligned and is not otherwise detectable.
        if !w_off.is_multiple_of(in_f) {
            return Err(be(format!(
                "vulkan adapter: Linear w_off {w_off} is not a whole multiple of in_f {in_f} — the \
                 f32 GEMV addresses a row-aligned weight slice"
            )));
        }
        rec.linear_f32_at(w_addr + (w_off * 4) as u64, xb, y, m, in_f, out_f);
        Ok(())
    } else if be_.caps().f16 {
        rec.linear_at(w_addr, xb, y, m, in_f, out_f);
        Ok(())
    } else {
        // No shaderFloat16 (implies no coopmat too — f16 is a coopmat prerequisite):
        // native_gemv_f16_anyk.comp's `float16_t` read needs the Float16 SPIR-V capability the
        // device lacks. native_gemv_f16_anyk_noext.comp is the same dispatch shape reading the f16
        // weight as packed u32 words and unpacking via the CORE `unpackHalf2x16` builtin instead —
        // correctness-first, not perf-tuned (no row-tiling).
        rec.linear_f16_noext_at(w_addr, xb, y, m, in_f, out_f);
        Ok(())
    }
}

/// Whether `caps`' subgroup range holds a width of 32 (native) or 64 (wave64), which
/// `native_gemv_bf16.comp` requires so its `MAX_SG = 8` shared-memory reduction (64 threads /
/// min 8-wide subgroup) cannot overrun on a device that would otherwise pick 4 lanes.
pub(in crate::adapter) fn f16_native_gemv_sg_ok(caps: &infr_core::backend::Capabilities) -> bool {
    let can_pin =
        |w: u32| caps.subgroup_min > 0 && caps.subgroup_min <= w && w <= caps.subgroup_max;
    can_pin(32) || can_pin(64)
}

/// Which `native_gemv_bf16.comp` F16 route (`linear_native_at` or `linear_native_mrow_at`) takes a
/// plain F16 `Op::Linear`, if any.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::adapter) enum F16NativeGemv {
    /// `m == 1`: `Recorder::linear_native_at` (`native_f16*`, chunked when breaching).
    OneRow,
    /// `2 <= m <= GEMV_MROW_M16_ROWS`: `Recorder::linear_native_mrow_at` (`native_mrow_f16*` for
    /// `2..=8`, `native_mrow_f16_m16` for `9..=16`).
    MultiRow,
}

/// Decide whether a plain F16 `Op::Linear` (with `w_off == 0`) takes the `native_gemv_bf16.comp`
/// F16 route, or falls through to the tiled GEMM / fallback `native_gemv_f16_anyk*` kernels.
///
/// Keeps the fallback whenever `in_f` is not a multiple of 32 (which `Recorder::native_k_fits`
/// refuses), the device cannot pin a subgroup width of 32 or 64 ([`f16_native_gemv_sg_ok`]),
/// `m == 1` and opt-in `gemv.coopvec` applies (`f16_coopvec_gemv_ok`), `m` is in
/// `2..=GEMV_MROW_M16_ROWS` with `vk.mrow` off or a breaching weight (`linear_native_mrow_at`
/// does not chunk), or `m > GEMV_MROW_M16_ROWS` (prefill).
pub(in crate::adapter) fn f16_native_gemv_choice(
    caps: &infr_core::backend::Capabilities,
    vk: &infr_core::config::VulkanCfg,
    tuning: &crate::tuning::Tuning,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_addr: u64,
) -> Option<F16NativeGemv> {
    if !in_f.is_multiple_of(32) || !f16_native_gemv_sg_ok(caps) {
        return None;
    }
    if m == 1 {
        if crate::kernels::f16_coopvec_gemv_ok(caps, tuning, m, in_f, out_f, w_addr) {
            return None;
        }
        return Some(F16NativeGemv::OneRow);
    }
    if (2..=crate::recorder::GEMV_MROW_M16_ROWS).contains(&m)
        && vk.mrow
        && !crate::recorder::bda_weight_breaches(infr_core::DType::F16, in_f, out_f, vk)
    {
        return Some(F16NativeGemv::MultiRow);
    }
    None
}

/// Whether a small-batch (`2 <= m <= 8`) F32 `Op::Linear` stays on the row-tiled f32 GEMV
/// (`native_gemv_f32_mrow{4,8}_v4`) instead of entering the tiled FMA prefill GEMMs: those GEMVs
/// stream the weight once across up to 8 rows and beat both `NcGemm::Fma` and `NcGemm::FmaWide`
/// at `m <= 8`.
pub(in crate::adapter) fn f32_small_mrow_ok(
    vk: &infr_core::config::VulkanCfg,
    m: usize,
    in_f: usize,
    w_off: usize,
) -> bool {
    (2..=8).contains(&m) && vk.mrow && in_f.is_multiple_of(4) && w_off.is_multiple_of(in_f)
}

/// Whether a fused `Linear+Add` with an F16 weight takes `Recorder::linear_add_native_at`
/// (`native_f16*_res`) instead of `Recorder::linear_add_at` (`native_gemv_f16_anyk_res` or opt-in
/// `native_f16_coopvec_res`).
pub(in crate::adapter) fn f16_fused_add_native_ok(
    caps: &infr_core::backend::Capabilities,
    tuning: &crate::tuning::Tuning,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_addr: u64,
) -> bool {
    m == 1
        && in_f.is_multiple_of(32)
        && f16_native_gemv_sg_ok(caps)
        && !crate::kernels::f16_coopvec_gemv_ok(caps, tuning, m, in_f, out_f, w_addr)
}

/// Tile width and k-slice count of the fused self-conditioning softmax GEMM
/// (`Op::SoftmaxLinear`, `native_gemm_fma.comp` `-DWIDE -DFMT_F16 -DSC_SOFT`) for a `rows`-row
/// canvas of `vocab` logits projected onto the f16 `[ne, vocab]` soft-embedding weight, or `None`
/// where the device does not take that tile for the shape: the same route [`float_linear`]
/// chooses for the `sc_embT` projection, and only where it is the wide float FMA tile — a coopmat
/// tier (or `gemm.float_coopmat` on a coopmat device) runs another kernel and no fused build
/// exists for it. `Backend::sc_softmax_linear` and `lower::softmax_linear` both read this, so the
/// runner only builds the op where it lowers.
pub fn sc_softmax_linear_plan(
    caps: &infr_core::backend::Capabilities,
    vk: &infr_core::config::VulkanCfg,
    tuning: &crate::tuning::Tuning,
    max_x: u32,
    rows: usize,
    vocab: usize,
    ne: usize,
) -> Option<(usize, usize)> {
    if rows <= 1 || !ne.is_multiple_of(64) || !vocab.is_multiple_of(32) {
        return None;
    }
    // The f16 GEMV bands take small row counts before any tiled tier.
    if f16_native_gemv_choice(caps, vk, tuning, rows, vocab, ne, 0).is_some() {
        return None;
    }
    if crate::recorder::bda_weight_breaches(infr_core::DType::F16, vocab, ne, vk) {
        return None;
    }
    let route_caps = gemm_route_caps(
        caps,
        infr_core::DType::F16,
        tuning.gemm_float_coopmat,
        tuning.gemm_quant_coopmat,
        true,
    );
    let gemm_ok = ne.is_multiple_of(64) && vocab.is_multiple_of(32);
    // The coopmat tiers own the shape where they run, and have no fused softmax build. The graph
    // is read only for a MoE verify batch, which a canvas is not.
    if float_cm8_ok(
        caps,
        vk,
        tuning,
        &Graph::new(),
        route_caps.as_ref(),
        infr_core::DType::F16,
        (rows, vocab, ne),
    ) || cm8_gemm_ok(
        caps,
        tuning,
        &route_caps,
        infr_core::DType::F16,
        gemm_ok,
        true,
        vocab,
        ne,
    ) || (gemm_ok && route_caps.is_none() && caps.f16_coopmat())
    {
        return None;
    }
    // `nc_gemm_choice` reads the graph only for its fp32 K-quant arm (`kq_f32_prefill`), which an
    // f16 weight never takes (`native_gemm_kq_fma_block(F16)` is `None`), so an empty graph
    // answers; every arm but `FmaWide` is a route without a fused softmax build.
    let tier = NcTier {
        caps: route_caps.as_ref().unwrap_or(caps),
        vk,
        tuning,
        max_x,
        demote_int8_mrow: false,
    };
    match nc_gemm_choice(
        tier,
        &Graph::new(),
        infr_core::DType::F16,
        gemm_ok,
        rows,
        vocab,
        ne,
        0,
    ) {
        Some(NcGemm::FmaWide { bn, splits })
            if crate::kernels::native_gemm_fma_wide_sc_spv(bn).is_some() =>
        {
            Some((bn, splits))
        }
        _ => None,
    }
}
