//! `Op::Linear` on an F16 or F32 weight.

use super::nc_gemm::nc_prefill_gemm;
use super::nc_tier::{gemm_route_caps, nc_gemm_choice, NcTier};
use super::tiled::with_padded_dst;
use super::*;

/// `Op::Linear` on an F16 or F32 weight whose bytes start at `w_addr`: a resident weight's own
/// BDA address, or the arena slot a dense-streaming pool staged it into. Both callers go through
/// here, so a streamed float weight runs exactly the kernels its resident twin would, in the same
/// routing. Every kernel here takes its weight's base as a 64-bit address — which is why the slot
/// address is all a streamed weight needs — and the split-K warptile and the fma GEMM also take
/// an element offset (`w_off`) on top of it; the GEMVs and `native_gemm_f16` take none.
///
/// Routing, in order:
///  • f16 prefill on a coopmat device with `gemm.float_coopmat` on (`m > 1`, `out_f % 64`,
///    `in_f % 32`): the narrow-grid split-K warptile where `split_k_plan` asks for it (the
///    DiffusionGemma SC soft-embedding, m=256, k=262144, n=2816: 58 ms/step on the BN=64
///    `native_gemm_f16` tile at ~6.5 TFLOPS against llama.cpp's 14.1 ms; the F16 decode is exact,
///    see native_decode.glsl FMT_F16), else the coopmat `matmul_proj`.
///  • any float prefill without coopmat, or with `gemm.float_coopmat` off: the non-coopmat fma
///    warptile (`nc_gemm_choice`).
///  • everything else: the f32 GEMV (`native_gemv_f32` family) or the f16 GEMV
///    (`native_gemv_f16_anyk`, or `native_gemv_f16_anyk_noext` on a device without
///    `shaderFloat16`).
///
/// `w_off` (`Op::Linear::w_off`, a row-aligned slice): F32 shifts the base address (DeepSeek V4's
/// grouped output projection, `w_off = g * o_lora_rank * in_f`, is the caller; the synthetic V4
/// fixture's f32 `wo_a` is what the CPU-vs-Vulkan parity test runs). F16 is refused rather than
/// approximated: nothing in the tree produces an f16 `w_off`. `native_gemv_f16_anyk` and
/// `native_gemm_f16` have no offset field, so it would be a shifted base address, and
/// `native_gemm_f16` and `native_gemv_f16_anyk_noext` read the weight as u32 words (4-byte
/// `buffer_reference_align`), which an odd-element shift breaks — an alignment rule every route
/// would have to carry, with nothing to test it.
#[allow(clippy::too_many_arguments)]
pub(in crate::adapter) fn float_linear(
    be_: &VulkanBackend,
    graph: &Graph,
    dt: infr_core::DType,
    w_addr: u64,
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
    coopmat: bool,
) -> Result<()> {
    let is_f16 = match dt {
        infr_core::DType::F16 => true,
        infr_core::DType::F32 => false,
        _ => {
            return Err(be(format!(
                "vulkan adapter: float Linear dispatch reached with a {dt:?} weight"
            )))
        }
    };
    if w_off != 0 && is_f16 {
        return Err(be(format!(
            "vulkan adapter: Linear w_off on a {dt:?} weight — the f16 Linear routes take no \
             weight offset (see `float_linear`)"
        )));
    }
    let gemm_ok = m > 1 && out_f.is_multiple_of(64) && in_f.is_multiple_of(32);
    // Only f16 has a coopmat GEMM (`native_gemm_f16` stages the weight as f16 for the matrix
    // cores); an f32 prefill on a coopmat device keeps the row-tiled f32 GEMV.
    //
    // A caller that turned the coopmat tier off, or `gemm.float_coopmat` off for an f16 weight,
    // sees the device as one without it, so the non-coopmat tier (the f32-activation fma GEMM for
    // f16) takes the rows.
    let route_caps = gemm_route_caps(
        be_.caps(),
        dt,
        be_.tuning().gemm_float_coopmat,
        be_.tuning().gemm_quant_coopmat,
        coopmat,
    );
    let is_gemm = is_f16 && gemm_ok && route_caps.is_none() && be_.caps().f16_coopmat();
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
    if is_gemm {
        // Same padded-dst dance as every other tiled GEMM (`with_padded_dst`).
        with_padded_dst(be_, graph, rec, dst, y, m, out_f, transient, |out| {
            let splits = be_.split_k_splits(m, in_f, out_f);
            if splits > 1
                && in_f.is_multiple_of(64)
                && crate::kernels::native_gemm_warp_sk_kernel_name(dt).is_some()
                && be_.cfg().kernels.vulkan.gemm_warp
            {
                let mpad = m.div_ceil(64) * 64;
                let pk = pooled(pool, be_, "splitk_part", splits * mpad * out_f * 4)?;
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
            } else {
                rec.matmul_proj_at(xb, w_addr, out, m, in_f, out_f);
            }
            Ok(())
        })
    } else if let Some(kind) = nc {
        nc_prefill_gemm(
            be_, graph, kind, dt, w_addr, w_off, x, xb, y, dst, m, in_f, out_f, rec, pool,
            transient, memo_prev, mmv_memo,
        )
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
