//! What the tiled prefill GEMM tiers share: the padded destination, and the coopmat-warp tile
//! choice.

use super::*;

/// The coopmat-warp prefill GEMM tile selection of `quant_linear`'s coopmat tier: the A_GLOBAL
/// f16-A cast, the narrow-n split-K (`split_k_plan`), or the direct tile — reading the weight from
/// `w_addr` (the resident weight's BDA, or the streamed pool-arena base). Callers pass the padded
/// `out` (see `with_padded_dst`).
#[allow(clippy::too_many_arguments)]
pub(super) fn native_warp_gemm(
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
        && crate::gemm::native_gemm_warp_n128_direct_kernel_name(dt).is_some();
    let use_ag = !use_direct
        && out_f.is_multiple_of(128)
        && k64
        && crate::gemm::native_gemm_warp_ag_kernel_name(dt).is_some()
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
    if splits > 1 && k64 && crate::gemm::native_gemm_warp_sk_kernel_name(dt).is_some() {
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

/// The padded-dst dance shared by every tiled prefill GEMM tier (the coopmat tier and the
/// non-coopmat `nc_mmq`/`nc_fma` tier, resident and streamed): a GEMM may write up to `ceil(m/64)*64` rows
/// (some tiles store their pad rows, the dp4a K-quant GEMM does not), so an Internal (row-padded)
/// `dst` is written direct, while a non-Internal `dst` (e.g. the lm_head
/// `logits` Output) gets a padded temp the `record` closure fills, then a copy of the `m` real
/// rows back into `y`. Extracted so the three tiers stay byte-identical.
pub(super) fn with_padded_dst<F>(
    be_: &VulkanBackend,
    graph: &Graph,
    rec: &Recorder<'_>,
    dst: &TensorId,
    y: &dyn Buffer,
    m: usize,
    out_f: usize,
    transient: &mut Vec<Box<dyn Buffer>>,
    record: F,
) -> Result<()>
where
    F: FnOnce(&dyn Buffer) -> Result<()>,
{
    let dst_internal = matches!(graph.tensors[dst.0 as usize].kind, TensorKind::Internal);
    let eb = graph.desc(*dst).dtype.dense_bytes(1).unwrap_or(4);
    // alloc_uninit: the copy reads only the m real rows, and the GEMM writes every one of them.
    let tmp = if dst_internal {
        None
    } else {
        let mpad = m.div_ceil(64) * 64;
        Some(be_.alloc_uninit((mpad * out_f * eb).max(4), BufferUsage::Activations)?)
    };
    let out: &dyn Buffer = match &tmp {
        Some(t) => t.as_ref(),
        None => y,
    };
    record(out)?;
    if let Some(t) = tmp {
        rec.copy(t.as_ref(), 0, y, 0, m * out_f * eb);
        transient.push(t);
    }
    Ok(())
}
