//! What the tiled prefill GEMM tiers share: the padded destination.

use super::*;

/// Whether [`with_padded_dst`] records a GEMM straight into its `y` instead of the padded temp:
/// a `dst` whose bound buffer already holds the GEMM's padded `ceil(m/64)*64` rows. An `Internal`
/// tensor's scratch is row-padded to those rows; an `Output` (the lm_head `logits`) holds only
/// its descriptor's rows, so it qualifies when `m` is already a whole 64-row pad (the
/// DiffusionGemma canvas is 256) and the buffer holds those rows — there the GEMM writes no pad
/// row and the copy back disappears. Any other kind (an `Input`, e.g. the `hidden` a fused
/// `Linear+Add` writes in place) keeps the temp.
pub(super) fn padded_dst_direct(graph: &Graph, dst: &TensorId, m: usize, out_f: usize) -> bool {
    let decl = &graph.tensors[dst.0 as usize];
    let Some(eb) = decl.desc.dtype.dense_bytes(1) else {
        return false;
    };
    let mpad = m.div_ceil(64) * 64;
    let need = mpad * out_f * eb;
    match decl.kind {
        TensorKind::Internal => {
            crate::adapter::alloc_scratch_bytes(&decl.desc).is_ok_and(|bytes| bytes >= need)
        }
        // Only when `m == mpad`: the GEMM writes `mpad` rows, and a longer `Output` descriptor
        // (e.g. `m + 50`) would let the byte check pass while the GEMM's pad rows landed on the
        // Output's trailing rows past `m`.
        TensorKind::Output => {
            m == mpad
                && decl
                    .desc
                    .dtype
                    .dense_bytes(decl.desc.numel())
                    .is_some_and(|bytes| bytes >= need)
        }
        _ => false,
    }
}

/// The padded-dst dance shared by every tiled prefill GEMM tier (the coopmat tier and the
/// non-coopmat `nc_mmq`/`nc_fma` tier, resident and streamed): a GEMM may write up to `ceil(m/64)*64` rows
/// (some tiles store their pad rows, the dp4a K-quant GEMM does not), so any `dst` whose bound
/// buffer already holds those rows ([`padded_dst_direct`]: an Internal scratch, or an Output whose
/// `m` is a multiple of the pad) is written direct, while any other `dst` (the `hidden` Input a
/// fused residual writes, a small-`m` lm_head `logits` Output) gets a padded temp the `record`
/// closure fills, then a copy of the `m` real rows back into `y`. Extracted so the three tiers
/// stay byte-identical.
///
/// The temp is the pool's, one per size for the whole forward: the recorder orders each op's write
/// after the previous op's copy out of it. `record` gets the pool back to take its own scratch.
#[expect(
    clippy::too_many_arguments,
    reason = "where the padded scratch and the copy back go, the destination and its shape, and the dispatch to record"
)]
pub(in crate::adapter) fn with_padded_dst<F, R>(
    be_: &VulkanBackend,
    graph: &Graph,
    rec: &Recorder<'_>,
    dst: &TensorId,
    y: &dyn Buffer,
    m: usize,
    out_f: usize,
    pool: &mut ScratchPool,
    record: F,
) -> Result<R>
where
    F: FnOnce(&mut ScratchPool, &dyn Buffer) -> Result<R>,
{
    if padded_dst_direct(graph, dst, m, out_f) {
        return record(pool, y);
    }
    let eb = dense_elem_bytes("tiled GEMM", graph.desc(*dst).dtype)?;
    let mpad = m.div_ceil(64) * 64;
    let bytes = (mpad * out_f * eb).max(4);
    // alloc_uninit: the copy reads only the m real rows, and the GEMM writes every one of them.
    let tmp = pool.take_padded(bytes, |n| be_.alloc_uninit(n, BufferUsage::Activations))?;
    let recorded = record(pool, tmp.as_ref());
    if recorded.is_ok() {
        rec.copy(tmp.as_ref(), 0, y, 0, m * out_f * eb);
    }
    // Back in the pool whatever `record` returned: segments already submitted read this buffer.
    pool.put_padded(bytes, tmp);
    recorded
}

#[cfg(test)]
#[path = "tiled_tests.rs"]
mod tests;
