//! What the tiled prefill GEMM tiers share: the padded destination.

use super::*;

/// Whether [`with_padded_dst`] records a GEMM straight into its `y` (an Internal `dst` whose
/// scratch already holds `ceil(m/64)*64` rows) instead of the padded temp.
pub(super) fn padded_dst_direct(graph: &Graph, dst: &TensorId, m: usize, out_f: usize) -> bool {
    let Some(eb) = graph.desc(*dst).dtype.dense_bytes(1) else {
        return false;
    };
    let mpad = m.div_ceil(64) * 64;
    let need = mpad * out_f * eb;
    matches!(graph.tensors[dst.0 as usize].kind, TensorKind::Internal)
        && crate::adapter::alloc_scratch_bytes(&graph.tensors[dst.0 as usize].desc)
            .is_ok_and(|bytes| bytes >= need)
}

/// The padded-dst dance shared by every tiled prefill GEMM tier (the coopmat tier and the
/// non-coopmat `nc_mmq`/`nc_fma` tier, resident and streamed): a GEMM may write up to `ceil(m/64)*64` rows
/// (some tiles store their pad rows, the dp4a K-quant GEMM does not), so an Internal (row-padded)
/// `dst` is written direct, while any other `dst` (the `hidden` Input a fused residual writes, the
/// lm_head `logits` Output) gets a padded temp the `record` closure fills, then a copy of the `m`
/// real rows back into `y`. Extracted so the three tiers stay byte-identical.
///
/// The temp is the pool's, one per size for the whole forward: the recorder orders each op's write
/// after the previous op's copy out of it. `record` gets the pool back to take its own scratch.
#[expect(
    clippy::too_many_arguments,
    reason = "where the padded scratch and the copy back go, the destination and its shape, and the dispatch to record"
)]
pub(super) fn with_padded_dst<F>(
    be_: &VulkanBackend,
    graph: &Graph,
    rec: &Recorder<'_>,
    dst: &TensorId,
    y: &dyn Buffer,
    m: usize,
    out_f: usize,
    pool: &mut ScratchPool,
    record: F,
) -> Result<()>
where
    F: FnOnce(&mut ScratchPool, &dyn Buffer) -> Result<()>,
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
