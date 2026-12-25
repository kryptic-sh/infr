//! What the tiled prefill GEMM tiers share: the padded destination.

use super::*;

/// The padded-dst dance shared by every tiled prefill GEMM tier (the coopmat tier and the
/// non-coopmat `nc_mmq`/`nc_fma` tier, resident and streamed): a GEMM may write up to `ceil(m/64)*64` rows
/// (some tiles store their pad rows, the dp4a K-quant GEMM does not), so an Internal (row-padded)
/// `dst` is written direct, while a non-Internal `dst` (e.g. the lm_head
/// `logits` Output) gets a padded temp the `record` closure fills, then a copy of the `m` real
/// rows back into `y`. Extracted so the three tiers stay byte-identical.
/// Whether `with_padded_dst` records a GEMM straight into its `y` (an Internal `dst` whose scratch
/// already holds `ceil(m/64)*64` rows) instead of a fresh padded temp.
pub(super) fn padded_dst_direct(graph: &Graph, dst: &TensorId, m: usize, out_f: usize) -> bool {
    let eb = graph.desc(*dst).dtype.dense_bytes(1).unwrap_or(4);
    let mpad = m.div_ceil(64) * 64;
    let need = mpad * out_f * eb;
    matches!(graph.tensors[dst.0 as usize].kind, TensorKind::Internal)
        && crate::adapter::alloc_scratch_bytes(&graph.tensors[dst.0 as usize].desc)
            .is_ok_and(|bytes| bytes >= need)
}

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
    transient: &mut Vec<Box<dyn Buffer>>,
    record: F,
) -> Result<()>
where
    F: FnOnce(&dyn Buffer) -> Result<()>,
{
    let eb = graph.desc(*dst).dtype.dense_bytes(1).unwrap_or(4);
    let mpad = m.div_ceil(64) * 64;
    let need = mpad * out_f * eb;
    let dst_padded = padded_dst_direct(graph, dst, m, out_f);
    // alloc_uninit: the copy reads only the m real rows, and the GEMM writes every one of them.
    let tmp = if dst_padded {
        None
    } else {
        Some(be_.alloc_uninit(need.max(4), BufferUsage::Activations)?)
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
