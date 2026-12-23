//! `lower_op`'s arms for the row gathers by token id.

use super::*;

pub(in crate::adapter) fn embed_gather(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { graph, rec, .. } = cx;
    let Op::EmbedGather {
        ids,
        table,
        dst,
        rows,
        ne,
        scale,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::EmbedGather` here");
    };
    let dt = graph.desc(*table).dtype;
    rec.embed_gather(
        dt,
        r(*table)?,
        r(*ids)?,
        r(*dst)?,
        *rows as usize,
        *ne as usize,
        *scale,
    )?;
    Ok(())
}

pub(in crate::adapter) fn gather_i32(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { graph, rec, .. } = cx;
    let Op::GatherI32 {
        ids,
        table,
        dst,
        rows,
        ne,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::GatherI32` here");
    };
    let dt = graph.desc(*table).dtype;
    if dt != infr_core::DType::I32 {
        return Err(be(format!(
            "vulkan adapter: Op::GatherI32 copies integers verbatim — its table must be \
             I32, got {dt:?}"
        )));
    }
    rec.gather_i32(r(*table)?, r(*ids)?, r(*dst)?, *rows as usize, *ne as usize);
    Ok(())
}
