//! `run_op`'s arms for the ops that move values into a destination: the embedding gather and
//! the copies.

use super::*;
use crate::MetalBuffer;
use embed_kernels::{embed_transpose_supported, metal_embed_transpose_kern};
use infr_core::graph::check_embed_transpose;

impl MetalBackend {
    // GPU embed gather: `dst[r, :] = dequant(table[ids[r], :]) * scale` — the table's
    // RAW GGUF bytes are bound as-is (the kernels reuse linear_decode.metal's DEC16_* native
    // decode, no host repack, no dequant cache). One simdgroup per row.
    //
    // `metal_embed_gather_kern` names the formats with a kernel. The runner gates gpu_embed on
    // the shared list (`infr_core::tensor::embed_gather_supported`), which also holds formats
    // without one: those return Unsupported here rather than gathering garbage.
    //
    // `ids` stays in its bound raw-I32 buffer. That buffer is stable across per-token
    // replay, and its bytes also match the uint token ID written by Argmax/Sample when
    // the runner aliases sampler output to the next gather input.
    pub(super) fn embed_gather(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::EmbedGather {
            ids,
            table,
            dst,
            rows,
            ne,
            scale,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::EmbedGather` here");
        };
        let dt = g.desc(table).dtype;
        let kern = metal_embed_gather_kern(dt).ok_or_else(|| {
            Error::Unsupported(format!(
                "Metal Op::EmbedGather: no native gather kernel for {dt:?}"
            ))
        })?;
        let (rows_u, ne_u) = (rows as usize, ne as usize);
        let bt = metal_buf(bindings.get(table).expect("metal backend: unbound Weight"));
        let bi = metal_buf(bindings.get(ids).expect("metal backend: unbound token IDs"));
        let bd = self.dev_dst(r, dst, rows_u * ne_u)?;
        let pso = self.pipelines.get(kern)?;
        let n_rows = g.desc(table).numel().checked_div(ne_u).unwrap_or(0) as u32;
        let mut p = rows.to_ne_bytes().to_vec();
        p.extend_from_slice(&ne.to_ne_bytes());
        p.extend_from_slice(&scale.to_ne_bytes());
        p.extend_from_slice(&n_rows.to_ne_bytes());
        self.encode_tg_w(
            r,
            &pso,
            &[&bt.raw, &bi.raw, bd.as_ref()],
            1 << 2,
            &p,
            rows_u * 32,
            32,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    /// Whether [`Self::transpose_embedding`] takes this table: see `embed_transpose_supported`,
    /// and its kernel's pipeline builds on this device.
    pub(crate) fn embed_transpose_ready(&self, dt: DType, ne: usize, vocab: usize) -> bool {
        embed_transpose_supported(dt, ne, vocab)
            && metal_embed_transpose_kern(dt).is_some_and(|kern| self.pipelines.get(kern).is_ok())
    }

    /// `dst[e, v] = f16(table[v, e])` for the `[vocab, ne]` table of `dt`, in one dispatch that is
    /// waited for. The caller holds `MetalBackend::access`.
    pub(crate) fn transpose_embedding(
        &self,
        table: &MetalBuffer,
        dt: DType,
        dst: &MetalBuffer,
        ne: usize,
        vocab: usize,
    ) -> Result<()> {
        let refuse = |m: String| Error::Backend(format!("metal backend: {m}"));
        let (block_elems, block_bytes) = infr_gguf::block_layout(dt);
        let table_numel = (table.len / block_bytes.max(1)) * block_elems;
        check_embed_transpose(dt, table_numel, DType::F16, dst.len / 2, ne, vocab)
            .map_err(refuse)?;
        let kern = metal_embed_transpose_kern(dt)
            .filter(|_| embed_transpose_supported(dt, ne, vocab))
            .ok_or_else(|| {
                refuse(format!(
                    "embed_transpose: no kernel for {vocab}×{ne} {dt:?}"
                ))
            })?;
        let pso = self.pipelines.get(kern)?;
        let mut p = (vocab as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(ne as u32).to_ne_bytes());
        self.dispatch(&pso, &[&table.raw, &dst.raw], &p, vocab * (ne / 16))
    }

    // Pure data movement, ON-DEVICE (the rows=1 case of `copy_strided_f32`): the prefill
    // graph extracts the last row's hidden state for the LM head with a Copy, and a host
    // copy here forced a readback + a command-buffer break every prefill chunk.
    pub(super) fn copy(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { r, .. } = cx;
        let Op::Copy {
            src,
            src_off,
            dst,
            dst_off,
            n,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::Copy` here");
        };
        let bs = self.ensure_device(r, src)?;
        let bd = self.ensure_device(r, dst)?;
        let mut p = src_off.to_ne_bytes().to_vec();
        p.extend_from_slice(&0u32.to_ne_bytes()); // src_stride (unused at rows=1)
        p.extend_from_slice(&dst_off.to_ne_bytes());
        p.extend_from_slice(&0u32.to_ne_bytes()); // dst_stride
        p.extend_from_slice(&1u32.to_ne_bytes()); // rows
        p.extend_from_slice(&n.to_ne_bytes());
        let pso = self.pipelines.get("copy_strided_f32")?;
        self.encode_w(r, &pso, &[bs.as_ref(), bd.as_ref()], 1 << 1, &p, n as usize);
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    // On-device: the fused-QKV prefill emits one of these per projection right after the
    // wide GEMM — a host copy would round-trip the [m, qkv] activation mid-forward.
    pub(super) fn copy_strided(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { r, .. } = cx;
        let Op::CopyStrided {
            src,
            src_off,
            src_stride,
            dst,
            dst_off,
            dst_stride,
            rows,
            n,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::CopyStrided` here");
        };
        let bs = self.ensure_device(r, src)?;
        // The strided write may cover only part of dst — bring the rest along.
        let bd = self.ensure_device(r, dst)?;
        let mut p = src_off.to_ne_bytes().to_vec();
        p.extend_from_slice(&src_stride.to_ne_bytes());
        p.extend_from_slice(&dst_off.to_ne_bytes());
        p.extend_from_slice(&dst_stride.to_ne_bytes());
        p.extend_from_slice(&rows.to_ne_bytes());
        p.extend_from_slice(&n.to_ne_bytes());
        let pso = self.pipelines.get("copy_strided_f32")?;
        self.encode(
            r,
            &pso,
            &[bs.as_ref(), bd.as_ref()],
            &p,
            rows as usize * n as usize,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn gather_i32(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::GatherI32 {
            ids,
            table,
            dst,
            rows,
            ne,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::GatherI32` here");
        };
        let dt = g.desc(table).dtype;
        if dt != DType::I32 {
            return Err(Error::Unsupported(format!(
                "metal Op::GatherI32: table must be I32, got {dt:?}"
            )));
        }
        if ids == dst || table == dst {
            return Err(Error::Backend(
                "metal Op::GatherI32: dst must not alias ids or table".into(),
            ));
        }
        let total = rows.checked_mul(ne).ok_or_else(|| {
            Error::Backend(format!(
                "metal Op::GatherI32: shape overflow ({rows} x {ne})"
            ))
        })? as usize;
        if g.desc(ids).numel() < rows as usize {
            return Err(Error::Backend(format!(
                "metal Op::GatherI32: ids holds {} entries, need {rows}",
                g.desc(ids).numel()
            )));
        }
        if g.desc(dst).numel() < total {
            return Err(Error::Backend(format!(
                "metal Op::GatherI32: dst holds {} entries, need {total}",
                g.desc(dst).numel()
            )));
        }
        let bd = self.dev_dst(r, dst, total)?;
        if total == 0 {
            r.loc[dst.0 as usize] = Loc::Device;
            return Ok(());
        }
        let bt = metal_buf(
            bindings
                .get(table)
                .ok_or_else(|| Error::Backend("metal Op::GatherI32: unbound table".into()))?,
        );
        let bi = self.ensure_device_i32(r, g, bindings, ids)?;
        let n_rows_usize = g.desc(table).numel() / (ne as usize);
        let n_rows = u32::try_from(n_rows_usize).map_err(|_| {
            Error::Backend(format!(
                "metal Op::GatherI32: table row count {n_rows_usize} exceeds u32"
            ))
        })?;
        let mut p = Vec::with_capacity(12);
        for w in [rows, ne, n_rows] {
            p.extend_from_slice(&w.to_ne_bytes());
        }
        let pso = self.pipelines.get("gather_i32")?;
        self.encode_w(
            r,
            &pso,
            &[&bt.raw, bi.as_ref(), bd.as_ref()],
            1 << 2,
            &p,
            total,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }
}
