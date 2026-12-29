//! `run_op`'s arms for the ops that move values into a destination: the embedding gather and
//! the copies.

use super::*;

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

    pub(super) fn gather_i32(&self) -> Result<()> {
        // DeepSeek V4's hash-routing gather (`ffn_gate_tid2eid` by token id) — CPU +
        // Vulkan only. No Metal kernel, and no host arm either: a V4 MoE layer cannot run
        // on this backend regardless, because `Op::MoeFfn` refuses any gating but
        // `MoeGating::Softmax` with an error and V4's gating is mandatory `SqrtSoftplus` (see
        // `docs/backlog/dsv4-hash-moe-clamp.md`. Implementing the gather alone would move the
        // failure one op later without making anything work, so it refuses HERE, by name.
        Err(Error::Unsupported(
            "Metal Op::GatherI32 (DeepSeek V4 ffn_gate_tid2eid hash routing) not \
             implemented — Metal's device MoE path refuses V4's sqrt-softplus gating too"
                .into(),
        ))
    }
}
