//! `run_op`'s arms for the elementwise, copy and gather ops.

use super::*;

impl MetalBackend {
    pub(super) fn add(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { r, .. } = cx;
        let Op::Add { a, b, dst, n } = *op else {
            unreachable!("`run_op` sends only `Op::Add` here");
        };
        let n = n as usize;
        let ba = self.ensure_device(r, a)?;
        let bb = self.ensure_device(r, b)?;
        let bd = self.dev_dst(r, dst, n)?;
        let pso = self.pipelines.get("add_f32")?;
        self.encode_w(
            r,
            &pso,
            &[ba.as_ref(), bb.as_ref(), bd.as_ref()],
            1 << 2,
            &(n as u32).to_ne_bytes(),
            n,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    // Broadcast bias add (Qwen2 q/k/v `Wx + b`): `dst[i] = x[i] + bias[i % n]` over rows*n
    // elements. `bias` is a bound weight (f32); dst-write-mask 1<<2 for the replay barriers.
    pub(super) fn add_bias(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::AddBias {
            x,
            bias,
            dst,
            rows,
            n,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::AddBias` here");
        };
        let (rows, n) = (rows as usize, n as usize);
        let total = rows * n;
        let bx = self.ensure_device(r, x)?;
        let bb = self.weight_buf(bias, CacheUse::NonLinear, g, bindings)?;
        let bd = self.dev_dst(r, dst, total)?;
        let pso = self.pipelines.get("add_bias_f32")?;
        let mut p = (n as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(total as u32).to_ne_bytes());
        self.encode_w(
            r,
            &pso,
            &[bx.as_ref(), bb.as_ref(), bd.as_ref()],
            1 << 2,
            &p,
            total,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn scale(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { r, .. } = cx;
        let Op::Scale { x, dst, s, n } = *op else {
            unreachable!("`run_op` sends only `Op::Scale` here");
        };
        let n = n as usize;
        let bx = self.ensure_device(r, x)?;
        let bd = self.dev_dst(r, dst, n)?;
        let pso = self.pipelines.get("scale_f32")?;
        let mut p = s.to_ne_bytes().to_vec();
        p.extend_from_slice(&(n as u32).to_ne_bytes());
        self.encode_w(r, &pso, &[bx.as_ref(), bd.as_ref()], 1 << 1, &p, n);
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    // Broadcast multiply: the length-`n` `vec` scales every one of `rows` rows
    // (diffusion-gemma's router input scale — the multiplicative twin of `AddBias`).
    pub(super) fn mul_vec(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::MulVec {
            x,
            vec,
            dst,
            rows,
            n,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::MulVec` here");
        };
        let (rows, n) = (rows as usize, n as usize);
        let total = rows * n;
        let bx = self.ensure_device(r, x)?;
        let bv = self.weight_buf(vec, CacheUse::NonLinear, g, bindings)?;
        let bd = self.dev_dst(r, dst, total)?;
        let pso = self.pipelines.get("mul_vec_f32")?;
        let mut p = (n as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(total as u32).to_ne_bytes());
        self.encode_w(
            r,
            &pso,
            &[bx.as_ref(), bv.as_ref(), bd.as_ref()],
            1 << 2,
            &p,
            total,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    // Prism's block Walsh-Hadamard transform: one 256-thread threadgroup per block (see
    // `hadamard_f32`); `dst` may be `x`, the kernel reading each block before writing it.
    pub(super) fn hadamard(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::Hadamard {
            x,
            signs,
            dst,
            rows,
            n,
            block,
            inverse,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::Hadamard` here");
        };
        infr_core::graph::check_hadamard(g, op)
            .map_err(|e| Error::Unsupported(format!("metal {e}")))?;
        let (rows, n, block) = (rows as usize, n as usize, block as usize);
        let blocks = rows * n / block;
        let blocks_u32 = u32::try_from(blocks).map_err(|_| {
            Error::Unsupported(format!(
                "metal Op::Hadamard: {blocks} blocks exceed hadamard_f32's u32 index"
            ))
        })?;
        let bx = self.ensure_device(r, x)?;
        let bs = self.weight_buf(signs, CacheUse::NonLinear, g, bindings)?;
        let bd = self.dev_dst(r, dst, rows * n)?;
        const TG: usize = 256;
        let pso = self.pipelines.get("hadamard_f32")?;
        // The kernel assumes its full threadgroup; a pipeline capped lower would skip
        // elements silently, and there is no narrower tier to degrade to.
        if (pso.max_total_threads_per_threadgroup() as usize) < TG {
            return Err(Error::Unsupported(format!(
                "metal Op::Hadamard: hadamard_f32 allows {} threads per threadgroup, \
                 the kernel needs {TG}",
                pso.max_total_threads_per_threadgroup()
            )));
        }
        let mut p = Vec::with_capacity(16);
        for w in [n as u32, block as u32, u32::from(inverse), blocks_u32] {
            p.extend_from_slice(&w.to_ne_bytes());
        }
        self.encode_tg_w(
            r,
            &pso,
            &[bx.as_ref(), bs.as_ref(), bd.as_ref()],
            1 << 2,
            &p,
            blocks * TG,
            TG,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn softcap(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { r, .. } = cx;
        let Op::Softcap { x, dst, cap, n } = *op else {
            unreachable!("`run_op` sends only `Op::Softcap` here");
        };
        let n = n as usize;
        let bx = self.ensure_device(r, x)?;
        let bd = self.dev_dst(r, dst, n)?;
        let pso = self.pipelines.get("softcap_f32")?;
        let mut p = cap.to_ne_bytes().to_vec();
        p.extend_from_slice(&(n as u32).to_ne_bytes());
        self.encode(r, &pso, &[bx.as_ref(), bd.as_ref()], &p, n);
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    // GPU embed gather: `dst[r, :] = dequant(table[ids[r], :]) * scale` — the table's
    // RAW GGUF bytes are bound as-is (the kernels reuse linear_decode.metal's DEC16_* native
    // decode, no host repack, no dequant cache). One simdgroup per row.
    //
    // Covered formats: F16, BF16, Q8_0, Q4_0, Q5_0, Q4_K, Q6_K, IQ4_NL, IQ4_XS — every
    // dtype with a native 16-block decode in the MSL library. The runner gates gpu_embed
    // on the SHARED format list (infr_core::tensor::embed_gather_supported), which is
    // wider (Q4_1/Q5_1/Q2_K/Q3_K/Q5_K have factored-only Metal decode): those return
    // Unsupported here and fail loudly rather than silently gathering garbage.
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
        let mut p = rows.to_ne_bytes().to_vec();
        p.extend_from_slice(&ne.to_ne_bytes());
        p.extend_from_slice(&scale.to_ne_bytes());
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

    pub(super) fn gated_act(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { r, .. } = cx;
        let Op::GatedAct {
            gate,
            up,
            dst,
            rows,
            nff,
            act,
            up_off,
            up_stride,
            gate_stride,
            gate_block_width,
            swiglu_clamp,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::GatedAct` here");
        };
        if swiglu_clamp.is_some() && matches!(act, infr_core::graph::Activation::Sigmoid) {
            return Err(Error::Unsupported(
                "metal backend: Op::GatedAct swiglu_clamp needs a gated SiLU/GELU".into(),
            ));
        }
        let (rows, nff) = (rows as usize, nff as usize);
        let bg = self.ensure_device(r, gate)?;
        let bu = self.ensure_device(r, up)?;
        let bd = self.dev_dst(r, dst, rows * nff)?;
        let pso = self.pipelines.get("gatedact_f32")?;
        let act_code: u32 = match act {
            infr_core::graph::Activation::Silu => 0,
            infr_core::graph::Activation::Sigmoid => 2,
            infr_core::graph::Activation::Gelu => 1,
        };
        let mut p = (rows as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(nff as u32).to_ne_bytes());
        p.extend_from_slice(&act_code.to_ne_bytes());
        p.extend_from_slice(&up_off.to_ne_bytes());
        p.extend_from_slice(&up_stride.to_ne_bytes());
        p.extend_from_slice(&gate_stride.to_ne_bytes());
        p.extend_from_slice(&gate_block_width.to_ne_bytes());
        p.extend_from_slice(&u32::from(swiglu_clamp.is_some()).to_ne_bytes());
        p.extend_from_slice(&swiglu_clamp.unwrap_or(0.0).to_ne_bytes());
        self.encode_w(
            r,
            &pso,
            &[bg.as_ref(), bu.as_ref(), bd.as_ref()],
            1 << 2,
            &p,
            rows * nff,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    // Only produced when `Capabilities::combined_gu` is set — Metal leaves it false (the
    // reference backend keeps the separate gate/up form), so this arm is unreachable.
    pub(super) fn gated_act_fused(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { r, .. } = cx;
        let Op::GatedActFused {
            gu,
            dst,
            rows,
            nff,
            act,
            swiglu_clamp,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::GatedActFused` here");
        };
        if swiglu_clamp.is_some() && matches!(act, infr_core::graph::Activation::Sigmoid) {
            return Err(Error::Unsupported(
                "metal backend: Op::GatedActFused swiglu_clamp needs a gated SiLU/GELU".into(),
            ));
        }
        let (rows, nff) = (rows as usize, nff as usize);
        let bg = self.ensure_device(r, gu)?;
        let bd = self.dev_dst(r, dst, rows * nff)?;
        let pso = self.pipelines.get("gatedactfused_f32")?;
        let act_code: u32 = match act {
            infr_core::graph::Activation::Silu => 0,
            infr_core::graph::Activation::Gelu => 1,
            infr_core::graph::Activation::Sigmoid => 2,
        };
        let mut p = (rows as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(nff as u32).to_ne_bytes());
        p.extend_from_slice(&act_code.to_ne_bytes());
        p.extend_from_slice(&0u32.to_ne_bytes()); // up_off: unused by the fused form
        p.extend_from_slice(&u32::from(swiglu_clamp.is_some()).to_ne_bytes());
        p.extend_from_slice(&swiglu_clamp.unwrap_or(0.0).to_ne_bytes());
        self.encode_w(r, &pso, &[bg.as_ref(), bd.as_ref()], 1 << 1, &p, rows * nff);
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
        // on this backend regardless, because the DEVICE `Op::MoeFfn` path asserts
        // `MoeGating::Softmax` and V4's gating is mandatory `SqrtSoftplus` (see
        // `docs/backlog.md` § B-DSV4-HASH). Implementing the gather alone would move the
        // failure one op later without making anything work, so it refuses HERE, by name.
        Err(Error::Unsupported(
            "Metal Op::GatherI32 (DeepSeek V4 ffn_gate_tid2eid hash routing) not \
             implemented — Metal's device MoE path refuses V4's sqrt-softplus gating too"
                .into(),
        ))
    }
}
