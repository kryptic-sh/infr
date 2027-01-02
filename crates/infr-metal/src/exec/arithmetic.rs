//! `run_op`'s arms for the ops that compute their output from their inputs by arithmetic.

use super::resident::SrowCache;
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
    // `hadamard_f32`); `dst` may be `x` (unpermuted), the kernel reading each block before writing.
    pub(super) fn hadamard(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let (x, signs, dst, rows, n, block, inverse, perm) = match *op {
            Op::Hadamard {
                x,
                signs,
                dst,
                rows,
                n,
                block,
                inverse,
            } => (x, signs, dst, rows, n, block, inverse, None),
            Op::HadamardPerm {
                x,
                signs,
                dst,
                rows,
                n,
                block,
                inverse,
                hd,
                nk,
                rep,
            } => (x, signs, dst, rows, n, block, inverse, Some((hd, nk, rep))),
            _ => unreachable!("`run_op` sends only a hadamard op here"),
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
        let (perm_hd, perm_nk, perm_rep) = perm.unwrap_or((0, 0, 0));
        let mut p = Vec::with_capacity(28);
        for w in [
            n as u32,
            block as u32,
            u32::from(inverse),
            blocks_u32,
            perm_hd,
            perm_nk,
            perm_rep,
        ] {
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

    pub(super) fn ssmax(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::Ssmax {
            x,
            s,
            b,
            dst,
            rows,
            n_head,
            head_dim,
            pos,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::Ssmax` here");
        };
        if g.desc(s).numel() < n_head as usize || g.desc(b).numel() < n_head as usize {
            return Err(Error::Backend(format!(
                "metal Op::Ssmax: s/b lengths ({}, {}) short of n_head {n_head}",
                g.desc(s).numel(),
                g.desc(b).numel()
            )));
        }
        let total = rows
            .checked_mul(n_head)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or_else(|| {
                Error::Backend(format!(
                    "metal Op::Ssmax: shape overflow ({rows} x {n_head} x {head_dim})"
                ))
            })?;
        let bd = self.dev_dst(r, dst, total as usize)?;
        if total == 0 {
            r.loc[dst.0 as usize] = Loc::Device;
            return Ok(());
        }
        let bx = self.ensure_device(r, x)?;
        let bs = self.weight_buf(s, CacheUse::NonLinear, g, bindings)?;
        let bb = self.weight_buf(b, CacheUse::NonLinear, g, bindings)?;
        let pos = match (r.dynpos, rows) {
            (Some(dp), 1) => dp,
            _ => pos,
        };
        let mut p = Vec::with_capacity(16);
        for w in [n_head, head_dim, total, pos] {
            p.extend_from_slice(&w.to_ne_bytes());
        }
        if let Some(posbuf) = r.posbuf.clone() {
            let pso = self.pipelines.get("ssmax_f32_dyn")?;
            self.encode_w(
                r,
                &pso,
                &[bx.as_ref(), bs.as_ref(), bb.as_ref(), &posbuf, bd.as_ref()],
                1 << 4,
                &p,
                total as usize,
            );
        } else {
            let pso = self.pipelines.get("ssmax_f32")?;
            self.encode_w(
                r,
                &pso,
                &[bx.as_ref(), bs.as_ref(), bb.as_ref(), bd.as_ref()],
                1 << 3,
                &p,
                total as usize,
            );
        }
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    fn unary_act(
        &self,
        r: &mut Resident,
        x: TensorId,
        dst: TensorId,
        n: u32,
        kern: &'static str,
    ) -> Result<()> {
        let n_u = n as usize;
        let bx = self.ensure_device(r, x)?;
        let bd = self.dev_dst(r, dst, n_u)?;
        let pso = self.pipelines.get(kern)?;
        self.encode_w(
            r,
            &pso,
            &[bx.as_ref(), bd.as_ref()],
            1 << 1,
            &n.to_ne_bytes(),
            n_u,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn silu(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let Op::Silu { x, dst, n } = *op else {
            unreachable!("`run_op` sends only `Op::Silu` here");
        };
        self.unary_act(cx.r, x, dst, n, "silu_f32")
    }

    pub(super) fn gelu(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let Op::Gelu { x, dst, n } = *op else {
            unreachable!("`run_op` sends only `Op::Gelu` here");
        };
        self.unary_act(cx.r, x, dst, n, "gelu_f32")
    }

    pub(super) fn gelu_erf(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let Op::GeluErf { x, dst, n } = *op else {
            unreachable!("`run_op` sends only `Op::GeluErf` here");
        };
        self.unary_act(cx.r, x, dst, n, "gelu_erf_f32")
    }

    pub(super) fn relu_squared(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let Op::ReluSquared { x, dst, n } = *op else {
            unreachable!("`run_op` sends only `Op::ReluSquared` here");
        };
        self.unary_act(cx.r, x, dst, n, "relu_squared_f32")
    }

    pub(super) fn xielu(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { r, .. } = cx;
        let Op::Xielu {
            x,
            dst,
            n,
            alpha_n,
            alpha_p,
            beta,
            eps,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::Xielu` here");
        };
        let n_u = n as usize;
        let bx = self.ensure_device(r, x)?;
        let bd = self.dev_dst(r, dst, n_u)?;
        let pso = self.pipelines.get("xielu_f32")?;
        let alpha_n_eff = beta + math::softplus(alpha_n);
        let alpha_p_eff = math::softplus(alpha_p);
        let mut p = Vec::with_capacity(20);
        p.extend_from_slice(&n.to_ne_bytes());
        p.extend_from_slice(&alpha_n_eff.to_ne_bytes());
        p.extend_from_slice(&alpha_p_eff.to_ne_bytes());
        p.extend_from_slice(&beta.to_ne_bytes());
        p.extend_from_slice(&eps.to_ne_bytes());
        self.encode_w(r, &pso, &[bx.as_ref(), bd.as_ref()], 1 << 1, &p, n_u);
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn gaussian_topk(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { r, .. } = cx;
        let Op::GaussianTopk {
            x,
            dst,
            rows,
            dim,
            std_mul,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::GaussianTopk` here");
        };
        if dim < 2 || !std_mul.is_finite() {
            return Err(Error::Backend(format!(
                "metal Op::GaussianTopk: dim ({dim}) must be >= 2 and std_mul ({std_mul}) must be finite"
            )));
        }
        let total = u32::try_from(u64::from(rows) * u64::from(dim)).map_err(|_| {
            Error::Backend(format!(
                "metal Op::GaussianTopk: shape overflow ({rows} x {dim})"
            ))
        })? as usize;
        let bx = self.ensure_device(r, x)?;
        let bd = self.dev_dst(r, dst, total)?;
        let pso = self.pipelines.get("gaussian_topk_f32")?;
        let mut p = Vec::with_capacity(12);
        p.extend_from_slice(&rows.to_ne_bytes());
        p.extend_from_slice(&dim.to_ne_bytes());
        p.extend_from_slice(&std_mul.to_ne_bytes());
        self.encode_tg_w(
            r,
            &pso,
            &[bx.as_ref(), bd.as_ref()],
            1 << 1,
            &p,
            (rows as usize) * 32,
            32,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn match_magnitude(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { r, .. } = cx;
        let Op::MatchMagnitude {
            x,
            target,
            dst,
            rows,
            dim,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::MatchMagnitude` here");
        };
        if dim == 0 {
            return Err(Error::Backend(
                "metal Op::MatchMagnitude: dim must be >= 1".into(),
            ));
        }
        let total = u32::try_from(u64::from(rows) * u64::from(dim)).map_err(|_| {
            Error::Backend(format!(
                "metal Op::MatchMagnitude: shape overflow ({rows} x {dim})"
            ))
        })? as usize;
        let bx = self.ensure_device(r, x)?;
        let bt = self.ensure_device(r, target)?;
        let bd = self.dev_dst(r, dst, total)?;
        let pso = self.pipelines.get("match_magnitude_f32")?;
        let mut p = Vec::with_capacity(8);
        p.extend_from_slice(&rows.to_ne_bytes());
        p.extend_from_slice(&dim.to_ne_bytes());
        self.encode_tg_w(
            r,
            &pso,
            &[bx.as_ref(), bt.as_ref(), bd.as_ref()],
            1 << 2,
            &p,
            (rows as usize) * 32,
            32,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn altup_predict(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { r, .. } = cx;
        let Op::AltupPredict {
            x,
            coefs,
            dst,
            rows,
            n_altup,
            n_embd,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::AltupPredict` here");
        };
        if n_altup == 0 || n_embd == 0 {
            return Err(Error::Backend(format!(
                "metal Op::AltupPredict: n_altup ({n_altup}) and n_embd ({n_embd}) must be >= 1"
            )));
        }
        let total = rows
            .checked_mul(n_altup)
            .and_then(|v| v.checked_mul(n_embd))
            .ok_or_else(|| {
                Error::Backend(format!(
                    "metal Op::AltupPredict: x size overflow ({rows} x {n_altup} x {n_embd})"
                ))
            })? as usize;
        rows.checked_mul(n_altup)
            .and_then(|v| v.checked_mul(n_altup))
            .ok_or_else(|| {
                Error::Backend(format!(
                    "metal Op::AltupPredict: coefs size overflow ({rows} x {n_altup} x {n_altup})"
                ))
            })?;
        let bx = self.ensure_device(r, x)?;
        let bc = self.ensure_device(r, coefs)?;
        let bd = self.dev_dst(r, dst, total)?;
        if n_altup > infr_core::graph::HYPER_CONNECT_MAX_MULT
            && (dst == x || Arc::ptr_eq(&bx, &bd) || bx.as_ptr() == bd.as_ptr())
        {
            return Err(Error::Unsupported(format!(
                "metal Op::AltupPredict: in-place dst == x requires n_altup ({n_altup}) <= {}",
                infr_core::graph::HYPER_CONNECT_MAX_MULT
            )));
        }
        let pso = self.pipelines.get("altup_predict_f32")?;
        let mut p = Vec::with_capacity(12);
        p.extend_from_slice(&rows.to_ne_bytes());
        p.extend_from_slice(&n_altup.to_ne_bytes());
        p.extend_from_slice(&n_embd.to_ne_bytes());
        self.encode_w(
            r,
            &pso,
            &[bx.as_ref(), bc.as_ref(), bd.as_ref()],
            1 << 2,
            &p,
            (rows as usize) * (n_embd as usize),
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
        let swiglu_clamp =
            policy::check_gated_clamp("GatedAct", act, swiglu_clamp).map_err(Error::Unsupported)?;
        let (rows, nff) = (rows as usize, nff as usize);
        let bg = self.ensure_device(r, gate)?;
        let bu = self.ensure_device(r, up)?;
        let bd = self.dev_dst(r, dst, rows * nff)?;
        let pso = self.pipelines.get("gatedact_f32")?;
        let act_code = policy::gated_act_code(act);
        let mut p = (rows as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(nff as u32).to_ne_bytes());
        p.extend_from_slice(&act_code.to_ne_bytes());
        p.extend_from_slice(&up_off.to_ne_bytes());
        p.extend_from_slice(&up_stride.to_ne_bytes());
        p.extend_from_slice(&gate_stride.to_ne_bytes());
        p.extend_from_slice(&gate_block_width.to_ne_bytes());
        let (clamp_mode, clamp_limit) = policy::gated_clamp_params(swiglu_clamp);
        p.extend_from_slice(&clamp_mode.to_ne_bytes());
        p.extend_from_slice(&clamp_limit.to_ne_bytes());
        let (p0, p1) = policy::gated_act_extra_params(act);
        p.extend_from_slice(&p0.to_ne_bytes());
        p.extend_from_slice(&p1.to_ne_bytes());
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

    // `GatedAct` over one [rows, 2*nff] input holding gate then up: what the runner emits for
    // the fused weight upload (`Capabilities::combined_gu`).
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
        let swiglu_clamp = policy::check_gated_clamp("GatedActFused", act, swiglu_clamp)
            .map_err(Error::Unsupported)?;
        let (rows, nff) = (rows as usize, nff as usize);
        let bg = self.ensure_device(r, gu)?;
        let bd = self.dev_dst(r, dst, rows * nff)?;
        let act_code = policy::gated_act_code(act);
        let mut p = (rows as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(nff as u32).to_ne_bytes());
        p.extend_from_slice(&act_code.to_ne_bytes());
        p.extend_from_slice(&0u32.to_ne_bytes()); // up_off: unused by the fused form
        let (clamp_mode, clamp_limit) = policy::gated_clamp_params(swiglu_clamp);
        p.extend_from_slice(&clamp_mode.to_ne_bytes());
        p.extend_from_slice(&clamp_limit.to_ne_bytes());
        let (p0, p1) = policy::gated_act_extra_params(act);
        p.extend_from_slice(&p0.to_ne_bytes());
        p.extend_from_slice(&p1.to_ne_bytes());
        let srow_pso = (rows >= 32
            && r.tape.is_none()
            && self.next_linear_reads_srow(cx.g, cx.idx, dst, rows, nff))
        .then(|| self.pipelines.get("gatedactfused_srow_f32").ok())
        .flatten()
        .filter(|pl| pl.max_total_threads_per_threadgroup() >= 256);
        if let Some(pso) = srow_pso {
            let srow = self.scratch_buf(rows, 27)?;
            self.encode_tg_w(
                r,
                &pso,
                &[bg.as_ref(), bd.as_ref(), srow.as_ref()],
                (1 << 1) | (1 << 2),
                &p,
                rows * 256,
                256,
            );
            r.srow_cache = Some(SrowCache {
                src: bd.clone(),
                m: rows,
                k: nff,
                srow,
            });
        } else {
            let pso = self.pipelines.get("gatedactfused_f32")?;
            self.encode_w(r, &pso, &[bg.as_ref(), bd.as_ref()], 1 << 1, &p, rows * nff);
        }
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }
}
