//! `run_op`'s arms for the norms, softmax, RoPE and the hyper-connection mixes.

use super::resident::SrowCache;
use super::*;

/// Which softmax path a device can run. `softmax_wide_f32` needs its full 256-lane threadgroup for
/// the cross-lane max/sum reductions; `encode_tg_w` silently clamps the launch to the pipeline cap,
/// so on a capacity-capped device (CI paravirtual) the wide kernel would reduce over `red[8]` slots
/// its <256 launched lanes never wrote. When the 256-wide group doesn't fit, compute the softmax on
/// the host instead of silently returning garbage.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum SoftmaxTier {
    Wide,
    HostScalar,
}

pub(super) fn softmax_tier(cap: usize) -> SoftmaxTier {
    if cap >= 256 {
        SoftmaxTier::Wide
    } else {
        SoftmaxTier::HostScalar
    }
}

/// Row ceiling that keeps `Op::RmsNorm` on the 8-simdgroup-per-row
/// `rmsnorm_vec4_f32` / `rmsnorm_wide_f32` kernels for wide rows.
const RMSNORM_WIDE_MAX_ROWS: usize = 32;

/// Smallest hidden width measured for 5..=32 rows; narrower norms keep the
/// 4-row limit.
const RMSNORM_WIDE_MIN_DIM: usize = 1152;

pub(super) fn prefer_rmsnorm_vec4(rows: usize, dim: usize) -> bool {
    rows <= RMSNORM_WIDE_MAX_ROWS && dim >= 2048 && dim.is_multiple_of(4)
}

pub(super) fn prefer_rmsnorm_wide(rows: usize, dim: usize) -> bool {
    rows <= 4 || (rows <= RMSNORM_WIDE_MAX_ROWS && dim >= RMSNORM_WIDE_MIN_DIM)
}

/// The bound f16 KV cache a fused rope kernel writes directly instead of its scratch `dst`,
/// with the ring row destination the absorbed `WriteKv` uses.
struct FusedKvWrite {
    cache: Arc<MtlBuffer>,
    row_stride: u32,
    write_pos: u32,
    dynamic_pos: bool,
    cap_rows: u32,
}

fn fused_kv_cache(
    g: &infr_core::graph::Graph,
    bindings: &Bindings,
    r: &Resident,
    idx: usize,
    fused: Option<infr_core::fusion::KvWrite>,
    rows: usize,
) -> Result<Option<FusedKvWrite>> {
    let Some(infr_core::fusion::KvWrite::Rope { cache, .. }) = fused else {
        return Ok(None);
    };
    let desc = g.desc(cache);
    if !matches!(desc.dtype, DType::F16) {
        return Err(Error::Unsupported(format!(
            "metal fused KV write: cache {} is {:?}, not f16",
            cache.0, desc.dtype
        )));
    }
    let Some(Op::WriteKv {
        pos, row_stride, ..
    }) = g.ops.get(idx + 1)
    else {
        unreachable!("`plan_kv_write` fuses only a following `Op::WriteKv`")
    };
    let (row_stride, mut pos) = (*row_stride as usize, *pos as usize);
    if let (Some(dp), 1) = (r.dynpos, rows) {
        pos = dp as usize;
    }
    let cap_rows = desc.numel() / row_stride.max(1);
    let dynamic_pos = r.posbuf.is_some();
    super::kv_write::check_kv_write(desc.numel(), rows, row_stride, pos, dynamic_pos)
        .map_err(Error::Unsupported)?;
    let buf = bindings
        .get(cache)
        .expect("metal backend: unbound KV cache");
    Ok(Some(FusedKvWrite {
        cache: Arc::new(metal_buf(buf).raw.clone()),
        row_stride: row_stride as u32,
        write_pos: (pos % cap_rows.max(1)) as u32,
        dynamic_pos,
        cap_rows: cap_rows as u32,
    }))
}

/// Refuse a stream count wider than the fixed-size private array `hyper_mix_f32` holds a token's
/// mixing matrix in (`HC_MAX*HC_MAX` floats). The kernel cannot bounds-check itself, so the
/// refusal has to happen before the encode. See `infr_core::graph::HYPER_CONNECT_MAX_MULT`.
fn hyper_check_hc(hc: u32, what: &str) -> Result<()> {
    let max = infr_core::graph::HYPER_CONNECT_MAX_MULT;
    if hc < 1 || hc > max {
        return Err(Error::Unsupported(format!(
            "{what}: hc_mult {hc} outside the supported 1..={max} (every shipped DeepSeek V4 \
             config uses 4)"
        )));
    }
    Ok(())
}

impl MetalBackend {
    pub(super) fn act_quant(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { r, .. } = cx;
        let Op::ActQuant { x, dst, rows, dim } = *op else {
            unreachable!("`run_op` sends only `Op::ActQuant` here");
        };
        let (rows, dim) = (rows as usize, dim as usize);
        let bx = self.ensure_device(r, x)?;
        let bd = self.dev_dst(r, dst, rows * dim)?;
        let wide_pso = (rows <= 4)
            .then(|| self.pipelines.get("act_quant_wide_f32").ok())
            .flatten()
            .filter(|pl| pl.max_total_threads_per_threadgroup() >= 256);
        let wide = wide_pso.is_some();
        let pso = match wide_pso {
            Some(pl) => pl,
            None => self.pipelines.get("act_quant_f32")?,
        };
        let mut p = (rows as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(dim as u32).to_ne_bytes());
        let tgw = if wide { 256 } else { 32 };
        self.encode_tg_w(
            r,
            &pso,
            &[bx.as_ref(), bd.as_ref()],
            1 << 1,
            &p,
            rows * tgw,
            tgw,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn rmsnorm(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::RmsNorm {
            x,
            weight,
            dst,
            rows,
            dim,
            eps,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::RmsNorm` here");
        };
        let (rows, dim) = (rows as usize, dim as usize);
        let bx = self.ensure_device(r, x)?;
        let bw = self.weight_buf(weight, CacheUse::NonLinear, g, bindings)?;
        let bd = self.dev_dst(r, dst, rows * dim)?;
        // Up to `RMSNORM_WIDE_MAX_ROWS`: the WIDE/vec4 kernels — 8 simdgroups per row;
        // the 32-lane form is latency-bound on dim/32 serial loads and underfills the GPU
        // at small batch sizes. Larger prefills keep one simdgroup per row.
        // Fetch each wide candidate PSO once and reuse it for the dispatch (the cap read
        // and the launch shared two lookups before). `.ok().filter(cap)` reproduces the
        // old `get(..).map(cap>=256).unwrap_or(false)` — a get error or a sub-cap pipeline
        // both degrade to the next tier, never propagate.
        let vec4_pso = (self.metal().rmsnorm_vec4 && prefer_rmsnorm_vec4(rows, dim))
            .then(|| self.pipelines.get("rmsnorm_vec4_f32").ok())
            .flatten()
            .filter(|pl| pl.max_total_threads_per_threadgroup() >= 256);
        let wide_pso = prefer_rmsnorm_wide(rows, dim)
            .then(|| self.pipelines.get("rmsnorm_wide_f32").ok())
            .flatten()
            .filter(|pl| pl.max_total_threads_per_threadgroup() >= 256);
        let vec4 = vec4_pso.is_some();
        let wide = wide_pso.is_some();
        let mut p = (rows as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(dim as u32).to_ne_bytes());
        p.extend_from_slice(&eps.to_ne_bytes());
        if rows > 0
            && !vec4
            && !wide
            && r.tape.is_none()
            && self.next_linear_reads_srow(cx.g, cx.idx, dst, rows, dim)
        {
            let srow = self.scratch_buf(rows, 27)?;
            let pso = self.pipelines.get("rmsnorm_srow_f32")?;
            self.encode_tg_w(
                r,
                &pso,
                &[bx.as_ref(), bw.as_ref(), bd.as_ref(), srow.as_ref()],
                (1 << 2) | (1 << 3),
                &p,
                rows * 32,
                32,
            );
            r.srow_cache = Some(SrowCache {
                src: bd.clone(),
                m: rows,
                k: dim,
                srow,
            });
        } else {
            let pso = if let Some(pl) = vec4_pso {
                pl
            } else if let Some(pl) = wide_pso {
                pl
            } else {
                self.pipelines.get("rmsnorm_f32")?
            };
            let tgw = if vec4 || wide { 256 } else { 32 };
            self.encode_tg_w(
                r,
                &pso,
                &[bx.as_ref(), bw.as_ref(), bd.as_ref()],
                1 << 2,
                &p,
                rows * tgw,
                tgw,
            );
        }
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn rmsnorm_add(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::RmsNormAdd {
            x,
            weight,
            dst,
            rows,
            dim,
            eps,
            scale,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::RmsNormAdd` here");
        };
        let (rows, dim) = (rows as usize, dim as usize);
        let n = rows * dim;
        let bx = self.ensure_device(r, x)?;
        let bw = self.weight_buf(weight, CacheUse::NonLinear, g, bindings)?;
        // dst is in/out: keep any device value, and otherwise load the host mirror (which for a
        // direct-bound Input or Output may also already have a buffer).
        let i = dst.0 as usize;
        let reuse = r.dev[i]
            .as_ref()
            .is_some_and(|b| b.length() as usize >= n * 4);
        if r.loc[i] == Loc::Host {
            if r.vals[i].len() < n {
                return Err(Error::Backend(format!(
                    "metal Op::RmsNormAdd: tensor {} has {} elements, need {n}",
                    dst.0,
                    r.vals[i].len()
                )));
            }
            if reuse {
                let b = r.dev[i].as_ref().expect("reuse implies a buffer");
                let src: &[u8] = bytemuck::cast_slice(&r.vals[i][..n]);
                // SAFETY: every `MetalBuffer` is `StorageModeShared` (its only constructor,
                // `new_shared_buffer`, requests that mode) and page-aligned, so `contents()` is
                // CPU-visible. `src` is the host mirror, not a view of `b`, and `b` holds at
                // least `n * 4` bytes (`reuse` above). `Loc::Host` means no in-flight encoder
                // references `b`: a device write marks the tensor `Loc::Device`, `ensure_host`
                // flushes and waits before clearing it, and a host-computed dst has no pending
                // device write.
                unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr(), b.contents() as *mut u8, src.len());
                }
            } else {
                r.dev[i] = Some(Arc::new(self.f32_buf(&r.vals[i])?));
            }
        }
        let bd = self.dev_dst(r, dst, n)?;
        let pso = self.pipelines.get("rmsnorm_add_f32")?;
        let mut p = (rows as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(dim as u32).to_ne_bytes());
        p.extend_from_slice(&eps.to_ne_bytes());
        p.extend_from_slice(&scale.to_ne_bytes());
        self.encode_tg_w(
            r,
            &pso,
            &[bx.as_ref(), bw.as_ref(), bd.as_ref()],
            1 << 2,
            &p,
            rows * 32,
            32,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    // Mean-centred LayerNorm (deepseek32's `indexer_k_norm`) — the family's one non-RMS
    // norm. One simdgroup per row, same launch shape as the 32-lane `rmsnorm_f32`; no
    // wide/vec4 twin, since no model path emits this op on a decode-shaped row yet.
    pub(super) fn layernorm(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::LayerNorm {
            x,
            weight,
            bias,
            dst,
            rows,
            dim,
            eps,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::LayerNorm` here");
        };
        let (rows, dim) = (rows as usize, dim as usize);
        let bx = self.ensure_device(r, x)?;
        let bw = self.weight_buf(weight, CacheUse::NonLinear, g, bindings)?;
        let bb = self.weight_buf(bias, CacheUse::NonLinear, g, bindings)?;
        let bd = self.dev_dst(r, dst, rows * dim)?;
        let pso = self.pipelines.get("layernorm_f32")?;
        let mut p = (rows as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(dim as u32).to_ne_bytes());
        p.extend_from_slice(&eps.to_ne_bytes());
        self.encode_tg_w(
            r,
            &pso,
            &[bx.as_ref(), bw.as_ref(), bb.as_ref(), bd.as_ref()],
            1 << 3,
            &p,
            rows * 32,
            32,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    // Row-wise softmax (diffusion-gemma's in-graph self-conditioning — see
    // docs/models/diffusion-gemma.md). UNVERIFIED on real Metal hardware — added blind,
    // mirroring `softmax.comp` (see that shader's doc + `softmax_wide_f32`'s doc).
    pub(super) fn softmax(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, r, .. } = cx;
        let Op::Softmax {
            x,
            dst,
            rows,
            dim,
            mut scale,
            scale_buf,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::Softmax` here");
        };
        policy::check_implemented_fields(op).map_err(Error::Unsupported)?;
        let (rows, dim) = (rows as usize, dim as usize);
        // Gate on the wide kernel's threadgroup cap (see `softmax_tier`); fall back to a
        // per-row host scalar softmax — bit-for-bit the `softmax_wide_f32` math (max over
        // x*scale, sum exp(x*scale - m0), divide) — when the 256-wide group doesn't fit.
        let wide_pso = self.pipelines.get("softmax_wide_f32").ok();
        let cap = wide_pso
            .as_ref()
            .map_or(0, |pl| pl.max_total_threads_per_threadgroup() as usize);
        if let (SoftmaxTier::Wide, Some(pso)) = (softmax_tier(cap), &wide_pso) {
            let bx = self.ensure_device(r, x)?;
            let bsb = scale_buf.map(|sb| self.ensure_device(r, sb)).transpose()?;
            let sb_buf: &MtlBuffer = bsb.as_deref().unwrap_or_else(|| bx.as_ref());
            let bd = self.dev_dst(r, dst, rows * dim)?;
            let mut p = (rows as u32).to_ne_bytes().to_vec();
            p.extend_from_slice(&(dim as u32).to_ne_bytes());
            p.extend_from_slice(&scale.to_ne_bytes());
            p.extend_from_slice(&u32::from(scale_buf.is_some()).to_ne_bytes());
            self.encode_tg_w(
                r,
                pso,
                &[bx.as_ref(), sb_buf, bd.as_ref()],
                1 << 2,
                &p,
                rows * 256,
                256,
            );
            r.loc[dst.0 as usize] = Loc::Device;
        } else {
            self.ensure_host(r, g, x)?;
            if let Some(sb) = scale_buf {
                self.ensure_host(r, g, sb)?;
                scale = r.vals[sb.0 as usize][0];
            }
            let xs = &r.vals[x.0 as usize];
            let mut ds = vec![0f32; rows * dim];
            for ri in 0..rows {
                let xrow = &xs[ri * dim..(ri + 1) * dim];
                let mut m0 = f32::NEG_INFINITY;
                for &v in xrow {
                    m0 = m0.max(v * scale);
                }
                let mut sum = 0.0f32;
                for i in 0..dim {
                    let e = math::exp(xrow[i] * scale - m0);
                    ds[ri * dim + i] = e;
                    sum += e;
                }
                let inv = 1.0 / sum;
                for v in &mut ds[ri * dim..(ri + 1) * dim] {
                    *v *= inv;
                }
            }
            r.vals[dst.0 as usize] = ds;
            r.loc[dst.0 as usize] = Loc::Host;
        }
        Ok(())
    }

    pub(super) fn qk_norm(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::QkNorm {
            x,
            weight,
            dst,
            rows,
            n_head,
            head_dim,
            eps,
            x_stride,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::QkNorm` here");
        };
        policy::check_implemented_fields(op).map_err(Error::Unsupported)?;
        let (rows, nh, hd) = (rows as usize, n_head as usize, head_dim as usize);
        if x_stride > 0
            && (nh == 0 || (x_stride as usize) < nh * hd || !(x_stride as usize).is_multiple_of(nh))
        {
            return Err(Error::Backend(format!(
                "metal Op::QkNorm: invalid x_stride {x_stride} for n_head={nh}, head_dim={hd}"
            )));
        }
        let bx = self.ensure_device(r, x)?;
        let bd = self.dev_dst(r, dst, rows * nh * hd)?;
        let mut p = (rows as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(nh as u32).to_ne_bytes());
        p.extend_from_slice(&(hd as u32).to_ne_bytes());
        p.extend_from_slice(&eps.to_ne_bytes());
        p.extend_from_slice(&x_stride.to_ne_bytes());
        // One simdgroup per (row, head) — see `qknorm_f32`. `weight: None` (deepseek4's
        // bare per-head `ggml_rms_norm` on Q) takes the weightless kernel: same reduction,
        // one buffer fewer, so the write mask shifts with the binding count.
        match weight {
            Some(w) => {
                let bw = self.weight_buf(w, CacheUse::NonLinear, g, bindings)?;
                let pso = self.pipelines.get("qknorm_f32")?;
                self.encode_tg_w(
                    r,
                    &pso,
                    &[bx.as_ref(), bw.as_ref(), bd.as_ref()],
                    1 << 2,
                    &p,
                    rows * nh * 32,
                    32,
                );
            }
            None => {
                let pso = self.pipelines.get("qknorm_nw_f32")?;
                self.encode_tg_w(
                    r,
                    &pso,
                    &[bx.as_ref(), bd.as_ref()],
                    1 << 1,
                    &p,
                    rows * nh * 32,
                    32,
                );
            }
        }
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn gated_rmsnorm(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::GatedRmsNorm {
            x,
            weight,
            gate,
            dst,
            rows,
            n_head,
            head_dim,
            eps,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::GatedRmsNorm` here");
        };
        let (rows, nh, hd) = (rows as usize, n_head as usize, head_dim as usize);
        let bx = self.ensure_device(r, x)?;
        let bw = self.weight_buf(weight, CacheUse::NonLinear, g, bindings)?;
        let bg = self.ensure_device(r, gate)?;
        let bd = self.dev_dst(r, dst, rows * nh * hd)?;
        let pso = self.pipelines.get("gated_rmsnorm_f32")?;
        let mut p = (rows as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(nh as u32).to_ne_bytes());
        p.extend_from_slice(&(hd as u32).to_ne_bytes());
        p.extend_from_slice(&eps.to_ne_bytes());
        self.encode_tg_w(
            r,
            &pso,
            &[bx.as_ref(), bw.as_ref(), bg.as_ref(), bd.as_ref()],
            1 << 3,
            &p,
            rows * nh * 32,
            32,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn rope(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx {
            g,
            bindings,
            r,
            idx,
            fused_kv_write,
            ..
        } = cx;
        let Op::Rope {
            x,
            positions,
            dst,
            rows,
            n_head,
            head_dim,
            rope_dim,
            theta,
            freq_factors,
            x_stride,
            x_off,
            bias,
            neox,
            backward,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::Rope` here");
        };
        policy::check_implemented_fields(op).map_err(Error::Unsupported)?;
        let (rows, nh, hd) = (rows as usize, n_head as usize, head_dim as usize);
        let cache = fused_kv_cache(g, bindings, r, idx, fused_kv_write.get(&idx).copied(), rows)?;
        let bx = self.ensure_device(r, x)?;
        // Read the bound i32 positions buffer directly (exact widening in the shader), matching
        // `qk_norm_rope` so decode-replay tapes observe live position updates.
        let bpos = self.ensure_device_i32(r, g, bindings, positions)?;
        let bff = match freq_factors {
            Some(f) => self.ensure_device(r, f)?,
            None => Arc::new(self.zeros_buf(1)?),
        };
        let brf = self.rope_freq_table(theta, rope_dim as usize)?;
        let bbias = bias
            .map(|b_id| self.weight_buf(b_id, CacheUse::NonLinear, g, bindings))
            .transpose()?;
        let bias_buf: &MtlBuffer = bbias.as_deref().unwrap_or_else(|| bx.as_ref());
        let (bd, bcache, write_cache, wmask) = match &cache {
            Some(kv) => (kv.cache.clone(), kv.cache.clone(), 1u32, 1 << 4),
            None => {
                let bd = self.dev_dst(r, dst, rows * nh * hd)?;
                (bd.clone(), bd, 0u32, 1 << 3)
            }
        };
        let (row_stride, write_pos, dynamic_pos, cap_rows) =
            cache
                .as_ref()
                .map_or(((nh * hd) as u32, 0u32, 0u32, 0u32), |kv| {
                    (
                        kv.row_stride,
                        kv.write_pos,
                        u32::from(kv.dynamic_pos),
                        kv.cap_rows,
                    )
                });
        let pso = if r.posbuf.is_some() && rows == 1 {
            self.pipelines.get("rope_f32_dyn")?
        } else {
            self.pipelines.get("rope_f32")?
        };
        let mut p = (rows as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(nh as u32).to_ne_bytes());
        p.extend_from_slice(&(hd as u32).to_ne_bytes());
        p.extend_from_slice(&(rope_dim).to_ne_bytes());
        p.extend_from_slice(&(freq_factors.is_some() as u32).to_ne_bytes());
        p.extend_from_slice(&u32::from(neox).to_ne_bytes());
        p.extend_from_slice(&u32::from(backward).to_ne_bytes());
        p.extend_from_slice(&row_stride.to_ne_bytes());
        p.extend_from_slice(&write_cache.to_ne_bytes());
        p.extend_from_slice(&write_pos.to_ne_bytes());
        p.extend_from_slice(&dynamic_pos.to_ne_bytes());
        p.extend_from_slice(&x_stride.to_ne_bytes());
        p.extend_from_slice(&x_off.to_ne_bytes());
        p.extend_from_slice(&u32::from(bias.is_some()).to_ne_bytes());
        p.extend_from_slice(&cap_rows.to_ne_bytes());
        // One thread per (row, head, pair) + pass-through dims — see `rope_f32`.
        let per = (rope_dim as usize / 2) + (hd - rope_dim as usize);
        self.encode_w(
            r,
            &pso,
            &[
                bx.as_ref(),
                bpos.as_ref(),
                bff.as_ref(),
                bd.as_ref(),
                bcache.as_ref(),
                bias_buf,
                brf.as_ref(),
            ],
            wmask,
            &p,
            rows * nh * per,
        );
        if cache.is_none() {
            r.loc[dst.0 as usize] = Loc::Device;
        }
        Ok(())
    }

    pub(super) fn qk_norm_rope(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx {
            g,
            bindings,
            r,
            idx,
            fused_kv_write,
            ..
        } = cx;
        let Op::QkNormRope {
            x,
            weight,
            positions,
            dst,
            rows,
            n_head,
            head_dim,
            rope_dim,
            theta,
            eps,
            freq_factors,
            x_stride,
            x_off,
            x_head_stride,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::QkNormRope` here");
        };
        policy::check_implemented_fields(op).map_err(Error::Unsupported)?;
        let (rows, nh, hd) = (rows as usize, n_head as usize, head_dim as usize);
        let cache = fused_kv_cache(g, bindings, r, idx, fused_kv_write.get(&idx).copied(), rows)?;
        let bx = self.ensure_device(r, x)?;
        let bw = self.weight_buf(weight, CacheUse::NonLinear, g, bindings)?;
        // The kernel reads the bound i32 positions buffer directly (exact widening in
        // the shader) — no host round-trip, and the decode-replay tape stays valid when
        // the engine rewrites the position between replays.
        let bpos = Arc::new(
            metal_buf(
                bindings
                    .get(positions)
                    .expect("metal backend: unbound positions"),
            )
            .raw
            .clone(),
        );
        let bff = match freq_factors {
            Some(f) => self.ensure_device(r, f)?,
            None => Arc::new(self.zeros_buf(1)?),
        };
        let brf = self.rope_freq_table(theta, rope_dim as usize)?;
        let (bd, bcache, write_cache, wmask) = match &cache {
            Some(kv) => (kv.cache.clone(), kv.cache.clone(), 1u32, 1 << 5),
            None => {
                let bd = self.dev_dst(r, dst, rows * nh * hd)?;
                (bd.clone(), bd, 0u32, 1 << 4)
            }
        };
        // Decode: the WIDE kernel — see `rmsnorm_wide_f32` (a decode row launches only
        // n_head simdgroups on the 32-lane form and serializes head_dim/32 loads).
        // Fetch the wide PSO once (cap read + dispatch shared two lookups before).
        let wide_pso = (rows <= 4)
            .then(|| self.pipelines.get("qknormrope_wide_f32").ok())
            .flatten()
            .filter(|pl| pl.max_total_threads_per_threadgroup() >= 256);
        let wide = wide_pso.is_some();
        let pso = match wide_pso {
            Some(pl) => pl,
            None => self.pipelines.get("qknormrope_f32")?,
        };
        let (row_stride, write_pos, dynamic_pos, cap_rows) =
            cache
                .as_ref()
                .map_or(((nh * hd) as u32, 0u32, 0u32, 0u32), |kv| {
                    (
                        kv.row_stride,
                        kv.write_pos,
                        u32::from(kv.dynamic_pos),
                        kv.cap_rows,
                    )
                });
        let mut p = (rows as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(nh as u32).to_ne_bytes());
        p.extend_from_slice(&(hd as u32).to_ne_bytes());
        p.extend_from_slice(&(rope_dim).to_ne_bytes());
        p.extend_from_slice(&eps.to_ne_bytes());
        p.extend_from_slice(&(freq_factors.is_some() as u32).to_ne_bytes());
        p.extend_from_slice(&x_stride.to_ne_bytes());
        p.extend_from_slice(&row_stride.to_ne_bytes());
        p.extend_from_slice(&write_cache.to_ne_bytes());
        p.extend_from_slice(&write_pos.to_ne_bytes());
        p.extend_from_slice(&dynamic_pos.to_ne_bytes());
        p.extend_from_slice(&x_off.to_ne_bytes());
        p.extend_from_slice(&x_head_stride.to_ne_bytes());
        p.extend_from_slice(&cap_rows.to_ne_bytes());
        // One simdgroup per (row, head) — 8 on the wide decode form.
        let tgw = if wide { 256 } else { 32 };
        self.encode_tg_w(
            r,
            &pso,
            &[
                bx.as_ref(),
                bw.as_ref(),
                bpos.as_ref(),
                bff.as_ref(),
                bd.as_ref(),
                bcache.as_ref(),
                brf.as_ref(),
            ],
            wmask,
            &p,
            rows * nh * tgw,
            tgw,
        );
        if cache.is_none() {
            r.loc[dst.0 as usize] = Loc::Device;
        }
        Ok(())
    }

    pub(super) fn hyper_connect_mix(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::HyperConnectMix {
            mixes,
            scale,
            base,
            pre,
            gates,
            rows,
            hc,
            eps,
            n_iter,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::HyperConnectMix` here");
        };
        hyper_check_hc(hc, "metal Op::HyperConnectMix")?;
        if n_iter < 1 {
            return Err(Error::Unsupported(format!(
                "metal Op::HyperConnectMix: n_iter {n_iter} — Sinkhorn runs at least one \
                 normalisation over src"
            )));
        }
        let (rows_u, hc_u) = (rows as usize, hc as usize);
        let bm = self.ensure_device(r, mixes)?;
        let bs = self.weight_buf(scale, CacheUse::NonLinear, g, bindings)?;
        let bb = self.weight_buf(base, CacheUse::NonLinear, g, bindings)?;
        let bp = self.dev_dst(r, pre, rows_u * hc_u)?;
        // (2 + hc)*hc for the wrapping form, hc for `build_hc_head`'s narrower `mixes`.
        let mix_dim = if gates.is_some() { (2 + hc) * hc } else { hc };
        let mut p = rows.to_ne_bytes().to_vec();
        p.extend_from_slice(&hc.to_ne_bytes());
        p.extend_from_slice(&mix_dim.to_ne_bytes());
        p.extend_from_slice(&eps.to_ne_bytes());
        p.extend_from_slice(&n_iter.to_ne_bytes());
        let mut bufs: Vec<&MtlBuffer> = vec![bm.as_ref(), bs.as_ref(), bb.as_ref(), bp.as_ref()];
        let gb = gates
            .map(|infr_core::graph::HyperGates { post, comb }| {
                Ok::<_, Error>((
                    post,
                    self.dev_dst(r, post, rows_u * hc_u)?,
                    comb,
                    self.dev_dst(r, comb, rows_u * hc_u * hc_u)?,
                ))
            })
            .transpose()?;
        if let Some((_, ob, _, cb)) = &gb {
            bufs.push(ob.as_ref());
            bufs.push(cb.as_ref());
        }
        let (pso, wmask) = match gb {
            Some(_) => (
                self.pipelines.get("hyper_mix_gates_f32")?,
                (1 << 3) | (1 << 4) | (1 << 5),
            ),
            None => (self.pipelines.get("hyper_mix_f32")?, 1 << 3),
        };
        self.encode_w(r, &pso, &bufs, wmask, &p, rows_u);
        r.loc[pre.0 as usize] = Loc::Device;
        if let Some((post, _, comb, _)) = gb {
            r.loc[post.0 as usize] = Loc::Device;
            r.loc[comb.0 as usize] = Loc::Device;
        }
        Ok(())
    }

    pub(super) fn hyper_connect_pre(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { r, .. } = cx;
        let Op::HyperConnectPre {
            x,
            weights,
            dst,
            rows,
            hc,
            n_embd,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::HyperConnectPre` here");
        };
        hyper_check_hc(hc, "metal Op::HyperConnectPre")?;
        let total = (rows as usize) * (n_embd as usize);
        let bx = self.ensure_device(r, x)?;
        let bw = self.ensure_device(r, weights)?;
        let bd = self.dev_dst(r, dst, total)?;
        let mut p = hc.to_ne_bytes().to_vec();
        p.extend_from_slice(&n_embd.to_ne_bytes());
        p.extend_from_slice(&(total as u32).to_ne_bytes());
        let pso = self.pipelines.get("hyper_pre_f32")?;
        self.encode_w(
            r,
            &pso,
            &[bx.as_ref(), bw.as_ref(), bd.as_ref()],
            1 << 2,
            &p,
            total,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn hyper_connect_post(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { r, .. } = cx;
        let Op::HyperConnectPost {
            x,
            residual,
            post,
            comb,
            dst,
            rows,
            hc,
            n_embd,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::HyperConnectPost` here");
        };
        hyper_check_hc(hc, "metal Op::HyperConnectPost")?;
        let total = (rows as usize) * (hc as usize) * (n_embd as usize);
        let bx = self.ensure_device(r, x)?;
        let br = self.ensure_device(r, residual)?;
        let bo = self.ensure_device(r, post)?;
        let bc = self.ensure_device(r, comb)?;
        let bd = self.dev_dst(r, dst, total)?;
        let mut p = hc.to_ne_bytes().to_vec();
        p.extend_from_slice(&n_embd.to_ne_bytes());
        p.extend_from_slice(&(total as u32).to_ne_bytes());
        let pso = self.pipelines.get("hyper_post_f32")?;
        self.encode_w(
            r,
            &pso,
            &[
                bx.as_ref(),
                br.as_ref(),
                bo.as_ref(),
                bc.as_ref(),
                bd.as_ref(),
            ],
            1 << 4,
            &p,
            total,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn hyper_connect_mix_indep(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::HyperConnectMixIndep {
            mixes,
            scale,
            base,
            pre,
            post,
            rows,
            hc,
            eps,
            magnitude,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::HyperConnectMixIndep` here");
        };
        hyper_check_hc(hc, "metal Op::HyperConnectMixIndep")?;
        let total = u32::try_from(u64::from(rows) * u64::from(hc)).map_err(|_| {
            Error::Backend(format!(
                "metal Op::HyperConnectMixIndep: shape overflow ({rows} x {hc})"
            ))
        })?;
        u32::try_from(u64::from(total) * 2).map_err(|_| {
            Error::Backend(format!(
                "metal Op::HyperConnectMixIndep: mixes index overflow ({rows} x 2 x {hc})"
            ))
        })?;
        let total_u = total as usize;
        let bm = self.ensure_device(r, mixes)?;
        let bs = self.weight_buf(scale, CacheUse::NonLinear, g, bindings)?;
        let bb = self.weight_buf(base, CacheUse::NonLinear, g, bindings)?;
        let bpre = self.dev_dst(r, pre, total_u)?;
        let bpost = self.dev_dst(r, post, total_u)?;
        let mut p = Vec::with_capacity(16);
        p.extend_from_slice(&hc.to_ne_bytes());
        p.extend_from_slice(&total.to_ne_bytes());
        p.extend_from_slice(&eps.to_ne_bytes());
        p.extend_from_slice(&magnitude.to_ne_bytes());
        let pso = self.pipelines.get("hyper_mix_indep_f32")?;
        self.encode_w(
            r,
            &pso,
            &[
                bm.as_ref(),
                bs.as_ref(),
                bb.as_ref(),
                bpre.as_ref(),
                bpost.as_ref(),
            ],
            (1 << 3) | (1 << 4),
            &p,
            total_u,
        );
        r.loc[pre.0 as usize] = Loc::Device;
        r.loc[post.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn hyper_connect_post_indep(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { r, .. } = cx;
        let Op::HyperConnectPostIndep {
            x,
            residual,
            post,
            dst,
            rows,
            hc,
            n_embd,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::HyperConnectPostIndep` here");
        };
        hyper_check_hc(hc, "metal Op::HyperConnectPostIndep")?;
        let total = rows
            .checked_mul(hc)
            .and_then(|v| v.checked_mul(n_embd))
            .ok_or_else(|| {
                Error::Backend(format!(
                    "metal Op::HyperConnectPostIndep: shape overflow ({rows} x {hc} x {n_embd})"
                ))
            })?;
        let total_u = total as usize;
        let bx = self.ensure_device(r, x)?;
        let br = self.ensure_device(r, residual)?;
        let bp = self.ensure_device(r, post)?;
        let bd = self.dev_dst(r, dst, total_u)?;
        let mut p = Vec::with_capacity(12);
        p.extend_from_slice(&hc.to_ne_bytes());
        p.extend_from_slice(&n_embd.to_ne_bytes());
        p.extend_from_slice(&total.to_ne_bytes());
        let pso = self.pipelines.get("hyper_post_indep_f32")?;
        self.encode_w(
            r,
            &pso,
            &[bx.as_ref(), br.as_ref(), bp.as_ref(), bd.as_ref()],
            1 << 3,
            &p,
            total_u,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn hyper_connect_pre_gated(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { r, .. } = cx;
        let Op::HyperConnectPreGated {
            x,
            gate,
            dst,
            rows,
            hc,
            n_embd,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::HyperConnectPreGated` here");
        };
        if hc == 0 {
            return Err(Error::Backend(
                "metal Op::HyperConnectPreGated: hc must be >= 1".into(),
            ));
        }
        rows.checked_mul(hc)
            .and_then(|v| v.checked_mul(n_embd))
            .ok_or_else(|| {
                Error::Backend(format!(
                    "metal Op::HyperConnectPreGated: shape overflow ({rows} x {hc} x {n_embd})"
                ))
            })?;
        let total = rows.checked_mul(n_embd).ok_or_else(|| {
            Error::Backend(format!(
                "metal Op::HyperConnectPreGated: output overflow ({rows} x {n_embd})"
            ))
        })?;
        let total_u = total as usize;
        let bx = self.ensure_device(r, x)?;
        let bg = self.ensure_device(r, gate)?;
        let bd = self.dev_dst(r, dst, total_u)?;
        let inv_hc = 1.0f32 / hc as f32;
        let mut p = Vec::with_capacity(16);
        p.extend_from_slice(&hc.to_ne_bytes());
        p.extend_from_slice(&n_embd.to_ne_bytes());
        p.extend_from_slice(&total.to_ne_bytes());
        p.extend_from_slice(&inv_hc.to_ne_bytes());
        let pso = self.pipelines.get("hyper_pre_gated_f32")?;
        self.encode_w(
            r,
            &pso,
            &[bx.as_ref(), bg.as_ref(), bd.as_ref()],
            1 << 2,
            &p,
            total_u,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn hyper_connect_post_gated(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { r, .. } = cx;
        let Op::HyperConnectPostGated {
            x,
            residual,
            inject,
            dst,
            rows,
            hc,
            n_embd,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::HyperConnectPostGated` here");
        };
        if hc == 0 {
            return Err(Error::Backend(
                "metal Op::HyperConnectPostGated: hc must be >= 1".into(),
            ));
        }
        let total = rows
            .checked_mul(hc)
            .and_then(|v| v.checked_mul(n_embd))
            .ok_or_else(|| {
                Error::Backend(format!(
                    "metal Op::HyperConnectPostGated: shape overflow ({rows} x {hc} x {n_embd})"
                ))
            })?;
        let total_u = total as usize;
        let bx = self.ensure_device(r, x)?;
        let br = self.ensure_device(r, residual)?;
        let bi = self.ensure_device(r, inject)?;
        let bd = self.dev_dst(r, dst, total_u)?;
        let mut p = Vec::with_capacity(12);
        p.extend_from_slice(&hc.to_ne_bytes());
        p.extend_from_slice(&n_embd.to_ne_bytes());
        p.extend_from_slice(&total.to_ne_bytes());
        let pso = self.pipelines.get("hyper_post_gated_f32")?;
        self.encode_w(
            r,
            &pso,
            &[bx.as_ref(), br.as_ref(), bi.as_ref(), bd.as_ref()],
            1 << 3,
            &p,
            total_u,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn ple_gate(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::PleGate {
            key,
            query,
            value,
            hc_scale,
            valid,
            dst,
            rows,
            hc,
            n_embd,
            copysign,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::PleGate` here");
        };
        if hc == 0 || n_embd == 0 {
            return Err(Error::Backend(format!(
                "metal Op::PleGate: hc ({hc}) and n_embd ({n_embd}) must be >= 1"
            )));
        }
        let total = rows
            .checked_mul(hc)
            .and_then(|v| v.checked_mul(n_embd))
            .ok_or_else(|| {
                Error::Backend(format!(
                    "metal Op::PleGate: shape overflow ({rows} x {hc} x {n_embd})"
                ))
            })? as usize;
        let bk = self.ensure_device(r, key)?;
        let bq = self.ensure_device(r, query)?;
        let bv = self.ensure_device(r, value)?;
        let bhs = match hc_scale {
            Some(hs) => self.weight_buf(hs, CacheUse::NonLinear, g, bindings)?,
            None => bk.clone(),
        };
        let bvl = match valid {
            Some(v) => self.ensure_device(r, v)?,
            None => bk.clone(),
        };
        let bd = self.dev_dst(r, dst, total)?;
        let flags = u32::from(copysign)
            | (u32::from(hc_scale.is_some()) << 1)
            | (u32::from(valid.is_some()) << 2);
        let inv_sqrt = 1.0f32 / (n_embd as f32).sqrt();
        let mut p = Vec::with_capacity(20);
        p.extend_from_slice(&rows.to_ne_bytes());
        p.extend_from_slice(&hc.to_ne_bytes());
        p.extend_from_slice(&n_embd.to_ne_bytes());
        p.extend_from_slice(&flags.to_ne_bytes());
        p.extend_from_slice(&inv_sqrt.to_ne_bytes());
        let pso = self.pipelines.get("ple_gate_f32")?;
        self.encode_tg_w(
            r,
            &pso,
            &[
                bk.as_ref(),
                bq.as_ref(),
                bv.as_ref(),
                bhs.as_ref(),
                bvl.as_ref(),
                bd.as_ref(),
            ],
            1 << 5,
            &p,
            (rows as usize) * (hc as usize) * 32,
            32,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn attn_res(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        const ATTN_RES_MAX_SOURCES: u32 = 1024;
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::AttnRes {
            bank,
            cur,
            score_w,
            dst,
            rows,
            n_ckpt,
            n_embd,
            eps,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::AttnRes` here");
        };
        if n_ckpt == 0 || n_embd == 0 {
            return Err(Error::Backend(format!(
                "metal Op::AttnRes: n_ckpt ({n_ckpt}) and n_embd ({n_embd}) must be >= 1"
            )));
        }
        if n_ckpt >= ATTN_RES_MAX_SOURCES {
            return Err(Error::Unsupported(format!(
                "metal Op::AttnRes: n_ckpt ({n_ckpt}) must be < {ATTN_RES_MAX_SOURCES}"
            )));
        }
        n_ckpt
            .checked_mul(rows)
            .and_then(|v| v.checked_mul(n_embd))
            .ok_or_else(|| {
                Error::Backend(format!(
                    "metal Op::AttnRes: bank size overflow ({n_ckpt} x {rows} x {n_embd})"
                ))
            })?;
        let need_cur = rows.checked_mul(n_embd).ok_or_else(|| {
            Error::Backend(format!(
                "metal Op::AttnRes: cur size overflow ({rows} x {n_embd})"
            ))
        })? as usize;
        let bd = self.dev_dst(r, dst, need_cur)?;
        if rows == 0 {
            r.loc[dst.0 as usize] = Loc::Device;
            return Ok(());
        }
        let bb = self.ensure_device(r, bank)?;
        let bc = self.ensure_device(r, cur)?;
        let bw = self.weight_buf(score_w, CacheUse::NonLinear, g, bindings)?;
        let mut p = Vec::with_capacity(16);
        for w in [rows, n_ckpt, n_embd, eps.to_bits()] {
            p.extend_from_slice(&w.to_ne_bytes());
        }
        let pso = self.pipelines.get("attn_res_f32")?;
        let tgw = 256
            .min(pso.max_total_threads_per_threadgroup() as usize)
            .max(1);
        self.encode_tg_w(
            r,
            &pso,
            &[bb.as_ref(), bc.as_ref(), bw.as_ref(), bd.as_ref()],
            1 << 3,
            &p,
            (rows as usize) * tgw,
            tgw,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }
}
