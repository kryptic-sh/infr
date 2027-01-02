//! `run_op`'s arms for attention, its temperature and its output gate.

use super::*;

/// One side's f16 dequant scratch; `None` where the attention reads the cache itself.
type KvScratch = Option<Arc<MtlBuffer>>;

/// The cooperative flash kernel for bidirectional masks; `policy::prefer_canvas_flash2` routes
/// only its one head size (256) here.
const CANVAS_FLASH2_KERNEL: &str = "attnflash2_canvas_f16kv_hd256";

/// 1:1 `#[repr(C)]` layout with `struct AttnBidirParams` in `shaders/attention.metal`.
#[repr(C)]
struct AttnBidirParams {
    rows: u32,
    kv_len: u32,
    n_head: u32,
    n_kv: u32,
    head_dim: u32,
    scale: f32,
    window: u32,
    pos: u32,
    mask_type: u32,
    has_sinks: u32,
}

impl AttnBidirParams {
    fn to_bytes(&self) -> [u8; 40] {
        let mut out = [0u8; 40];
        let words = [
            self.rows,
            self.kv_len,
            self.n_head,
            self.n_kv,
            self.head_dim,
            self.scale.to_bits(),
            self.window,
            self.pos,
            self.mask_type,
            self.has_sinks,
        ];
        for (i, w) in words.into_iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_ne_bytes());
        }
        out
    }
}

/// What the steps of the `Op::Attention` arm share: the shape as this execution reads it (the
/// live position already applied) and the buffers every path binds.
pub(super) struct AttnCall<'a> {
    pub(super) rows: usize,
    pub(super) kv_len: usize,
    pub(super) nh: usize,
    pub(super) nkv: usize,
    pub(super) hd: usize,
    pub(super) scale: f32,
    pub(super) window: u32,
    pub(super) pos: u32,
    pub(super) cap_rows: u32,
    /// `(mask_type, mask_param)` for bidirectional masks routed to `ATTNSPLIT_CANVAS_KERNEL`;
    /// `None` for causal / causal sliding-window masks.
    pub(super) bidir_mask: Option<(u32, u32)>,
    pub(super) k_cache: TensorId,
    pub(super) v_cache: TensorId,
    pub(super) dst: TensorId,
    pub(super) kbuf: &'a crate::MetalBuffer,
    pub(super) vbuf: &'a crate::MetalBuffer,
    pub(super) bq: Arc<MtlBuffer>,
    pub(super) bd: Arc<MtlBuffer>,
}

impl AttnCall<'_> {
    /// 1:1 layout with `struct AttnParams` in `shaders/attention.metal`.
    pub(super) fn params_bytes(&self) -> [u8; 36] {
        let mut out = [0u8; 36];
        let words = [
            self.rows as u32,
            self.kv_len as u32,
            self.nh as u32,
            self.nkv as u32,
            self.hd as u32,
            self.scale.to_bits(),
            self.window,
            self.pos,
            self.cap_rows,
        ];
        for (i, w) in words.into_iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_ne_bytes());
        }
        out
    }
}

impl MetalBackend {
    pub(super) fn attn_temp(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { r, .. } = cx;
        let Op::AttnTemp {
            x,
            dst,
            rows,
            n,
            pos,
            floor_scale,
            scale,
            offset,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::AttnTemp` here");
        };
        if floor_scale == 0 {
            return Err(Error::Backend(
                "metal Op::AttnTemp: floor_scale 0".to_string(),
            ));
        }
        let total = rows as usize * n as usize;
        let Ok(total32) = u32::try_from(total) else {
            return Err(Error::Backend(format!(
                "metal Op::AttnTemp: {rows} rows of {n} elements exceed attn_temp_f32's \
                 uint element index"
            )));
        };
        let pos = match (r.dynpos, rows) {
            (Some(dp), 1) => dp,
            _ => pos,
        };
        let bx = self.ensure_device(r, x)?;
        let bd = self.dev_dst(r, dst, total)?;
        let mut p = Vec::with_capacity(24);
        for w in [n, total32, pos, floor_scale, scale.to_bits(), offset] {
            p.extend_from_slice(&w.to_ne_bytes());
        }
        if let Some(posbuf) = r.posbuf.clone() {
            let pso = self.pipelines.get("attn_temp_f32_dyn")?;
            self.encode_w(
                r,
                &pso,
                &[bx.as_ref(), &posbuf, bd.as_ref()],
                1 << 2,
                &p,
                total,
            );
        } else {
            let pso = self.pipelines.get("attn_temp_f32")?;
            self.encode_w(r, &pso, &[bx.as_ref(), bd.as_ref()], 1 << 1, &p, total);
        }
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn attention(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::Attention {
            q,
            k_cache,
            v_cache,
            dst,
            rows,
            kv_len,
            n_head,
            n_kv,
            head_dim,
            scale,
            mask,
            pos,
            sinks,
            key_bias,
            comp,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::Attention` here");
        };
        infr_core::graph::check_attention(g, op).map_err(Error::Unsupported)?;
        let (rows, kv_len, nh, nkv, hd) = (
            rows as usize,
            kv_len as usize,
            n_head as usize,
            n_kv as usize,
            head_dim as usize,
        );
        // Replayed decode graph: the baked pos/kv_len are the compile-time token's;
        // take the current position (also steers the kv_len-based kernel routing).
        let (pos, kv_len) = match r.dynpos {
            Some(dp) if rows == 1 => (dp, dp as usize + 1),
            _ => (pos, kv_len),
        };
        if hd > 512 {
            return Err(Error::Unsupported(format!(
                "metal attention: head_dim {hd} exceeds MAX_HD 512 (shader acc[] cap)"
            )));
        }
        // Read K/V straight from the bound cache buffers on-device (no host materialize):
        // f16 caches use the half-typed kernel, f32 caches the plain one. The WriteKv above
        // wrote this same buffer earlier in the batch; hazard tracking makes it visible here.
        let kbuf = metal_buf(bindings.get(k_cache).expect("metal: unbound k_cache"));
        let vbuf = metal_buf(bindings.get(v_cache).expect("metal: unbound v_cache"));
        let bq = self.ensure_device(r, q)?;
        let bd = self.dev_dst(r, dst, rows * nh * hd)?;
        // Bidirectional masks (`Canvas`, `BidirectionalSwa`, `BidirectionalAlibi`,
        // `BidirectionalLeftWindow`) route to the dedicated bidirectional split-KV kernel family
        // (`ATTNSPLIT_CANVAS_KERNEL` in `shaders/attention.metal`), bypassing the causal
        // flash/split/vec tiers below.
        let bidir_mask: Option<(u32, u32)> = match mask {
            infr_core::graph::AttnMask::Causal | infr_core::graph::AttnMask::SlidingWindow(_) => {
                None
            }
            infr_core::graph::AttnMask::Canvas { lo } => Some((0, lo as u32)),
            infr_core::graph::AttnMask::BidirectionalSwa(w) => Some((1, w as u32)),
            infr_core::graph::AttnMask::BidirectionalAlibi { max_bias_bits } => {
                Some((2, max_bias_bits))
            }
            infr_core::graph::AttnMask::BidirectionalLeftWindow(w) => Some((3, w as u32)),
        };
        let window: u32 = match mask {
            infr_core::graph::AttnMask::SlidingWindow(w) => w as u32,
            _ => 0,
        };
        // Non-causal masks are prefill/encoder/denoise masks, never autoregressive decode, so they
        // should never reach the record-once replay tape (rows==1, dyn-pos) — no dyn-pos
        // bidirectional kernel exists. Fail loudly instead of silently running the causal tape.
        if bidir_mask.is_some() && r.posbuf.is_some() {
            return Err(Error::Unsupported(format!(
                "metal attention: {mask:?} on a decode-replay tape is unexpected — no dyn-pos \
                 bidirectional kernel exists"
            )));
        }
        // Q8_0's attention family (attention_q8kv/attnvec_q8kv/attnflash2_q8kv_*) has no
        // bidirectional split sibling — only the f16/f32 path below (native cache or the
        // dequant-prepass scratch, which covers every other KV dtype) supports bidirectional masks.
        if bidir_mask.is_some()
            && (g.desc(k_cache).dtype == DType::Q8_0 || g.desc(v_cache).dtype == DType::Q8_0)
        {
            return Err(Error::Unsupported(format!(
                "metal attention: {mask:?} over a Q8_0 KV cache has no kernel yet — f16/f32 \
                 cache (native or block-quant dequant-prepassed) only so far"
            )));
        }
        if bidir_mask.is_some() && key_bias.is_some() {
            return Err(Error::Unsupported(format!(
                "metal attention: key_bias under {mask:?} has no kernel"
            )));
        }
        let row_elems = (nkv * hd).max(1);
        let cap_rows =
            (g.desc(k_cache).numel() / row_elems).min(g.desc(v_cache).numel() / row_elems) as u32;
        let a = AttnCall {
            rows,
            kv_len,
            nh,
            nkv,
            hd,
            scale,
            window,
            pos,
            cap_rows,
            bidir_mask,
            k_cache,
            v_cache,
            dst,
            kbuf,
            vbuf,
            bq,
            bd,
        };
        // DeepSeek V4 / V4.1 compressed KV segment (`Op::Attention::comp`, optionally combined
        // with per-head sinks and `comp.bias`). `check_attention` already refused non-causal masks
        // and raw `key_bias`.
        if let Some(comp) = comp {
            return self.attention_comp(r, g, bindings, &a, sinks, comp);
        }
        // Per-head attention sinks (deepseek4, `Op::Attention::sinks`) and the CSA top-k
        // score bias (`Op::Attention::key_bias`) on causal/SWA masks live in ONE kernel family
        // (`ATTN_SINKS_KERNEL`/`ATTN_BIAS_KERNEL`/`ATTN_SINKS_BIAS_KERNEL` in
        // attention.metal), combinable — DeepSeek V4's CSA layers carry both. Bidirectional masks
        // with `sinks` run through `attention_bidir` below (after KV dequant prepass).
        if bidir_mask.is_none() && (sinks.is_some() || key_bias.is_some()) {
            return self.attention_sinks_bias(r, g, bindings, &a, sinks, key_bias);
        }
        if let Some(posbuf) = r.posbuf.clone() {
            return self.attention_replay(r, g, &a, posbuf);
        }
        if self.attention_native_quant(r, g, &a)? {
            return Ok(());
        }
        let (ks, vs) = self.attention_dequant_kv(r, g, &a)?;
        let prep_active = ks.is_some() || vs.is_some();
        // Effective K/V buffers the attention reads: the f16 scratch where prepassed, else
        // the native cache. (q8/f32 native paths below ignore these and read kbuf/vbuf.)
        let k_raw: &MtlBuffer = match &ks {
            Some(s) => s,
            None => &kbuf.raw,
        };
        let v_raw: &MtlBuffer = match &vs {
            Some(s) => s,
            None => &vbuf.raw,
        };
        // Q8_0 cache: rows==1 decode takes the q8 vector kernel (hd 64/128); every
        // other shape the scalar dequant-on-read fallback (prefill lives here until a
        // q8 flash port). Both dequantize exactly — reassociation-only vs the f16 math.
        if g.desc(k_cache).dtype == DType::Q8_0 {
            return self.attention_q8(r, &a);
        }
        // Route by kernel-latency shape. The one-simdgroup-per-(query, head) kernels are
        // latency-bound on their serial O(kv_len) online-softmax chain, so any long
        // context takes a split-KV kernel — NSG simdgroups per (query, head) merged in
        // threadgroup memory — 32-way when head_dim fits its threadgroup accumulator
        // (hd <= 128), 8-way otherwise. That holds for prefill too (measured, not just
        // decode): the extra parallelism is redundant there, but the 4x-8x shorter serial
        // chain still wins. Short contexts keep the lean unsplit kernel. (A
        // simdgroup_matrix flash-attention kernel was built and benched here; it never
        // beat the 32-way split on prefill — occupancy-starved by its threadgroup tiles —
        // so it was dropped.)
        // Prepassed quant KV reads an f16 scratch, so it takes the f16 attention path too.
        let f16 = g.desc(k_cache).dtype == DType::F16 || prep_active;
        // Bidirectional attention masks (`Canvas`, `BidirectionalSwa`, `BidirectionalAlibi`,
        // `BidirectionalLeftWindow`) route straight to the dedicated bidirectional split-KV
        // kernels (`ATTNSPLIT_CANVAS_KERNEL` in `shaders/attention.metal`), with optional
        // per-head sinks. `k_raw`/`v_raw` above already resolve to an f16/f32 view for every
        // supported KV dtype (Q8_0 was rejected earlier).
        if let Some((mask_type, mask_param)) = bidir_mask {
            return self.attention_bidir(
                r, g, bindings, &a, mask_type, mask_param, sinks, f16, k_raw, v_raw,
            );
        }
        self.attention_causal(r, &a, f16, k_raw, v_raw)
    }

    /// Compressed KV segment attention (`Op::Attention::comp`, DeepSeek V4 / V4.1 CSA and HCA
    /// tiers), with optional per-head sinks and optional compressed-segment score bias.
    fn attention_comp(
        &self,
        r: &mut Resident,
        g: &infr_core::graph::Graph,
        bindings: &Bindings,
        a: &AttnCall<'_>,
        sinks: Option<TensorId>,
        comp: infr_core::graph::CompSegment,
    ) -> Result<()> {
        let &AttnCall {
            rows,
            kv_len,
            nh,
            nkv,
            hd,
            scale,
            window,
            pos,
            k_cache,
            v_cache,
            dst,
            kbuf,
            vbuf,
            ref bq,
            ref bd,
            ..
        } = a;
        if r.posbuf.is_some() {
            return Err(Error::Unsupported(
                "metal attention: Op::Attention::comp has no decode-replay kernel".into(),
            ));
        }
        if comp.bias == Some(dst) {
            return Err(Error::Backend(
                "metal attention: comp.bias must not alias dst".into(),
            ));
        }
        let (kdt, vdt, cdt) = (
            g.desc(k_cache).dtype,
            g.desc(v_cache).dtype,
            g.desc(comp.cache).dtype,
        );
        if kdt != vdt || cdt != kdt || !matches!(kdt, DType::F32 | DType::F16) {
            return Err(Error::Unsupported(format!(
                "metal attention: comp requires coupled f32 or f16 raw and compressed KV \
                 caches, got K={kdt:?} V={vdt:?} comp={cdt:?}"
            )));
        }
        let cbuf = metal_buf(
            bindings
                .get(comp.cache)
                .ok_or_else(|| Error::Backend("metal attention: unbound comp.cache".into()))?,
        );
        let bsk = sinks
            .map(|sk| self.weight_buf(sk, CacheUse::NonLinear, g, bindings))
            .transpose()?;
        let bcb = comp.bias.map(|b| self.ensure_device(r, b)).transpose()?;
        let sinks_buf: &MtlBuffer = bsk.as_deref().unwrap_or_else(|| bq.as_ref());
        let bias_buf: &MtlBuffer = bcb.as_deref().unwrap_or_else(|| bq.as_ref());
        let threads = rows
            .checked_mul(nh)
            .and_then(|v| v.checked_mul(32))
            .ok_or_else(|| {
                Error::Backend(format!(
                    "metal attention: comp grid overflow ({rows} x {nh} x 32)"
                ))
            })?;
        let mut p = Vec::with_capacity(52);
        for w in [
            rows as u32,
            kv_len as u32,
            nh as u32,
            nkv as u32,
            hd as u32,
            scale.to_bits(),
            window,
            pos,
            comp.len,
            comp.ratio,
            u32::from(bsk.is_some()),
            u32::from(bcb.is_some()),
            a.cap_rows,
        ] {
            p.extend_from_slice(&w.to_ne_bytes());
        }
        let kern = if kdt == DType::F16 {
            "attention_comp_f16kv"
        } else {
            "attention_comp_f32"
        };
        let pso = self.pipelines.get(kern)?;
        self.encode_tg_w(
            r,
            &pso,
            &[
                bq.as_ref(),
                &kbuf.raw,
                &vbuf.raw,
                &cbuf.raw,
                sinks_buf,
                bias_buf,
                bd.as_ref(),
            ],
            1 << 6,
            &p,
            threads,
            32,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    /// The one kernel family that reads the per-head sinks and the CSA score bias.
    fn attention_sinks_bias(
        &self,
        r: &mut Resident,
        g: &infr_core::graph::Graph,
        bindings: &Bindings,
        a: &AttnCall<'_>,
        sinks: Option<TensorId>,
        key_bias: Option<TensorId>,
    ) -> Result<()> {
        let &AttnCall {
            rows,
            nh,
            bidir_mask,
            k_cache,
            v_cache,
            dst,
            kbuf,
            vbuf,
            ref bq,
            ref bd,
            ..
        } = a;
        let (kdt, vdt) = (g.desc(k_cache).dtype, g.desc(v_cache).dtype);
        if bidir_mask.is_some() || r.posbuf.is_some() {
            return Err(Error::Unsupported(
                "metal attention: sinks/key_bias under a non-causal mask or on a \
                 decode-replay tape have no kernel in the causal sinks/bias family"
                    .into(),
            ));
        }
        if kdt != vdt || !matches!(kdt, DType::F32 | DType::F16) {
            return Err(Error::Unsupported(format!(
                "metal attention: sinks/key_bias need a coupled f32 or f16 KV cache, \
                 got K={kdt:?} V={vdt:?} — that kernel family has no quant read and \
                 skips the dequant prepass"
            )));
        }
        let f16kv = kdt == DType::F16;
        let p = a.params_bytes();
        // One simdgroup per (query, head), like the sink/bias-free `attention_*` pair.
        match (sinks, key_bias) {
            (Some(sk), Some(kb)) => {
                let bsk = self.weight_buf(sk, CacheUse::NonLinear, g, bindings)?;
                let bkb = self.ensure_device(r, kb)?;
                let kern = if f16kv {
                    "attention_sinks_bias_f16kv"
                } else {
                    "attention_sinks_bias_f32"
                };
                let pso = self.pipelines.get(kern)?;
                self.encode_tg_w(
                    r,
                    &pso,
                    &[
                        bq.as_ref(),
                        &kbuf.raw,
                        &vbuf.raw,
                        bsk.as_ref(),
                        bkb.as_ref(),
                        bd.as_ref(),
                    ],
                    1 << 5,
                    &p,
                    rows * nh * 32,
                    32,
                );
            }
            (Some(sk), None) => {
                let bsk = self.weight_buf(sk, CacheUse::NonLinear, g, bindings)?;
                let kern = if f16kv {
                    "attention_sinks_f16kv"
                } else {
                    "attention_sinks_f32"
                };
                let pso = self.pipelines.get(kern)?;
                self.encode_tg_w(
                    r,
                    &pso,
                    &[bq.as_ref(), &kbuf.raw, &vbuf.raw, bsk.as_ref(), bd.as_ref()],
                    1 << 4,
                    &p,
                    rows * nh * 32,
                    32,
                );
            }
            (None, Some(kb)) => {
                let bkb = self.ensure_device(r, kb)?;
                let kern = if f16kv {
                    "attention_bias_f16kv"
                } else {
                    "attention_bias_f32"
                };
                let pso = self.pipelines.get(kern)?;
                self.encode_tg_w(
                    r,
                    &pso,
                    &[bq.as_ref(), &kbuf.raw, &vbuf.raw, bkb.as_ref(), bd.as_ref()],
                    1 << 4,
                    &p,
                    rows * nh * 32,
                    32,
                );
            }
            (None, None) => unreachable!("guarded by the outer sinks/key_bias check"),
        }
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    /// The dynamic-position kernel a decode replay tape records.
    fn attention_replay(
        &self,
        r: &mut Resident,
        g: &infr_core::graph::Graph,
        a: &AttnCall<'_>,
        posbuf: MtlBuffer,
    ) -> Result<()> {
        let &AttnCall {
            rows,
            nh,
            hd,
            k_cache,
            dst,
            kbuf,
            vbuf,
            ref bq,
            ref bd,
            ..
        } = a;
        // Recording a replay tape (rows==1, f16/q8/coupled-q4_0/iq4_nl cache, hd
        // 64/128/256 — checked by the gate): route straight to the dynamic-pos
        // vector flash kernel, which reads pos from the positions buffer and covers
        // every kv_len from 1 up. The usual shape routing below would bake this
        // token's kv_len into the kernel CHOICE, which is exactly what a replayed
        // tape can't have.
        if self.try_attention_decode_split(
            r,
            a,
            g.desc(k_cache).dtype == DType::F16,
            &kbuf.raw,
            &vbuf.raw,
            Some(&posbuf),
        )? {
            return Ok(());
        }
        let kern = dyn_attnvec_kern(g.desc(k_cache).dtype, hd);
        let nsg = attnvec_nsg(hd);
        let pso = self.pipelines.get(kern)?;
        let p = a.params_bytes();
        self.encode_tg_w(
            r,
            &pso,
            &[bq.as_ref(), &kbuf.raw, &vbuf.raw, bd.as_ref(), &posbuf],
            1 << 3,
            &p,
            rows * nh * nsg * 32,
            nsg * 32,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    /// The native read of a coupled q4_0 / iq4_nl cache at decode-class shapes. `false` when the
    /// shape or the device leaves it to the paths after it, with nothing encoded.
    fn attention_native_quant(
        &self,
        r: &mut Resident,
        g: &infr_core::graph::Graph,
        a: &AttnCall<'_>,
    ) -> Result<bool> {
        let &AttnCall {
            rows,
            nh,
            hd,
            bidir_mask,
            k_cache,
            v_cache,
            dst,
            kbuf,
            vbuf,
            ref bq,
            ref bd,
            ..
        } = a;
        let kdt = g.desc(k_cache).dtype;
        let vdt = g.desc(v_cache).dtype;
        // Coupled q4_0/iq4_nl at decode-class shapes (few rows, deep kv): read the
        // compact 18 B blocks natively with the vector flash — no scratch allocation,
        // no whole-prefix re-dequant per token (the prepass costs O(kv_len) dequant
        // work EVERY token, which measured 3x slower than f16 at d4096), and f32
        // accumulation over exactly-decoded values. Wide prefill keeps the prepass:
        // the vector kernel's one-threadgroup-per-(row, head) shape is serial over kv
        // and loses to dequant-once + flash there.
        let nat4_kern = || -> Option<&'static str> {
            match (kdt, hd) {
                (DType::Q4_0, 64) => Some("attnvec_q4_0kv_hd64"),
                (DType::Q4_0, 128) => Some("attnvec_q4_0kv_hd128"),
                (DType::Q4_0, 256) => Some("attnvec_q4_0kv_hd256"),
                (DType::Iq4Nl, 64) => Some("attnvec_iq4nlkv_hd64"),
                (DType::Iq4Nl, 128) => Some("attnvec_iq4nlkv_hd128"),
                (DType::Iq4Nl, 256) => Some("attnvec_iq4nlkv_hd256"),
                _ => None,
            }
        };
        // No kv_len floor: the replay tape's dyn kernel reads natively from token 1, so
        // the static walk must too — a shallow-kv prepass here would make replay-on/off
        // decode diverge (f16 scratch rounding vs exact f32) on the earliest tokens.
        // Bidirectional masks never take this fast path: `nat4_kern` reads causal `pos + ti` /
        // `window` like every other causal kernel here.
        if kdt == vdt
            && rows <= 8
            && bidir_mask.is_none()
            && let Some(kern) = nat4_kern()
        {
            let nsg = attnvec_nsg(hd);
            let cap_ok = self
                .pipelines
                .get(kern)
                .is_ok_and(|pl| pl.max_total_threads_per_threadgroup() >= nsg as u64 * 32);
            if cap_ok {
                let pso = self.pipelines.get(kern)?;
                let p = a.params_bytes();
                self.encode_tg(
                    r,
                    &pso,
                    &[bq.as_ref(), &kbuf.raw, &vbuf.raw, bd.as_ref()],
                    &p,
                    rows * nh * nsg * 32,
                    nsg * 32,
                );
                r.loc[dst.0 as usize] = Loc::Device;
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Expand each decoupled-quant side of the KV cache into its f16 scratch: `(K, V)`, `None`
    /// for a side the attention reads from the cache itself.
    fn attention_dequant_kv(
        &self,
        r: &mut Resident,
        g: &infr_core::graph::Graph,
        a: &AttnCall<'_>,
    ) -> Result<(KvScratch, KvScratch)> {
        let &AttnCall {
            rows,
            kv_len,
            nkv,
            hd,
            pos,
            k_cache,
            v_cache,
            kbuf,
            vbuf,
            ..
        } = a;
        // Decoupled quant KV (block quants q4_0/…/iq4_nl, dense bf16, turbo2/3/4): expand
        // each quantized side into a transient f16 scratch, then fall through to the
        // standard f16 attention over the scratch (the Vulkan dequant->f16 prepass, ported).
        // A side already f16 keeps its native cache buffer (the high-precision-K +
        // quantized-V shape); q8 and f32 keep their own native-read paths below. These
        // formats force static decode, so no replay tape reaches here. The scratch is laid
        // out [kv_len, n_kv, head_dim] — identical stride to an f16 cache prefix, so the
        // f16 kernels index it unchanged.
        let prep = |dt| {
            matches!(
                dt,
                DType::Q4_0
                    | DType::Q4_1
                    | DType::Q5_0
                    | DType::Q5_1
                    | DType::Iq4Nl
                    | DType::Bf16
                    | DType::Turbo2
                    | DType::Turbo3
                    | DType::Turbo4
            )
        };
        let kdt = g.desc(k_cache).dtype;
        let vdt = g.desc(v_cache).dtype;
        let cap_rows = a.cap_rows as usize;
        let active_rows = if cap_rows > 0 {
            kv_len.min(cap_rows)
        } else {
            kv_len
        };
        let ne = active_rows * nkv * hd;
        // f16 dequant scratch, pooled per tag rather than freshly allocated per layer per
        // token (one buffer serves every layer and, grown as `kv_len` does, every depth;
        // the dequant overwrites `ne` elements). Distinct K/V tags so both sides stay live
        // simultaneously. This static-decode path never tapes, and the serial walk's
        // automatic hazard tracking serializes reuse. Padded like the cache itself
        // (`policy::KV_ROW_ALIGN`) when unwrapped, so a prefill over the scratch keeps the
        // flash path; on a wrapped ring cache (`cap_rows < kv_len`), the scratch holds the
        // full `cap_rows` ring and attention reads modulo `cap_rows`.
        let scratch_rows = if cap_rows > 0 && cap_rows < kv_len {
            cap_rows
        } else {
            kv_len
                .max(pos as usize + rows)
                .next_multiple_of(policy::KV_ROW_ALIGN)
        };
        let scratch_n = (scratch_rows * nkv * hd * 2).max(4).div_ceil(4);
        let ks: Option<Arc<MtlBuffer>> = if prep(kdt) {
            let s = self.scratch_buf(scratch_n, 18)?;
            self.dequant_kv_f16(r, kdt, &kbuf.raw, &s, ne)?;
            Some(s)
        } else {
            None
        };
        let vs: Option<Arc<MtlBuffer>> = if prep(vdt) {
            let s = self.scratch_buf(scratch_n, 19)?;
            self.dequant_kv_f16(r, vdt, &vbuf.raw, &s, ne)?;
            Some(s)
        } else {
            None
        };
        Ok((ks, vs))
    }

    /// The paths that read a Q8_0 cache natively.
    fn attention_q8(&self, r: &mut Resident, a: &AttnCall<'_>) -> Result<()> {
        let &AttnCall {
            rows,
            kv_len,
            nh,
            hd,
            dst,
            kbuf,
            vbuf,
            ref bq,
            ref bd,
            ..
        } = a;
        // Prefill-wide launches take the q8 cooperative flash (dequant-staged KV
        // tiles) — the same gate shape as the f16 flash.
        let fq8 = rows * nh >= 128 && kv_len >= 64 && matches!(hd, 64 | 128) && {
            let kn = if hd == 64 {
                "attnflash2_q8kv_hd64"
            } else {
                "attnflash2_q8kv_hd128"
            };
            self.pipelines
                .get(kn)
                .is_ok_and(|pl| pl.max_total_threads_per_threadgroup() >= 128)
        };
        if fq8 {
            let kern = if hd == 64 {
                "attnflash2_q8kv_hd64"
            } else {
                "attnflash2_q8kv_hd128"
            };
            let pso = self.pipelines.get(kern)?;
            let p = a.params_bytes();
            let n = rows * nh * hd;
            // Pooled q-cast scratch (cast overwrites all `n`); tag 20 for the q8 path.
            let qh = self.scratch_buf((n * 2).max(4).div_ceil(4), 20)?;
            let cast = self.pipelines.get("cast_f32_f16")?;
            self.encode(
                r,
                &cast,
                &[bq.as_ref(), qh.as_ref()],
                &(n as u32).to_ne_bytes(),
                n,
            );
            self.encode_tg(
                r,
                &pso,
                &[qh.as_ref(), &kbuf.raw, &vbuf.raw, bd.as_ref()],
                &p,
                rows.div_ceil(8) * nh * 128,
                128,
            );
            r.loc[dst.0 as usize] = Loc::Device;
            return Ok(());
        }
        // The vector kernel runs one threadgroup per (row, head), covering decode
        // and any prefill shape the flash gate declined.
        let vq8_kern = match hd {
            64 => Some("attnvec_q8kv_hd64"),
            128 => Some("attnvec_q8kv_hd128"),
            256 => Some("attnvec_q8kv_hd256"),
            _ => None,
        };
        let vnsg = attnvec_nsg(hd);
        let vq8 = kv_len >= 128
            && vq8_kern.is_some_and(|kn| {
                self.pipelines
                    .get(kn)
                    .is_ok_and(|pl| pl.max_total_threads_per_threadgroup() >= vnsg as u64 * 32)
            });
        let kern = if vq8 {
            vq8_kern.expect("the q8 vector route checked its pipeline")
        } else {
            "attention_q8kv"
        };
        let pso = self.pipelines.get(kern)?;
        let p = a.params_bytes();
        let nsg = if vq8 { vnsg } else { 1 };
        self.encode_tg(
            r,
            &pso,
            &[bq.as_ref(), &kbuf.raw, &vbuf.raw, bd.as_ref()],
            &p,
            rows * nh * nsg * 32,
            nsg * 32,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    /// Bidirectional attention (`Canvas`, `BidirectionalSwa`, `BidirectionalAlibi`,
    /// `BidirectionalLeftWindow`) with optional per-head sinks: the cooperative flash kernel for
    /// wide f16 `head_dim = 256` launches, else the split-KV family.
    #[expect(
        clippy::too_many_arguments,
        reason = "shared attention call state plus bidirectional mask, sinks, and KV cache views"
    )]
    fn attention_bidir(
        &self,
        r: &mut Resident,
        g: &infr_core::graph::Graph,
        bindings: &Bindings,
        a: &AttnCall<'_>,
        mask_type: u32,
        mask_param: u32,
        sinks: Option<TensorId>,
        f16: bool,
        k_raw: &MtlBuffer,
        v_raw: &MtlBuffer,
    ) -> Result<()> {
        let &AttnCall {
            rows,
            kv_len,
            nh,
            nkv,
            hd,
            scale,
            pos,
            dst,
            ref bq,
            ref bd,
            ..
        } = a;
        if hd > 512 {
            return Err(Error::Unsupported(format!(
                "metal attention: bidirectional head_dim {hd} exceeds split kernel cap 512"
            )));
        }
        let split32_name = if f16 {
            "attention_canvas32_f16kv"
        } else {
            "attention_canvas32_f32"
        };
        let split_name = match (f16, hd > 256) {
            (true, true) => "attention_canvas_hd512_f16kv",
            (true, false) => "attention_canvas_f16kv",
            (false, true) => "attention_canvas_hd512_f32",
            (false, false) => "attention_canvas_f32",
        };
        // Same threadgroup-cap gating as the ordinary split32/split kernels below
        // (maxTotalThreadsPerThreadgroup is per-pipeline; a paravirtual/CI device can
        // cap it below the 32-wide kernel's 1024 threads, degrading to the 8-wide one).
        let fits = |name: &'static str, threads: u64| -> Result<bool> {
            Ok(self
                .pipelines
                .get(name)?
                .max_total_threads_per_threadgroup()
                >= threads)
        };
        let bsk = sinks
            .map(|sk| self.weight_buf(sk, CacheUse::NonLinear, g, bindings))
            .transpose()?;
        // Bind `bq` as an unread placeholder at buffer(3) when `has_sinks == 0`.
        let sinks_buf: &MtlBuffer = match &bsk {
            Some(b) => b.as_ref(),
            None => bq.as_ref(),
        };
        let params = AttnBidirParams {
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale,
            window: mask_param,
            pos,
            mask_type,
            has_sinks: u32::from(bsk.is_some()),
        };
        // The cooperative flash kernel reads whole 8-row K fragments, so it runs only where the
        // bound f16 K/V views hold every row it reads (see `policy::prefer_canvas_flash2`).
        let kv_cap_rows =
            (k_raw.length().min(v_raw.length()) / (nkv * hd * 2).max(1) as u64) as usize;
        if policy::prefer_canvas_flash2(f16, hd, rows, nh, kv_len, kv_cap_rows)
            && fits(CANVAS_FLASH2_KERNEL, 128)?
        {
            let pso = self.pipelines.get(CANVAS_FLASH2_KERNEL)?;
            // Cast q to f16 once, as the causal flash path does; tag 22 is its pooled scratch.
            let n = rows * nh * hd;
            let qh = self.scratch_buf((n * 2).max(4).div_ceil(4), 22)?;
            let cast = self.pipelines.get("cast_f32_f16")?;
            self.encode(
                r,
                &cast,
                &[bq.as_ref(), qh.as_ref()],
                &(n as u32).to_ne_bytes(),
                n,
            );
            // 4 cooperating simdgroups per (8-query tile, head) threadgroup.
            self.encode_tg_w(
                r,
                &pso,
                &[qh.as_ref(), k_raw, v_raw, sinks_buf, bd.as_ref()],
                1 << 4,
                &params.to_bytes(),
                rows.div_ceil(8) * nh * 128,
                128,
            );
            r.loc[dst.0 as usize] = Loc::Device;
            return Ok(());
        }
        let (kern, nsg, row_groups) = if policy::prefer_canvas_hd512_q4(f16, hd, rows, kv_len)
            && fits("attention_canvas_hd512_q4_f16kv", 256)?
        {
            ("attention_canvas_hd512_q4_f16kv", 8usize, rows.div_ceil(4))
        } else if hd <= 128 && fits(split32_name, 1024)? {
            (split32_name, 32usize, rows)
        } else if fits(split_name, 256)? {
            (split_name, 8usize, rows)
        } else {
            return Err(Error::Unsupported(format!(
                "metal attention: bidirectional split kernel {split_name} doesn't fit this \
                 device's threadgroup cap"
            )));
        };
        let pso = self.pipelines.get(kern)?;
        self.encode_tg_w(
            r,
            &pso,
            &[bq.as_ref(), k_raw, v_raw, sinks_buf, bd.as_ref()],
            1 << 4,
            &params.to_bytes(),
            row_groups * nh * nsg * 32,
            nsg * 32,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    /// The ordinary causal / sliding-window tiers over an f16 or f32 cache view.
    fn attention_causal(
        &self,
        r: &mut Resident,
        a: &AttnCall<'_>,
        f16: bool,
        k_raw: &MtlBuffer,
        v_raw: &MtlBuffer,
    ) -> Result<()> {
        let &AttnCall {
            rows,
            kv_len,
            nh,
            nkv,
            hd,
            pos,
            dst,
            ref bq,
            ref bd,
            ..
        } = a;
        // Wide launches on an f16 cache take the half-fragment flash kernel: K^T/V
        // fragments load straight from the cache, Q is cast once to f16 below. Small
        // kv_len stays scalar (also keeps the short-kv wide parity test on the exact
        // path). See `attnflash_f16kv` for why the f32 flash attempt lost and this wins.
        // The cooperative flash kernel (4 simdgroups per query tile, llama.cpp
        // flash_attn_ext structure) is instantiated per compile-time head size
        // (fully unrolled QK/PV loops) and needs a 128-thread threadgroup
        // (pipeline-cap gated like the split kernels); other head sizes keep the
        // single-simdgroup flash.
        let gqa_flash2_kern = match hd {
            64 => Some("attnflash2_gqa_f16kv_hd64"),
            128 => Some("attnflash2_gqa_f16kv_hd128"),
            256 => Some("attnflash2_gqa_f16kv_hd256"),
            _ => None,
        };
        let c256_flash2_kern = match hd {
            64 => Some("attnflash2_c256_f16kv_hd64"),
            128 => Some("attnflash2_c256_f16kv_hd128"),
            _ => None,
        };
        let standard_flash2_kern = match hd {
            64 => Some("attnflash2_f16kv_hd64"),
            128 => Some("attnflash2_f16kv_hd128"),
            256 => Some("attnflash2_f16kv_hd256"),
            _ => None,
        };
        // The vector flash kernel (llama.cpp flash_attn_ext_vec structure) covers the
        // long-context decode shape split32 serves, at 32 KV positions per simdgroup
        // step instead of 1 — same head-size instantiations and cap gating as flash2.
        let vec_kern = match hd {
            64 => Some("attnvec_f16kv_hd64"),
            128 => Some("attnvec_f16kv_hd128"),
            256 => Some("attnvec_f16kv_hd256"),
            _ => None,
        };
        let vec_nsg: usize = attnvec_nsg(hd);
        let pipe_ok = |name: &'static str, threads: u64| {
            self.pipelines
                .get(name)
                .is_ok_and(|pl| pl.max_total_threads_per_threadgroup() >= threads)
        };
        // The split kernels REQUIRE their full NSG*32-thread threadgroup: every simdgroup
        // owns a strided KV slice, so a smaller launch would silently skip positions and
        // merge uninitialized partials. maxTotalThreadsPerThreadgroup is per-PIPELINE
        // (register pressure or a paravirtual device can push it below 1024 — GitHub's
        // macOS CI runners do), so each width is gated on its own pipeline's cap and
        // degrades to the next-narrower kernel instead of letting `encode_tg` clamp.
        let fits = |name: &'static str, threads: u64| -> Result<bool> {
            Ok(self
                .pipelines
                .get(name)?
                .max_total_threads_per_threadgroup()
                >= threads)
        };
        // The flash kernels load whole KV blocks, reading past the newest key to the next
        // block boundary, so the rows the bound buffers (the cache, or the dequant scratch
        // above) hold decide whether they may run; see `policy::select_attention`. On a
        // wrapped ring cache (`cap_rows < kv_len.max(pos + rows)`), cooperative flash runs only
        // when `policy::flash_coop_ring_fits` proves `cap_rows` is block-aligned and covers the
        // live key span; single-simdgroup flash always refuses wrapped rings through
        // `kv_cap_rows`.
        let cap_rows = a.cap_rows as usize;
        let buf_rows = (k_raw.length().min(v_raw.length()) / (nkv * hd * 2) as u64) as usize;
        let kv_cap_rows = if cap_rows > 0 && cap_rows < kv_len.max(pos as usize + rows) {
            cap_rows.min(buf_rows)
        } else {
            buf_rows
        };
        let shape = policy::AttnShape {
            f16,
            rows,
            n_head: nh,
            n_kv: nkv,
            kv_len,
            head_dim: hd,
            pos: pos as usize,
            window: a.window as usize,
            cap_rows,
            kv_cap_rows,
        };
        let split_kern = match (f16, hd > 256) {
            (true, true) => "attnsplit_hd512_f16kv",
            (true, false) => "attnsplit_f16kv",
            (false, true) => "attnsplit_hd512_f32",
            (false, false) => "attnsplit_f32",
        };
        let choice = policy::select_attention(&shape, |pipe| -> Result<bool> {
            use policy::AttnPipe as P;
            Ok(match pipe {
                P::Flash2Gqa => gqa_flash2_kern.is_some_and(|kn| pipe_ok(kn, 128)),
                P::Flash2Reduce => pipe_ok("attnflash2_gqa_reduce_f32", 32),
                P::Flash2C256 => c256_flash2_kern.is_some_and(|kn| pipe_ok(kn, 128)),
                P::Flash2C128 => pipe_ok("attnflash2_c128_f16kv_hd128", 128),
                P::Flash2 => standard_flash2_kern.is_some_and(|kn| pipe_ok(kn, 128)),
                P::Vec => vec_kern.is_some_and(|kn| pipe_ok(kn, vec_nsg as u64 * 32)),
                P::Split32 => fits(
                    if f16 {
                        "attnsplit32_f16kv"
                    } else {
                        "attnsplit32_f32"
                    },
                    1024,
                )?,
                P::Split => fits(split_kern, 256)?,
            })
        })?;
        use policy::AttnKernel as K;
        if let K::Flash2Gqa { n_splits } = choice {
            let kern = gqa_flash2_kern.expect("Flash2Gqa is chosen only for a named pipeline");
            return self.attention_gqa_split(r, a, kern, n_splits, k_raw, v_raw);
        }
        let flash = matches!(choice, K::Flash2C256 | K::Flash2C128 | K::Flash2 | K::Flash);
        let flash2 = matches!(choice, K::Flash2C256 | K::Flash2C128 | K::Flash2);
        let vec = choice == K::Vec;
        let split32 = choice == K::Split32;
        let split = choice == K::Split;
        let kern = match (choice, f16) {
            (K::Flash2Gqa { .. }, _) => unreachable!("handled above"),
            (K::Flash2C256, _) => {
                c256_flash2_kern.expect("Flash2C256 is chosen only for a named pipeline")
            }
            (K::Flash2C128, _) => "attnflash2_c128_f16kv_hd128",
            // The selection only names these where the head size has an instantiation.
            (K::Flash2, _) => {
                standard_flash2_kern.expect("Flash2 is chosen only for a named pipeline")
            }
            (K::Flash, _) => "attnflash_f16kv",
            (K::Vec, _) => vec_kern.expect("Vec is chosen only for a named pipeline"),
            (K::Split32, true) => "attnsplit32_f16kv",
            (K::Split, _) => split_kern,
            (K::Plain, true) => "attention_f16kv",
            (K::Split32, false) => "attnsplit32_f32",
            (K::Plain, false) => "attention_f32",
        };
        if vec && self.try_attention_decode_split(r, a, f16, k_raw, v_raw, None)? {
            return Ok(());
        }
        let pso = self.pipelines.get(kern)?;
        let p = a.params_bytes();
        if flash {
            // Cast q to a transient f16 buffer (one pass), then one flash dispatch:
            // one simdgroup per (8-query tile, head).
            let n = rows * nh * hd;
            // Pooled q-cast scratch (cast overwrites all `n`); tag 22 for the f16 flash.
            let qh = self.scratch_buf((n * 2).max(4).div_ceil(4), 22)?;
            let cast = self.pipelines.get("cast_f32_f16")?;
            self.encode(
                r,
                &cast,
                &[bq.as_ref(), qh.as_ref()],
                &(n as u32).to_ne_bytes(),
                n,
            );
            // flash2 runs 4 cooperating simdgroups per (query tile, head) threadgroup
            let tgw = if flash2 { 128 } else { 32 };
            self.encode_tg(
                r,
                &pso,
                &[qh.as_ref(), k_raw, v_raw, bd.as_ref()],
                &p,
                rows.div_ceil(8) * nh * tgw,
                tgw,
            );
        } else {
            // One simdgroup per (query, head); split/vec kernels use NSG simdgroups
            // per pair, grid still exactly rows*n_head threadgroups.
            let nsg = if vec {
                vec_nsg
            } else if split32 {
                32
            } else if split {
                8
            } else {
                1
            };
            self.encode_tg(
                r,
                &pso,
                &[bq.as_ref(), k_raw, v_raw, bd.as_ref()],
                &p,
                rows * nh * nsg * 32,
                nsg * 32,
            );
        }
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    // LFM3 attention output gate, one sigmoid per (row, head).
    pub(super) fn head_gate(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { r, .. } = cx;
        let Op::HeadGate {
            x,
            gate,
            dst,
            rows,
            n_head,
            head_dim,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::HeadGate` here");
        };
        let total = (rows * n_head * head_dim) as usize;
        let bx = self.ensure_device(r, x)?;
        let bg = self.ensure_device(r, gate)?;
        let bd = self.dev_dst(r, dst, total)?;
        let pso = self.pipelines.get("head_gate_f32")?;
        let mut p = (total as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&head_dim.to_ne_bytes());
        self.encode_w(
            r,
            &pso,
            &[bx.as_ref(), bg.as_ref(), bd.as_ref()],
            1 << 2,
            &p,
            total,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }
}
