//! `run_op`'s arms for attention, its temperature and its output gate.

use super::*;

/// One side's f16 dequant scratch; `None` where the attention reads the cache itself.
type KvScratch = Option<Arc<MtlBuffer>>;

/// What the steps of the `Op::Attention` arm share: the shape as this execution reads it (the
/// live position already applied) and the buffers every path binds.
struct AttnCall<'a> {
    rows: usize,
    kv_len: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    scale: f32,
    window: u32,
    pos: u32,
    canvas_lo: Option<usize>,
    k_cache: TensorId,
    v_cache: TensorId,
    dst: TensorId,
    kbuf: &'a crate::MetalBuffer,
    vbuf: &'a crate::MetalBuffer,
    bq: Arc<MtlBuffer>,
    bd: Arc<MtlBuffer>,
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
        let bx = self.ensure_device(r, x)?;
        let bd = self.dev_dst(r, dst, total)?;
        let pso = self.pipelines.get("attn_temp_f32")?;
        let mut p = Vec::with_capacity(24);
        for w in [n, total32, pos, floor_scale, scale.to_bits(), offset] {
            p.extend_from_slice(&w.to_ne_bytes());
        }
        self.encode_w(r, &pso, &[bx.as_ref(), bd.as_ref()], 1 << 1, &p, total);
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
        // DeepSeek V4's compressed key segment (`Op::Attention::comp`) has no Metal kernel:
        // its only consumer has a head wider than this backend's attention bound below,
        // so a kernel here would serve no model. Refuse it rather than attend the raw
        // keys alone.
        infr_core::graph::check_attention(g, op).map_err(Error::Unsupported)?;
        if comp.is_some() {
            return Err(Error::Unsupported(
                "metal attention: Op::Attention::comp (DeepSeek V4's compressed keys) has \
                 no Metal kernel"
                    .into(),
            ));
        }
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
        if hd > 256 {
            return Err(Error::Unsupported(format!(
                "metal attention: head_dim {hd} exceeds MAX_HD 256 (shader acc[] cap)"
            )));
        }
        // Read K/V straight from the bound cache buffers on-device (no host materialize):
        // f16 caches use the half-typed kernel, f32 caches the plain one. The WriteKv above
        // wrote this same buffer earlier in the batch; hazard tracking makes it visible here.
        let kbuf = metal_buf(bindings.get(k_cache).expect("metal: unbound k_cache"));
        let vbuf = metal_buf(bindings.get(v_cache).expect("metal: unbound v_cache"));
        let bq = self.ensure_device(r, q)?;
        let bd = self.dev_dst(r, dst, rows * nh * hd)?;
        // DiffusionGemma canvas denoise (docs/models/diffusion-gemma.md, `AttnMask::Canvas`):
        // EVERY row attends the SAME fixed bidirectional `[lo, kv_len)`, ignoring its own
        // causal position entirely. `window` stays meaningless for it (the dedicated
        // canvas kernel below never reads the field) — extract `lo` separately and route
        // around the ordinary flash/split/vec tiers further down (see `canvas_lo`'s use).
        if matches!(mask, infr_core::graph::AttnMask::BidirectionalSwa(_)) {
            return Err(Error::Unsupported(
                "metal attention: AttnMask::BidirectionalSwa is not supported on Metal".into(),
            ));
        }
        let canvas_lo = match mask {
            infr_core::graph::AttnMask::Canvas { lo } => Some(lo),
            _ => None,
        };
        let window: u32 = match mask {
            infr_core::graph::AttnMask::Causal => 0,
            infr_core::graph::AttnMask::SlidingWindow(w) => w as u32,
            infr_core::graph::AttnMask::Canvas { .. } => 0,
            infr_core::graph::AttnMask::BidirectionalSwa(_)
            | infr_core::graph::AttnMask::BidirectionalLeftWindow(_)
            | infr_core::graph::AttnMask::BidirectionalAlibi { .. } => {
                return Err(Error::Unsupported(format!(
                    "metal attention: mask {mask:?} is not yet implemented"
                )));
            }
        };
        // Canvas is a denoise-prefill mask, never autoregressive decode, so it should
        // never reach the record-once replay tape (rows==1, dyn-pos) — no dyn-pos canvas
        // kernel exists. Fail loudly instead of silently running the wrong (causal) tape.
        if canvas_lo.is_some() && r.posbuf.is_some() {
            return Err(Error::Unsupported(
                "metal attention: AttnMask::Canvas on a decode-replay tape is unexpected \
                 (canvas is a denoise-prefill mask) — no dyn-pos canvas kernel exists"
                    .into(),
            ));
        }
        // Q8_0's attention family (attention_q8kv/attnvec_q8kv/attnflash2_q8kv_*) has no
        // split-canvas sibling — only the f16 path below (native cache or the
        // dequant-prepass scratch, which covers every other KV dtype) supports canvas.
        if canvas_lo.is_some()
            && (g.desc(k_cache).dtype == DType::Q8_0 || g.desc(v_cache).dtype == DType::Q8_0)
        {
            return Err(Error::Unsupported(
                "metal attention: AttnMask::Canvas over a Q8_0 KV cache has no kernel yet \
                 — f16 cache (native or block-quant dequant-prepassed) only so far"
                    .into(),
            ));
        }
        let a = AttnCall {
            rows,
            kv_len,
            nh,
            nkv,
            hd,
            scale,
            window,
            pos,
            canvas_lo,
            k_cache,
            v_cache,
            dst,
            kbuf,
            vbuf,
            bq,
            bd,
        };
        // Per-head attention sinks (deepseek4, `Op::Attention::sinks`) and the CSA top-k
        // score bias (`Op::Attention::key_bias`) live in exactly ONE kernel family
        // (`ATTN_SINKS_KERNEL`/`ATTN_BIAS_KERNEL`/`ATTN_SINKS_BIAS_KERNEL` in
        // attention.metal), combinable — DeepSeek V4's CSA layers carry both. None of the
        // split / flash / vec / q8 tiers below knows about either, and a tier that quietly
        // ignored one would produce a plausible softmax over the wrong denominator/scores
        // — so route here unconditionally and refuse the shapes this family cannot serve.
        if sinks.is_some() || key_bias.is_some() {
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
        // DiffusionGemma canvas denoise (docs/models/diffusion-gemma.md, `AttnMask::Canvas`):
        // route straight to the dedicated split-KV canvas kernel (`ATTNSPLIT_CANVAS_KERNEL`
        // in attention.metal) instead of the flash/vec/plain routing below — none of those
        // tiers can express a bound that's the SAME for every row regardless of its own
        // position. Mirrors the Vulkan adapter forcing the split-K tier whenever
        // `canvas_lo` is set (`split_ok`/`canvas_lo` in `infr-vulkan`'s
        // `adapter/lower/attention/route.rs`). `k_raw`/`v_raw` above already resolve to an f16
        // view for every KV dtype this reaches (Q8_0 was rejected earlier — no split-canvas
        // sibling for it yet).
        // The `attention_canvas_*` parity tests compare this branch with the CPU reference; the CI
        // runner takes the 8-wide kernel (docs/backends/metal.md).
        if let Some(lo) = canvas_lo {
            return self.attention_canvas(r, &a, lo, f16, k_raw, v_raw);
        }
        self.attention_causal(r, &a, f16, k_raw, v_raw)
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
            kv_len,
            nh,
            nkv,
            hd,
            scale,
            window,
            pos,
            canvas_lo,
            k_cache,
            v_cache,
            dst,
            kbuf,
            vbuf,
            ref bq,
            ref bd,
        } = a;
        let (kdt, vdt) = (g.desc(k_cache).dtype, g.desc(v_cache).dtype);
        if canvas_lo.is_some() || r.posbuf.is_some() {
            return Err(Error::Unsupported(
                "metal attention: sinks/key_bias under AttnMask::Canvas or on a \
                 decode-replay tape have no kernel (that family is causal/SWA, static)"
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
        let mut p = (rows as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(kv_len as u32).to_ne_bytes());
        p.extend_from_slice(&(nh as u32).to_ne_bytes());
        p.extend_from_slice(&(nkv as u32).to_ne_bytes());
        p.extend_from_slice(&(hd as u32).to_ne_bytes());
        p.extend_from_slice(&scale.to_ne_bytes());
        p.extend_from_slice(&window.to_ne_bytes());
        p.extend_from_slice(&pos.to_ne_bytes());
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
            kv_len,
            nh,
            nkv,
            hd,
            scale,
            window,
            pos,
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
        let kern = dyn_attnvec_kern(g.desc(k_cache).dtype, hd);
        let nsg = attnvec_nsg(hd);
        let pso = self.pipelines.get(kern)?;
        let mut p = (rows as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(kv_len as u32).to_ne_bytes());
        p.extend_from_slice(&(nh as u32).to_ne_bytes());
        p.extend_from_slice(&(nkv as u32).to_ne_bytes());
        p.extend_from_slice(&(hd as u32).to_ne_bytes());
        p.extend_from_slice(&scale.to_ne_bytes());
        p.extend_from_slice(&window.to_ne_bytes());
        p.extend_from_slice(&pos.to_ne_bytes());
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
            kv_len,
            nh,
            nkv,
            hd,
            scale,
            window,
            pos,
            canvas_lo,
            k_cache,
            v_cache,
            dst,
            kbuf,
            vbuf,
            ref bq,
            ref bd,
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
        // Canvas never takes this fast path: `nat4_kern` reads `pos + ti`/`window` like
        // every other non-canvas kernel here, with no notion of a per-row-independent
        // `[lo, kv_len)` reach.
        if kdt == vdt
            && rows <= 8
            && canvas_lo.is_none()
            && let Some(kern) = nat4_kern()
        {
            let nsg = attnvec_nsg(hd);
            let cap_ok = self
                .pipelines
                .get(kern)
                .is_ok_and(|pl| pl.max_total_threads_per_threadgroup() >= nsg as u64 * 32);
            if cap_ok {
                let pso = self.pipelines.get(kern)?;
                let mut p = (rows as u32).to_ne_bytes().to_vec();
                p.extend_from_slice(&(kv_len as u32).to_ne_bytes());
                p.extend_from_slice(&(nh as u32).to_ne_bytes());
                p.extend_from_slice(&(nkv as u32).to_ne_bytes());
                p.extend_from_slice(&(hd as u32).to_ne_bytes());
                p.extend_from_slice(&scale.to_ne_bytes());
                p.extend_from_slice(&window.to_ne_bytes());
                p.extend_from_slice(&pos.to_ne_bytes());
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
        let ne = kv_len * nkv * hd;
        // f16 dequant scratch, pooled per tag rather than freshly allocated per layer per
        // token (one buffer serves every layer and, grown as `kv_len` does, every depth;
        // the dequant overwrites `ne` elements). Distinct K/V tags so both sides stay live
        // simultaneously. This static-decode path never tapes, and the serial walk's
        // automatic hazard tracking serializes reuse. Padded like the cache itself
        // (`policy::KV_ROW_ALIGN`), so a prefill over the scratch keeps the flash path;
        // the tail rows are zero or an earlier dequant, so finite.
        let scratch_rows = kv_len
            .max(pos as usize + rows)
            .next_multiple_of(policy::KV_ROW_ALIGN);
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
            nkv,
            hd,
            scale,
            window,
            pos,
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
            let mut p = (rows as u32).to_ne_bytes().to_vec();
            p.extend_from_slice(&(kv_len as u32).to_ne_bytes());
            p.extend_from_slice(&(nh as u32).to_ne_bytes());
            p.extend_from_slice(&(nkv as u32).to_ne_bytes());
            p.extend_from_slice(&(hd as u32).to_ne_bytes());
            p.extend_from_slice(&scale.to_ne_bytes());
            p.extend_from_slice(&window.to_ne_bytes());
            p.extend_from_slice(&pos.to_ne_bytes());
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
        let mut p = (rows as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(kv_len as u32).to_ne_bytes());
        p.extend_from_slice(&(nh as u32).to_ne_bytes());
        p.extend_from_slice(&(nkv as u32).to_ne_bytes());
        p.extend_from_slice(&(hd as u32).to_ne_bytes());
        p.extend_from_slice(&scale.to_ne_bytes());
        p.extend_from_slice(&window.to_ne_bytes());
        p.extend_from_slice(&pos.to_ne_bytes());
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

    /// DiffusionGemma's canvas denoise: the split-KV kernels over the fixed `[lo, kv_len)`.
    fn attention_canvas(
        &self,
        r: &mut Resident,
        a: &AttnCall<'_>,
        lo: usize,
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
            dst,
            ref bq,
            ref bd,
            ..
        } = a;
        let split32_name = if f16 {
            "attention_canvas32_f16kv"
        } else {
            "attention_canvas32_f32"
        };
        let split_name = if f16 {
            "attention_canvas_f16kv"
        } else {
            "attention_canvas_f32"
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
        let (kern, nsg) = if hd <= 128 && fits(split32_name, 1024)? {
            (split32_name, 32usize)
        } else if fits(split_name, 256)? {
            (split_name, 8usize)
        } else {
            return Err(Error::Unsupported(format!(
                "metal attention: canvas split kernel {split_name} doesn't fit this \
                 device's threadgroup cap"
            )));
        };
        let pso = self.pipelines.get(kern)?;
        let mut p = (rows as u32).to_ne_bytes().to_vec();
        // Repurposed `kv_len` slot (dead in this kernel — see the macro's doc): the
        // canvas `lo`, identical for every row.
        p.extend_from_slice(&(lo as u32).to_ne_bytes());
        p.extend_from_slice(&(nh as u32).to_ne_bytes());
        p.extend_from_slice(&(nkv as u32).to_ne_bytes());
        p.extend_from_slice(&(hd as u32).to_ne_bytes());
        p.extend_from_slice(&scale.to_ne_bytes());
        // window: unread by this kernel.
        p.extend_from_slice(&0u32.to_ne_bytes());
        // Repurposed `pos` slot: the fixed causal end `kv_len - 1`, identical for
        // every row (not `pos + ti`).
        p.extend_from_slice(&((kv_len - 1) as u32).to_ne_bytes());
        self.encode_tg(
            r,
            &pso,
            &[bq.as_ref(), k_raw, v_raw, bd.as_ref()],
            &p,
            rows * nh * nsg * 32,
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
            scale,
            window,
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
        // above) hold decide whether they may run; see `policy::select_attention`.
        let shape = policy::AttnShape {
            f16,
            rows,
            n_head: nh,
            kv_len,
            head_dim: hd,
            pos: pos as usize,
            kv_cap_rows: (k_raw.length().min(v_raw.length()) / (nkv * hd * 2) as u64) as usize,
        };
        let choice = policy::select_attention(&shape, |pipe| -> Result<bool> {
            use policy::AttnPipe as P;
            Ok(match pipe {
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
                P::Split => fits(
                    if f16 {
                        "attnsplit_f16kv"
                    } else {
                        "attnsplit_f32"
                    },
                    256,
                )?,
            })
        })?;
        use policy::AttnKernel as K;
        let flash = matches!(choice, K::Flash2C128 | K::Flash2 | K::Flash);
        let flash2 = matches!(choice, K::Flash2C128 | K::Flash2);
        let vec = choice == K::Vec;
        let split32 = choice == K::Split32;
        let split = choice == K::Split;
        let kern = match (choice, f16) {
            (K::Flash2C128, _) => "attnflash2_c128_f16kv_hd128",
            // The selection only names these where the head size has an instantiation.
            (K::Flash2, _) => {
                standard_flash2_kern.expect("Flash2 is chosen only for a named pipeline")
            }
            (K::Flash, _) => "attnflash_f16kv",
            (K::Vec, _) => vec_kern.expect("Vec is chosen only for a named pipeline"),
            (K::Split32, true) => "attnsplit32_f16kv",
            (K::Split, true) => "attnsplit_f16kv",
            (K::Plain, true) => "attention_f16kv",
            (K::Split32, false) => "attnsplit32_f32",
            (K::Split, false) => "attnsplit_f32",
            (K::Plain, false) => "attention_f32",
        };
        let pso = self.pipelines.get(kern)?;
        let mut p = (rows as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(kv_len as u32).to_ne_bytes());
        p.extend_from_slice(&(nh as u32).to_ne_bytes());
        p.extend_from_slice(&(nkv as u32).to_ne_bytes());
        p.extend_from_slice(&(hd as u32).to_ne_bytes());
        p.extend_from_slice(&scale.to_ne_bytes());
        p.extend_from_slice(&window.to_ne_bytes());
        p.extend_from_slice(&pos.to_ne_bytes());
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
