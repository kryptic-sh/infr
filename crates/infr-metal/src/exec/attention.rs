//! `run_op`'s arms for attention, the KV-cache write, MLA and the DeepSeek V4 compressor.

use super::*;

/// Capacity of `mla_f16kv_one`'s `float q_full[]` — the absorbed+roped query, `kv_lora_rank +
/// qk_rope_dim` wide.
///
/// MIRRORS `constant constexpr uint MLA_MAX_KEY_LEN` in `shaders/attention.metal`. The kernel
/// cannot reject a dispatch that does not fit, so the `Op::Mla` arm checks it here;
/// `mla_shader_bounds_match_host` parses the shader source and fails if the two ever drift.
pub(crate) const MLA_MAX_KEY_LEN: u32 = 576;

/// Capacity of `mla_f16kv_one`'s `float vacc[]` — the V accumulator, `kv_lora_rank` wide.
/// MIRRORS `constant constexpr uint MLA_MAX_KV_LORA_RANK` in `shaders/attention.metal`; see
/// [`MLA_MAX_KEY_LEN`].
pub(crate) const MLA_MAX_KV_LORA_RANK: u32 = 512;

/// Refuse an `Op::WriteKv` that would write past the end of its cache (`cache_elems` declared
/// elements, rows `rs` wide). Metal's writers index rows directly by position, with no ring wrap.
/// A replay tape (`dynamic_pos`) reads the position from the positions buffer on the GPU, so only
/// the rows-fit-at-all bound is checkable when recording; the baked `pos` is not the replayed one.
pub(super) fn check_kv_write(
    cache_elems: usize,
    rows: usize,
    rs: usize,
    pos: usize,
    dynamic_pos: bool,
) -> std::result::Result<(), String> {
    let cap_rows = cache_elems / rs.max(1);
    let first = if dynamic_pos { 0 } else { pos };
    match first.checked_add(rows) {
        Some(end) if end <= cap_rows => Ok(()),
        _ if dynamic_pos => Err(format!(
            "metal Op::WriteKv: {rows} rows exceed the KV cache's {cap_rows} rows \
             (row width {rs})"
        )),
        _ => Err(format!(
            "metal Op::WriteKv: {rows} rows at position {pos} overrun the KV cache's \
             {cap_rows} rows (row width {rs})"
        )),
    }
}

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

    pub(super) fn write_kv(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::WriteKv {
            src,
            cache,
            rows,
            row_stride,
            pos,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::WriteKv` here");
        };
        // Stateful cast-copy of `rows` rows into the persistent KV buffer, on the GPU so it
        // stays in the batch (a host write would force a per-layer flush). Metal's hazard
        // tracking orders this write before the Attention that reads the same cache buffer.
        let (rows, rs, mut pos) = (rows as usize, row_stride as usize, pos as usize);
        if let (Some(dp), 1) = (r.dynpos, rows) {
            pos = dp as usize;
        }
        let bsrc = self.ensure_device(r, src)?;
        let cbuf = metal_buf(
            bindings
                .get(cache)
                .expect("metal backend: unbound KV cache"),
        );
        // Metal has no ring wrap (`kv_swa_ring: false`) and no general check upstream
        // bounds a write by the cache (only the MTP head asserts its own
        // `start_pos + rows <= max_ctx`), so refuse one that would land past the end.
        check_kv_write(g.desc(cache).numel(), rows, rs, pos, r.posbuf.is_some())
            .map_err(Error::Unsupported)?;
        let base = pos * rs;
        let n = rows * rs;
        if let Some(posbuf) = r.posbuf.clone() {
            // Recording a replay tape: the row offset must come from the positions buffer
            // (the baked `pos` is this token's only) — f16/q8/q4_0/iq4_nl cache
            // guaranteed by the gate; the quantizing variants run one thread per block.
            let dt = g.desc(cache).dtype;
            let kern = match dt {
                DType::Q8_0 => "writekv_dyn_q8",
                DType::Q4_0 => "writekv_dyn_q4_0",
                DType::Iq4Nl => "writekv_dyn_iq4_nl",
                _ => "writekv_dyn_f16",
            };
            let pso = self.pipelines.get(kern)?;
            let mut p = (n as u32).to_ne_bytes().to_vec();
            p.extend_from_slice(&(rs as u32).to_ne_bytes());
            let threads = if matches!(dt, DType::Q8_0 | DType::Q4_0 | DType::Iq4Nl) {
                n / 32
            } else {
                n
            };
            self.encode_w(
                r,
                &pso,
                &[bsrc.as_ref(), &cbuf.raw, &posbuf],
                1 << 1,
                &p,
                threads,
            );
        } else {
            // Static per-token write. The decoupled quant formats (block quants, bf16,
            // turbo) force static decode (the replay gate rejects them), so their WriteKv
            // only ever lands here — one thread per block (32-elem blocks, 128 for turbo)
            // or per element (dense). `base` is in elements; each quantize kernel converts
            // to its block byte offset internally.
            let dt = g.desc(cache).dtype;
            let kern = match dt {
                DType::Q8_0 => "writekv_q8",
                DType::F16 => "writekv_f16",
                DType::Q4_0 => "writekv_q4_0",
                DType::Q4_1 => "writekv_q4_1",
                DType::Q5_0 => "writekv_q5_0",
                DType::Q5_1 => "writekv_q5_1",
                DType::Iq4Nl => "writekv_iq4_nl",
                DType::Bf16 => "writekv_bf16",
                DType::Turbo2 => "writekv_turbo2",
                DType::Turbo3 => "writekv_turbo3",
                DType::Turbo4 => "writekv_turbo4",
                _ => "writekv_f32",
            };
            let pso = self.pipelines.get(kern)?;
            let mut p = (n as u32).to_ne_bytes().to_vec();
            p.extend_from_slice(&(base as u32).to_ne_bytes());
            // Per-format thread counts (block quants n/32, turbo n/128, dense n) — from
            // the KV-quant work on main; `encode_w` with write-mask 1<<1 (WriteKv writes
            // only the cache at binding index 1) — from #15's concurrent-replay barriers.
            let threads = match dt {
                DType::Q8_0
                | DType::Q4_0
                | DType::Q4_1
                | DType::Q5_0
                | DType::Q5_1
                | DType::Iq4Nl => n / 32,
                DType::Turbo2 | DType::Turbo3 | DType::Turbo4 => n / 128,
                _ => n,
            };
            self.encode_w(r, &pso, &[bsrc.as_ref(), &cbuf.raw], 1 << 1, &p, threads);
        }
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
        let canvas_lo = match mask {
            infr_core::graph::AttnMask::Canvas { lo } => Some(lo),
            _ => None,
        };
        let window: u32 = match mask {
            infr_core::graph::AttnMask::Causal => 0,
            infr_core::graph::AttnMask::SlidingWindow(w) => w as u32,
            infr_core::graph::AttnMask::Canvas { .. } => 0,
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
        // `adapter/lower/attention.rs`). `k_raw`/`v_raw` above already resolve to an f16
        // view for every KV dtype this reaches (Q8_0 was rejected earlier — no split-canvas
        // sibling for it yet).
        // UNVERIFIED: this whole branch is Phase D's blind Metal work — never run on
        // hardware; CPU + Vulkan remain the validated references for Canvas.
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
        if kdt == vdt && rows <= 8 && canvas_lo.is_none() {
            if let Some(kern) = nat4_kern() {
                let nsg = attnvec_nsg(hd);
                let cap_ok = self
                    .pipelines
                    .get(kern)
                    .map(|pl| pl.max_total_threads_per_threadgroup() >= nsg as u64 * 32)
                    .unwrap_or(false);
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
                .map(|pl| pl.max_total_threads_per_threadgroup() >= 128)
                .unwrap_or(false)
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
                    .map(|pl| pl.max_total_threads_per_threadgroup() >= vnsg as u64 * 32)
                    .unwrap_or(false)
            });
        let kern = if vq8 {
            vq8_kern.unwrap()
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
                .map(|pl| pl.max_total_threads_per_threadgroup() >= threads)
                .unwrap_or(false)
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
            (K::Flash2, _) => standard_flash2_kern.unwrap(),
            (K::Flash, _) => "attnflash_f16kv",
            (K::Vec, _) => vec_kern.unwrap(),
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

    pub(super) fn mla(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::Mla {
            q,
            k_cache,
            wk_b,
            wv_b,
            dst,
            rows,
            kv_len,
            n_head,
            q_head_dim,
            kv_lora_rank,
            qk_nope_dim,
            qk_rope_dim,
            v_head_dim,
            scale,
            mask,
            pos,
            theta,
            freq_factors,
            key_bias,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::Mla` here");
        };
        if let Some(b) = key_bias {
            infr_core::graph::check_score_bias(g, b, rows, kv_len, "Op::Mla key_bias")
                .map_err(Error::Unsupported)?;
        }
        // MLA attention (DeepSeek V2/V3 absorbed form), ported from the Vulkan mla.comp:
        // the kernel reads the K cache in its native f16 (`device const half*`, one half per
        // element — the Metal layout, not Vulkan's u32-packed-pair), so an f16 cache is
        // required here just as it is there. One thread per (token, head) does absorption,
        // internal rope, two-pass SDPA and the wv_b output projection. `freq_factors`
        // (YaRN divisors) selects the `mla_f16kv_ff` twin, which divides its q_pe angle by
        // the bound per-pair divisor.
        if g.desc(k_cache).dtype != DType::F16 {
            return Err(Error::Unsupported(
                "metal Op::Mla: f16 KV cache required (kernel reads the cache as f16 \
                 halves — no unpacked/dense path yet)"
                    .into(),
            ));
        }
        // `mla_f16kv_one` keeps the absorbed query and the V accumulator in FIXED-size
        // private arrays, and an MSL array write past its end is undefined — corrupted
        // neighbouring stack slots, not a fault. The kernel cannot refuse the work; this
        // is the last place that can, and it still has the dims to name.
        if kv_lora_rank + qk_rope_dim > MLA_MAX_KEY_LEN || kv_lora_rank > MLA_MAX_KV_LORA_RANK {
            return Err(Error::Unsupported(format!(
                "metal Op::Mla: dims exceed mla_f16kv's fixed scratch arrays — \
                 kv_lora_rank {kv_lora_rank} + qk_rope_dim {qk_rope_dim} = key_len {} \
                 (max {MLA_MAX_KEY_LEN}), kv_lora_rank max {MLA_MAX_KV_LORA_RANK}",
                kv_lora_rank + qk_rope_dim
            )));
        }
        let key_len = (kv_lora_rank + qk_rope_dim) as usize;
        let cache_cap_rows = (g.desc(k_cache).numel() / key_len.max(1)) as u32;
        // `canvas_lo` rides its own params field rather than sharing `window`: the kernel's
        // causal arm reads `window` too (a causal mask with a window narrows `lo`), so one
        // repurposed slot could not carry both meanings.
        let (mask_type, window, canvas_lo) = match mask {
            infr_core::graph::AttnMask::Causal => (0u32, 0u32, 0u32),
            infr_core::graph::AttnMask::SlidingWindow(w) => (1u32, w as u32, 0u32),
            infr_core::graph::AttnMask::Canvas { lo } => (2u32, 0u32, lo as u32),
        };
        let bq = self.ensure_device(r, q)?;
        let bcache = metal_buf(
            bindings
                .get(k_cache)
                .expect("metal backend: unbound KV cache"),
        );
        let bwk = self.weight_buf(wk_b, CacheUse::NonLinear, g, bindings)?;
        let bwv = self.weight_buf(wv_b, CacheUse::NonLinear, g, bindings)?;
        let bff = freq_factors.map(|f| self.ensure_device(r, f)).transpose()?;
        // deepseek32's `[rows, kv_len]` additive top-k score mask (`Op::TopkMask`'s
        // output); `None` on deepseek2, which keeps the exact kernel it always took.
        let bkb = key_bias.map(|b| self.ensure_device(r, b)).transpose()?;
        let bd = self.dev_dst(
            r,
            dst,
            (rows as usize) * (n_head as usize) * (v_head_dim as usize),
        )?;
        // MlaParams, byte layout mirrored from recorder.mla's 60-byte push constant.
        let mut p = rows.to_ne_bytes().to_vec();
        p.extend_from_slice(&kv_len.to_ne_bytes());
        p.extend_from_slice(&n_head.to_ne_bytes());
        p.extend_from_slice(&q_head_dim.to_ne_bytes());
        p.extend_from_slice(&kv_lora_rank.to_ne_bytes());
        p.extend_from_slice(&qk_nope_dim.to_ne_bytes());
        p.extend_from_slice(&qk_rope_dim.to_ne_bytes());
        p.extend_from_slice(&v_head_dim.to_ne_bytes());
        p.extend_from_slice(&scale.to_ne_bytes());
        p.extend_from_slice(&pos.to_ne_bytes());
        p.extend_from_slice(&mask_type.to_ne_bytes());
        p.extend_from_slice(&window.to_ne_bytes());
        p.extend_from_slice(&theta.to_ne_bytes());
        p.extend_from_slice(&cache_cap_rows.to_ne_bytes());
        p.extend_from_slice(&canvas_lo.to_ne_bytes());
        let pso = match (bff.is_some(), bkb.is_some()) {
            (false, false) => self.pipelines.get("mla_f16kv")?,
            (true, false) => self.pipelines.get("mla_f16kv_ff")?,
            (false, true) => self.pipelines.get("mla_f16kv_bias")?,
            (true, true) => self.pipelines.get("mla_f16kv_ff_bias")?,
        };
        let threads = (rows as usize) * (n_head as usize);
        let mut bufs: Vec<&MtlBuffer> = vec![
            bq.as_ref(),
            &bcache.raw,
            bwk.as_ref(),
            bwv.as_ref(),
            bd.as_ref(),
        ];
        // ff then kbias, both after dst — the buffer indices each `mla_f16kv*` entry
        // point declares.
        if let Some(bff) = &bff {
            bufs.push(bff.as_ref());
        }
        if let Some(bkb) = &bkb {
            bufs.push(bkb.as_ref());
        }
        self.encode_tg_w(r, &pso, &bufs, 1 << 4, &p, threads, 0);
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn lightning_indexer(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::LightningIndexer {
            q,
            k_cache,
            weights,
            dst,
            rows,
            kv_len,
            n_head,
            head_dim,
            top_k,
            scale,
            pos,
            block_ratio,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::LightningIndexer` here");
        };
        if block_ratio == 0 {
            return Err(Error::Unsupported(
                "metal Op::LightningIndexer: block_ratio 0 — a key covers at least one \
                 position"
                    .into(),
            ));
        }
        // DeepSeek V3.2's top-k key selector, ported from the Vulkan
        // `lightning_indexer.comp`: one threadgroup of 256 threads per query row scores
        // every cached key and then runs `top_k` argmax rounds over those scores. Like
        // `Op::Mla` the kernel reads the cache in its native f16 (`device const half*`).
        if g.desc(k_cache).dtype != DType::F16 {
            return Err(Error::Unsupported(
                "metal Op::LightningIndexer: f16 indexer KV cache required (kernel reads \
                 the cache as f16 halves — no unpacked/dense path yet)"
                    .into(),
            ));
        }
        // Every output slot must name a key that exists. llama.cpp clamps at graph-build
        // time (`n_top_k = min(indexer_score->ne[0], n_indexer_top_k)`); the kernel cannot
        // refuse the work, so refuse it here rather than emit a duplicated index.
        if kv_len == 0 || top_k == 0 {
            return Err(Error::Unsupported(format!(
                "metal Op::LightningIndexer: kv_len {kv_len} / top_k {top_k} — an \
                 indexer over no keys selects nothing; the caller skips it (and its \
                 TopkMask)"
            )));
        }
        if top_k > kv_len {
            return Err(Error::Unsupported(format!(
                "metal Op::LightningIndexer: top_k {top_k} exceeds kv_len {kv_len} — \
                 there are not that many keys to name"
            )));
        }
        // Key `j` is row `j` — no ring fold (see `Op::LightningIndexer`'s doc: causal
        // masking makes position 0 eligible for every query, so a wrapped cache has
        // already lost a key this op must score). Refuse one rather than read a row that
        // holds another position.
        let cap_rows = (g.desc(k_cache).numel() / (head_dim as usize).max(1)) as u32;
        if cap_rows < kv_len {
            return Err(Error::Unsupported(format!(
                "metal Op::LightningIndexer: indexer cache holds {cap_rows} rows but \
                 kv_len is {kv_len} — a wrapped indexer cache has already lost keys this \
                 op must score"
            )));
        }
        let bq = self.ensure_device(r, q)?;
        let bw = self.ensure_device(r, weights)?;
        let bcache = metal_buf(
            bindings
                .get(k_cache)
                .expect("metal backend: unbound indexer KV cache"),
        );
        // Score scratch — the `[n_kv, n_tokens]` tensor llama.cpp materializes too. Phase 1
        // fills every slot the row reads before phase 2 reads any of them.
        let bs = self.scratch_buf((rows as usize) * (kv_len as usize), 23)?;
        let bd = self.dev_dst(r, dst, (rows as usize) * (top_k as usize))?;
        // LidxParams, byte layout mirrored from recorder.lightning_indexer's push constant.
        let mut p = rows.to_ne_bytes().to_vec();
        p.extend_from_slice(&kv_len.to_ne_bytes());
        p.extend_from_slice(&n_head.to_ne_bytes());
        p.extend_from_slice(&head_dim.to_ne_bytes());
        p.extend_from_slice(&top_k.to_ne_bytes());
        p.extend_from_slice(&scale.to_ne_bytes());
        p.extend_from_slice(&pos.to_ne_bytes());
        p.extend_from_slice(&block_ratio.to_ne_bytes());
        let pso = self.pipelines.get("lightning_indexer_f16kv")?;
        let bufs: Vec<&MtlBuffer> = vec![
            bq.as_ref(),
            &bcache.raw,
            bw.as_ref(),
            bs.as_ref(),
            bd.as_ref(),
        ];
        // ONE threadgroup per row — the kernel reads its row from
        // `threadgroup_position_in_grid`, so the thread count must be an exact multiple of
        // the width actually launched. Metal clamps a requested width to the pipeline's
        // `maxTotalThreadsPerThreadgroup`, so ask the pipeline first instead of assuming
        // 256 and silently getting two threadgroups per row on a device that caps lower.
        let tgw = 256
            .min(pso.max_total_threads_per_threadgroup() as usize)
            .max(1);
        // scratch (3) and dst (4) are the writes.
        self.encode_tg_w(
            r,
            &pso,
            &bufs,
            (1 << 3) | (1 << 4),
            &p,
            (rows as usize) * tgw,
            tgw,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn topk_mask(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { r, .. } = cx;
        let Op::TopkMask {
            idx,
            dst,
            rows,
            kv_len,
            top_k,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::TopkMask` here");
        };
        // Every index the scatter writes must land inside the mask row; the kernel cannot
        // refuse the dispatch and an out-of-range device write is undefined. Same bound
        // `Op::LightningIndexer` enforces on the indices it produces.
        if kv_len == 0 || top_k == 0 {
            return Err(Error::Unsupported(format!(
                "metal Op::TopkMask: kv_len {kv_len} / top_k {top_k} — a mask over no \
                 keys selects nothing; the caller skips it"
            )));
        }
        if top_k > kv_len {
            return Err(Error::Unsupported(format!(
                "metal Op::TopkMask: top_k {top_k} exceeds kv_len {kv_len} — the indices \
                 cannot all name keys inside the mask row"
            )));
        }
        let bi = self.ensure_device(r, idx)?;
        let bd = self.dev_dst(r, dst, (rows as usize) * (kv_len as usize))?;
        let mut p = rows.to_ne_bytes().to_vec();
        p.extend_from_slice(&kv_len.to_ne_bytes());
        p.extend_from_slice(&top_k.to_ne_bytes());
        let pso = self.pipelines.get("topk_mask_f32")?;
        self.encode_w(
            r,
            &pso,
            &[bi.as_ref(), bd.as_ref()],
            1 << 1,
            &p,
            rows as usize,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn compress_pool(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { r, .. } = cx;
        let Op::CompressPool {
            values,
            scores,
            dst,
            blocks,
            window,
            n_embd,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::CompressPool` here");
        };
        if window < 1 || n_embd < 1 {
            return Err(Error::Unsupported(format!(
                "metal Op::CompressPool: window {window} / n_embd {n_embd} — a block \
                 pools at least one row of at least one channel"
            )));
        }
        let total = (blocks as usize) * (n_embd as usize);
        let bv = self.ensure_device(r, values)?;
        let bs = self.ensure_device(r, scores)?;
        let bd = self.dev_dst(r, dst, total)?;
        let mut p = window.to_ne_bytes().to_vec();
        p.extend_from_slice(&n_embd.to_ne_bytes());
        p.extend_from_slice(&(total as u32).to_ne_bytes());
        let pso = self.pipelines.get("compress_pool_f32")?;
        self.encode_w(
            r,
            &pso,
            &[bv.as_ref(), bs.as_ref(), bd.as_ref()],
            1 << 2,
            &p,
            total,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn gather_rows(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::GatherRows {
            src,
            idx,
            dst,
            rows,
            idx_off,
            src_stride,
            src_col,
            n,
            group,
            dst_group_stride,
            dst_row_off,
            fill,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::GatherRows` here");
        };
        let n_src = infr_core::graph::check_gather_rows(g, op)
            .map_err(|e| Error::Unsupported(format!("metal {e}")))?;
        let total = rows.checked_mul(n).ok_or_else(|| {
            Error::Unsupported(format!(
                "metal Op::GatherRows: {rows} rows of {n} overflow the kernel's u32 index"
            ))
        })?;
        let bs = self.ensure_device(r, src)?;
        // The indices are read as the raw i32 the caller bound, as `Op::EmbedGather`
        // reads its ids: the host mirror holds them widened to f32.
        let bi = metal_buf(bindings.get(idx).ok_or_else(|| {
            Error::Unsupported("metal Op::GatherRows: idx must be a bound i32 input".into())
        })?);
        // `ensure_device`, not `dev_dst`: rows no index maps to keep what an earlier
        // gather wrote there.
        let bd = self.ensure_device(r, dst)?;
        let mut p = Vec::with_capacity(40);
        for v in [
            rows,
            idx_off,
            src_stride,
            src_col,
            n,
            group,
            dst_group_stride,
            dst_row_off,
            u32::try_from(n_src).unwrap_or(u32::MAX),
            fill.to_bits(),
        ] {
            p.extend_from_slice(&v.to_ne_bytes());
        }
        let pso = self.pipelines.get("gather_rows_f32")?;
        self.encode_w(
            r,
            &pso,
            &[bs.as_ref(), &bi.raw, bd.as_ref()],
            1 << 2,
            &p,
            total as usize,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }
}
