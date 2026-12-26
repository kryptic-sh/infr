//! The recording of one attention op, by the route [`super::route`] chose.

use super::route::{FlashTier, ReplayRoute, SplitTier, StaticRoute, Tier};
use super::*;

/// The buffer a `TensorId` is bound to (`LowerCtx::resolver`).
pub(super) trait Resolve<'a>: Fn(TensorId) -> Result<&'a dyn Buffer> + Copy {}

impl<'a, F: Fn(TensorId) -> Result<&'a dyn Buffer> + Copy> Resolve<'a> for F {}

/// What every recording of one attention op works with.
pub(super) struct Recording<'a, 'r, 'o, R> {
    pub(super) be_: &'a VulkanBackend,
    pub(super) graph: &'a Graph,
    pub(super) rec: &'a Recorder<'r>,
    pub(super) r: R,
    pub(super) a: AttnCall<'o>,
}

/// The pool keys of the f16 scratches the prepass filled; `None` for a side read from its cache.
pub(super) struct PrepassKeys {
    kc_key: Option<ScratchKey>,
    vc_key: Option<ScratchKey>,
}

impl<'a, R: Resolve<'a>> Recording<'a, '_, '_, R> {
    /// The compressed-segment route: the scalar `-DCOMP` kernel, or a refusal.
    pub(super) fn compressed(
        &self,
        c: &infr_core::graph::CompSegment,
        sinks: &Option<TensorId>,
    ) -> Result<()> {
        let Recording { graph, rec, r, .. } = *self;
        let AttnCall {
            q,
            k_cache,
            v_cache,
            dst,
            rows,
            kv_len,
            nh,
            nkv,
            hd,
            pos,
            scale,
            mask,
            cap,
            ..
        } = self.a;
        let f16 =
            |t: infr_core::tensor::TensorId| matches!(graph.desc(t).dtype, infr_core::DType::F16);
        if !f16(*k_cache) || !f16(*v_cache) || !f16(c.cache) {
            return Err(be(
                "vulkan adapter: Op::Attention with comp needs f16 raw and compressed \
                 caches — that build has no quant read and no dequant prepass",
            ));
        }
        let window = match mask {
            AttnMask::SlidingWindow(w) => *w,
            // `check_attention` refused a canvas mask.
            AttnMask::Causal | AttnMask::Canvas { .. } => 0,
        };
        let sk = sinks.map(r).transpose()?;
        let cb = c.bias.map(r).transpose()?;
        rec.attn_kv_comp(
            r(*q)?,
            r(*k_cache)?,
            r(*v_cache)?,
            sk,
            r(c.cache)?,
            cb,
            r(*dst)?,
            rows,
            kv_len,
            nh,
            nkv,
            hd,
            pos,
            window,
            *scale,
            cap,
            c.len,
            c.ratio,
        );
        Ok(())
    }

    /// The sinks / score-bias route: the scalar `attn_kv` builds, or a refusal.
    pub(super) fn sinks_bias(
        &self,
        sinks: &Option<TensorId>,
        key_bias: &Option<TensorId>,
    ) -> Result<()> {
        let Recording { graph, rec, r, .. } = *self;
        let AttnCall {
            q,
            k_cache,
            v_cache,
            dst,
            rows,
            kv_len,
            nh,
            nkv,
            hd,
            pos,
            scale,
            mask,
            cap,
            ..
        } = self.a;
        // The scalar sinks/bias builds read `q` and both caches as f16 (the seam's own
        // producer→consumer dtype flow). Every other KV dtype reaches the tier ladder
        // through the static route's dequant→f16 prepass, which this route skips — so
        // require f16 outright rather than hand the kernel bytes it will misread.
        let f16 =
            |t: infr_core::tensor::TensorId| matches!(graph.desc(t).dtype, infr_core::DType::F16);
        if !f16(*k_cache) || !f16(*v_cache) {
            return Err(be(
                "vulkan adapter: Op::Attention with sinks/key_bias needs an f16 K/V cache \
                 — that build has no quant read and no dequant prepass",
            ));
        }
        let window = match mask {
            AttnMask::Causal => 0,
            AttnMask::SlidingWindow(w) => *w,
            AttnMask::Canvas { .. } => {
                return Err(be(
                    "vulkan adapter: Op::Attention with sinks/key_bias under \
                     AttnMask::Canvas has no kernel — the scalar path carries no \
                     bidirectional `lo`",
                ));
            }
        };
        match (sinks, key_bias) {
            (Some(sk), Some(kb)) => rec.attn_kv_sinks_bias(
                r(*q)?,
                r(*k_cache)?,
                r(*v_cache)?,
                r(*sk)?,
                r(*kb)?,
                r(*dst)?,
                rows,
                kv_len,
                nh,
                nkv,
                hd,
                pos,
                window,
                *scale,
                cap,
            ),
            (Some(sk), None) => rec.attn_kv_sinks(
                r(*q)?,
                r(*k_cache)?,
                r(*v_cache)?,
                r(*sk)?,
                r(*dst)?,
                rows,
                kv_len,
                nh,
                nkv,
                hd,
                pos,
                window,
                *scale,
                cap,
            ),
            (None, Some(kb)) => rec.attn_kv_bias(
                r(*q)?,
                r(*k_cache)?,
                r(*v_cache)?,
                r(*kb)?,
                r(*dst)?,
                rows,
                kv_len,
                nh,
                nkv,
                hd,
                pos,
                window,
                *scale,
                cap,
            ),
            (None, None) => unreachable!("guarded by the outer sinks/key_bias check"),
        }
        Ok(())
    }

    /// Record the record-once decode's read.
    pub(super) fn replay(
        &self,
        route: &ReplayRoute,
        params: &dyn Buffer,
        live_kv_len: usize,
        dyn_args: &mut Vec<DynAttnCtx>,
        pool: &mut ScratchPool,
        mmv_memo: &mut Option<MmvMemo>,
    ) -> Result<()> {
        if route.split {
            self.replay_split(route, params, live_kv_len, dyn_args, pool, mmv_memo)
        } else {
            self.replay_scalar(route, params)
        }
    }

    /// The record-once decode's split-K read, with its prologue and scratch.
    fn replay_split(
        &self,
        route: &ReplayRoute,
        params: &dyn Buffer,
        live_kv_len: usize,
        dyn_args: &mut Vec<DynAttnCtx>,
        pool: &mut ScratchPool,
        mmv_memo: &mut Option<MmvMemo>,
    ) -> Result<()> {
        let Recording { be_, rec, r, .. } = *self;
        let AttnCall {
            q,
            k_cache,
            v_cache,
            dst,
            nh,
            nkv,
            hd,
            k_q8,
            v_q8,
            cap,
            fuse_q8,
            ..
        } = self.a;
        let ReplayRoute {
            window,
            pscale,
            chunk,
            n_chunks,
            ..
        } = *route;
        // Coupled: the Dynamic route's kernels' q8 variant.
        let kv_q8 = k_q8 && v_q8;
        let kb = r(*k_cache)?;
        let vb = r(*v_cache)?;
        let kv_addrs = kb.device_addr().zip(vb.device_addr());
        let gqa = rec.attn_split_replay_gqa_heads(
            live_kv_len,
            nh,
            nkv,
            hd,
            chunk,
            window,
            kv_q8,
            kv_addrs.is_some(),
        );
        // ONE prologue + ONE scratch set per (nh, hd, chunk, n_chunks, window, gqa) key:
        // the first Dynamic attention op of a shape records/allocates; every later
        // same-shape layer reuses (kv_len is per-token, and the layers' attention ops
        // are serialized by dataflow — pm/pl/pacc hazards are ordinary RAW/WAW
        // barriers). Gemma alternates SWA/global (and gemma4-12b hd 256/512), so a
        // handful of keys coexist per execute.
        let key = |c: &DynAttnCtx| {
            c.nh == nh
                && c.chunk == chunk
                && c.n_chunks == n_chunks
                && c.hd == hd
                && c.window == window
                && c.gqa == gqa
        };
        if !dyn_args.iter().any(key) {
            let args = be_.alloc_uninit(16, BufferUsage::Activations)?;
            rec.attn_live_prologue(params, args.as_ref(), nh / gqa, chunk, window);
            dyn_args.push(DynAttnCtx {
                nh,
                chunk,
                n_chunks,
                hd,
                window,
                gqa,
                args,
                pm: be_.alloc_uninit(nh * n_chunks * 4, BufferUsage::Activations)?,
                pl: be_.alloc_uninit(nh * n_chunks * 4, BufferUsage::Activations)?,
                pacc: be_.alloc_uninit(nh * n_chunks * hd * 4, BufferUsage::Activations)?,
            });
        }
        let ctx = dyn_args
            .iter()
            .find(|c| key(c))
            .expect("pushed above when none matched");
        // KV u64/BDA (#74): fork the HOT record-once decode split-K read to the pointer
        // twin when both KV caches expose a device address (they always do — this is the
        // resident decode path, KV is never the dequant scratch here). The caches persist
        // across replay, so their addresses are stable in the baked push. Bit-identical to
        // the bound dispatch (kept dual-arm: attn_partial's .comp also serves prefill).
        // SAFETY, both arms: the prologue of this key wrote `ctx.args` for this `params`, chunk,
        // window and head group, recorded just above into `rec` by the first op of the key, or into
        // a recording submitted before it. The span attended is within `n_chunks * chunk`: at most
        // the window, or `kv_len` within the cache's rows, which is checked before each run.
        // `kv_len` is the decoded position plus one, so at least 1: a negative position is refused
        // (`held_through`), and a self-advancing replay advances `params` before it reads them.
        // `ctx`'s buffers outlive the submissions: the replay keeps them with its recording, a
        // static forward until its segments are waited for.
        if fuse_q8 {
            let q8 = alloc_q8_pooled(pool, be_, 1, nh * hd, Q8_TAGS_DECODE)?;
            let qa_b = pool[&q8.qa].as_ref();
            let dact_b = pool[&q8.dact].as_ref();
            let sact_b = pool[&q8.sact].as_ref();
            match kv_addrs {
                Some((ka, va)) =>
                // SAFETY: as above the `if`.
                unsafe {
                    rec.attn_kv_split_dynac_at_q8(
                        r(*q)?,
                        kb,
                        vb,
                        ka,
                        va,
                        r(*dst)?,
                        qa_b,
                        dact_b,
                        sact_b,
                        ctx.pm.as_ref(),
                        ctx.pl.as_ref(),
                        ctx.pacc.as_ref(),
                        params,
                        ctx.args.as_ref(),
                        live_kv_len,
                        nh,
                        nkv,
                        hd,
                        chunk,
                        n_chunks,
                        pscale,
                        window,
                        kv_q8,
                        cap,
                    )
                },
                _ =>
                // SAFETY: as above the `if`.
                unsafe {
                    rec.attn_kv_split_dynac_q8(
                        r(*q)?,
                        kb,
                        vb,
                        r(*dst)?,
                        qa_b,
                        dact_b,
                        sact_b,
                        ctx.pm.as_ref(),
                        ctx.pl.as_ref(),
                        ctx.pacc.as_ref(),
                        params,
                        ctx.args.as_ref(),
                        live_kv_len,
                        nh,
                        nkv,
                        hd,
                        chunk,
                        n_chunks,
                        pscale,
                        window,
                        kv_q8,
                        cap,
                    )
                },
            }
            *mmv_memo = Some(MmvMemo::q8(*dst, 1, nh * hd, "mmv", &q8));
        } else {
            match kv_addrs {
                Some((ka, va)) =>
                // SAFETY: as above the `if`.
                unsafe {
                    rec.attn_kv_split_dynac_at(
                        r(*q)?,
                        kb,
                        vb,
                        ka,
                        va,
                        r(*dst)?,
                        ctx.pm.as_ref(),
                        ctx.pl.as_ref(),
                        ctx.pacc.as_ref(),
                        params,
                        ctx.args.as_ref(),
                        live_kv_len,
                        nh,
                        nkv,
                        hd,
                        chunk,
                        n_chunks,
                        pscale,
                        window,
                        kv_q8,
                        cap,
                    )
                },
                _ =>
                // SAFETY: as above the `if`.
                unsafe {
                    rec.attn_kv_split_dynac(
                        r(*q)?,
                        kb,
                        vb,
                        r(*dst)?,
                        ctx.pm.as_ref(),
                        ctx.pl.as_ref(),
                        ctx.pacc.as_ref(),
                        params,
                        ctx.args.as_ref(),
                        live_kv_len,
                        nh,
                        nkv,
                        hd,
                        chunk,
                        n_chunks,
                        pscale,
                        window,
                        kv_q8,
                        cap,
                    )
                },
            }
        }
        Ok(())
    }

    /// The record-once decode's scalar read.
    fn replay_scalar(&self, route: &ReplayRoute, params: &dyn Buffer) -> Result<()> {
        let Recording { rec, r, .. } = *self;
        let AttnCall {
            q,
            k_cache,
            v_cache,
            dst,
            nh,
            nkv,
            hd,
            k_q8,
            v_q8,
            cap,
            ..
        } = self.a;
        let ReplayRoute { window, pscale, .. } = *route;
        // Coupled: the Dynamic route's kernels' q8 variant.
        let kv_q8 = k_q8 && v_q8;
        // KV u64/BDA (#74): fork the record-once decode read to the pointer twin when both
        // KV buffers expose a device address (they always do on decode). The caches persist
        // across the replay, so their addresses are stable in the push. Kept dual-arm.
        let kb = r(*k_cache)?;
        let vb = r(*v_cache)?;
        match (kb.device_addr(), vb.device_addr()) {
            (Some(ka), Some(va)) => rec.attn_kv_dyn_at(
                r(*q)?,
                kb,
                vb,
                ka,
                va,
                params,
                r(*dst)?,
                1,
                nh,
                nkv,
                hd,
                pscale,
                window,
                kv_q8,
                cap,
            ),
            _ => rec.attn_kv_dyn(
                r(*q)?,
                kb,
                vb,
                params,
                r(*dst)?,
                1,
                nh,
                nkv,
                hd,
                pscale,
                window,
                kv_q8,
                cap,
            ),
        }
        Ok(())
    }

    /// Expand each side the route dequantizes into its pooled f16 scratch.
    pub(super) fn kv_prepass(
        &self,
        pool: &mut ScratchPool,
        route: &StaticRoute,
    ) -> Result<PrepassKeys> {
        let Recording { be_, rec, r, .. } = *self;
        let AttnCall {
            k_cache,
            v_cache,
            k_q8,
            v_q8,
            cap,
            ..
        } = self.a;
        let StaticRoute {
            kdt,
            vdt,
            deq_k,
            deq_v,
            ne,
            ..
        } = *route;
        // Expand a KV side into the f16 scratch: native Q8 (planar), f32 cast (store_f16),
        // else the shared quant/bf16 dequant (dequant_kv_f16).
        // #74: the dequant READERS read the SOURCE cache (`r(*k_cache)?`/`r(*v_cache)?`, always
        // a KvCache with a device address) by pointer. dequant_q8_f16/dequant_kv_f16 are BDA-only
        // (slice 5) — they read `src.device_addr()` internally; `src` still stays bound at the
        // read slot so the store→dequant-read barrier survives. The f32 cast (store_f16) writes
        // the f16 SCRATCH `sc` (Activations, no address) → bound; turbo dequant is deferred/bound.
        let kc_key = if deq_k {
            let k = pooled(pool, be_, "kvdeq_k", ne * 2)?;
            let sc = pool[&k].as_ref();
            let src = r(*k_cache)?;
            if k_q8 {
                rec.dequant_q8_f16(src, sc, ne, cap);
            } else if matches!(kdt, infr_core::DType::F32) {
                rec.store_f16(src, sc, ne, 0);
            } else if is_turbo(kdt) {
                rec.dequant_turbo_f16(kdt, src, sc, ne);
            } else {
                rec.dequant_kv_f16(kdt, src, sc, ne);
            }
            Some(k)
        } else {
            None
        };
        // A cache serving as both K and V (deepseek4) has one dtype and was just expanded
        // into the K scratch, which then serves as V too.
        let vc_key = if deq_v && k_cache == v_cache && kc_key.is_some() {
            kc_key
        } else if deq_v {
            let k = pooled(pool, be_, "kvdeq_v", ne * 2)?;
            let sc = pool[&k].as_ref();
            let src = r(*v_cache)?;
            if v_q8 {
                rec.dequant_q8_f16(src, sc, ne, cap);
            } else if matches!(vdt, infr_core::DType::F32) {
                rec.store_f16(src, sc, ne, 0);
            } else if is_turbo(vdt) {
                rec.dequant_turbo_f16(vdt, src, sc, ne);
            } else {
                rec.dequant_kv_f16(vdt, src, sc, ne);
            }
            Some(k)
        } else {
            None
        };
        Ok(PrepassKeys { kc_key, vc_key })
    }

    /// Record the static route's tier.
    pub(super) fn static_tier(
        &self,
        pool: &mut ScratchPool,
        route: &StaticRoute,
        keys: &PrepassKeys,
        mmv_memo: &mut Option<MmvMemo>,
    ) -> Result<()> {
        let AttnCall {
            rows,
            kv_len,
            nh,
            hd,
            ..
        } = self.a;
        match &route.tier {
            Tier::Unserved => Err(be(format!(
                "vulkan adapter: attention of {rows} rows over {kv_len} keys ({nh} heads, \
                 head dim {hd}) needs a score tile past maxStorageBufferRange at two bytes \
                 a score, and no other prefill tier takes it"
            ))),
            Tier::Flash(flash) => self.flash(pool, flash, keys),
            Tier::Nonfa { nonfa_f16 } => self.nonfa(pool, *nonfa_f16, keys),
            Tier::NcFa => self.nc_fa(pool, keys),
            Tier::SplitK(split) => self.split_k(pool, route, split, keys, mmv_memo),
            Tier::Scalar => self.scalar(pool, route, keys),
        }
    }

    /// The coopmat flash prefill.
    fn flash(&self, pool: &mut ScratchPool, flash: &FlashTier, keys: &PrepassKeys) -> Result<()> {
        let Recording { be_, rec, r, .. } = *self;
        let AttnCall {
            q,
            k_cache,
            v_cache,
            dst,
            rows,
            kv_len,
            nh,
            nkv,
            hd,
            pos,
            ..
        } = self.a;
        let FlashTier {
            flash_fold,
            flash_stage,
            kv_coopmat_bda,
            flash_scale,
        } = *flash;
        let PrepassKeys { kc_key, vc_key } = *keys;
        let mpad = rows.div_ceil(64) * 64;
        // Opt-in coopmat-prefill BDA (`attn_flash.kv_bda`): fork to the `_bda` builds
        // only when the flag is set AND both KV buffers carry a device address (KvCache
        // always does since #74). kc/vc stay bound (inert) so the store→read hazard
        // edge holds.
        let kv_addr = {
            let kcb = match &kc_key {
                Some(k) => pool[k].as_ref(),
                None => r(*k_cache)?,
            };
            let vcb = match &vc_key {
                Some(k) => pool[k].as_ref(),
                None => r(*v_cache)?,
            };
            match (kv_coopmat_bda, kcb.device_addr(), vcb.device_addr()) {
                (true, Some(ka), Some(va)) => Some((ka, va)),
                _ => None,
            }
        };
        // The fold raises the split count past the unfolded ceiling to refill its
        // shrunken grid, so size the scratch from the count it resolved when the fold
        // actually runs (the unfolded arm keeps the historic ceiling).
        let partials = flash_fold
            .filter(|_| {
                matches!(flash_stage, crate::recorder::FlashStage::Off) && kv_addr.is_none()
            })
            .map_or(
                crate::tuning::ATTN_PREFILL_MAX_SPLITS as usize,
                |(_, n_splits)| n_splits as usize,
            );
        // Pooled split partials (fully written before the combine reads them) — one
        // set serves every layer instead of n_layer live copies (~1GB each at 8B p8k).
        let po = pooled(pool, be_, "flash_po", partials * mpad * nh * hd * 4)?;
        let pm = pooled(pool, be_, "flash_pm", partials * mpad * nh * 4)?;
        let pl = pooled(pool, be_, "flash_pl", partials * mpad * nh * 4)?;
        let kcb = match &kc_key {
            Some(k) => pool[k].as_ref(),
            None => r(*k_cache)?,
        };
        let vcb = match &vc_key {
            Some(k) => pool[k].as_ref(),
            None => r(*v_cache)?,
        };
        rec.attention_prefill_flash(
            r(*q)?,
            kcb,
            vcb,
            r(*dst)?,
            pool[&po].as_ref(),
            pool[&pm].as_ref(),
            pool[&pl].as_ref(),
            rows,
            kv_len,
            nh,
            nkv,
            hd,
            pos,
            flash_stage,
            kv_addr,
            flash_scale,
        );
        Ok(())
    }

    /// The non-FA coopmat prefill.
    fn nonfa(&self, pool: &mut ScratchPool, nonfa_f16: bool, keys: &PrepassKeys) -> Result<()> {
        let Recording { be_, rec, r, .. } = *self;
        let AttnCall {
            q,
            k_cache,
            v_cache,
            dst,
            rows,
            kv_len,
            nh,
            nkv,
            hd,
            pos,
            scale,
            mask,
            ..
        } = self.a;
        let PrepassKeys { kc_key, vc_key } = *keys;
        let window = match mask {
            AttnMask::Causal => 0,
            AttnMask::SlidingWindow(w) => *w,
            AttnMask::Canvas { .. } => unreachable!("nonfa_ok excludes Canvas"),
        };
        // Pooled scores scratch [nh, mpad, kv_pad], f32 (f16 on the `nonfa_f16` route;
        // the softmax overwrites it with f16 P) + split-K PV partials (≤8 splits) f32
        // — fully written before read (attn_qk fills every [mpad, kv_pad] row; PV
        // partials are written per split before the reduce), and one set serves every
        // same-shape layer.
        let score_bytes = if nonfa_f16 { 2 } else { 4 };
        let (s_bytes, pv_bytes) = nonfa_scratch_bytes(nh, rows, kv_len, hd, score_bytes);
        let s = pooled(pool, be_, "nonfa_s", s_bytes)?;
        let pv = pooled(pool, be_, "nonfa_pv", pv_bytes)?;
        let kcb = match &kc_key {
            Some(k) => pool[k].as_ref(),
            None => r(*k_cache)?,
        };
        let vcb = match &vc_key {
            Some(k) => pool[k].as_ref(),
            None => r(*v_cache)?,
        };
        rec.attention_prefill_nonfa(
            r(*q)?,
            kcb,
            vcb,
            r(*dst)?,
            pool[&s].as_ref(),
            pool[&pv].as_ref(),
            rows,
            kv_len,
            nh,
            nkv,
            hd,
            pos,
            window,
            *scale,
            nonfa_f16,
        );
        Ok(())
    }

    /// The non-coopmat flash prefill.
    fn nc_fa(&self, pool: &ScratchPool, keys: &PrepassKeys) -> Result<()> {
        let Recording { rec, r, .. } = *self;
        let AttnCall {
            q,
            k_cache,
            v_cache,
            dst,
            rows,
            kv_len,
            nh,
            nkv,
            hd,
            pos,
            scale,
            mask,
            cap,
            ..
        } = self.a;
        let PrepassKeys { kc_key, vc_key } = *keys;
        let window = match mask {
            AttnMask::Causal => 0,
            AttnMask::SlidingWindow(w) => *w,
            AttnMask::Canvas { .. } => unreachable!("nc_fa_ok excludes Canvas"),
        };
        let kcb = match &kc_key {
            Some(k) => pool[k].as_ref(),
            None => r(*k_cache)?,
        };
        let vcb = match &vc_key {
            Some(k) => pool[k].as_ref(),
            None => r(*v_cache)?,
        };
        rec.attention_prefill_nc_fa(
            r(*q)?,
            kcb,
            vcb,
            r(*dst)?,
            rows,
            kv_len,
            nh,
            nkv,
            hd,
            pos,
            window,
            *scale,
            cap,
        );
        Ok(())
    }

    /// The static split-K read.
    fn split_k(
        &self,
        pool: &mut ScratchPool,
        route: &StaticRoute,
        split: &SplitTier,
        keys: &PrepassKeys,
        mmv_memo: &mut Option<MmvMemo>,
    ) -> Result<()> {
        let Recording { be_, rec, r, .. } = *self;
        let AttnCall {
            q,
            k_cache,
            v_cache,
            dst,
            rows,
            kv_len,
            nh,
            nkv,
            hd,
            pos,
            scale,
            mask,
            cap,
            fuse_q8,
            ..
        } = self.a;
        let StaticRoute {
            kdt,
            k_q8_eff,
            v_q8_eff,
            ..
        } = *route;
        let SplitTier {
            chunk,
            span,
            canvas_lo,
            batched_attn,
            decode_inline,
        } = *split;
        let PrepassKeys { kc_key, vc_key } = *keys;
        // `canvas_lo` (from the route) rides a SEPARATE param into
        // `attn_kv_split` — `window` stays the ordinary causal/SWA value (0 for
        // Canvas; unused by the shader when `canvas_lo` is set).
        let window = match mask {
            AttnMask::Causal => 0,
            AttnMask::SlidingWindow(w) => *w,
            AttnMask::Canvas { .. } => 0,
        };
        let n_chunks = span.div_ceil(chunk);
        // Scratch scales with rows (rows*nh partial planes); rows==1 keeps the old
        // decode sizes, so the hot decode pool entries are unchanged.
        let pm = pooled(pool, be_, "split_pm", rows * nh * n_chunks * 4)?;
        let pl = pooled(pool, be_, "split_pl", rows * nh * n_chunks * 4)?;
        let pacc = pooled(pool, be_, "split_pacc", rows * nh * n_chunks * hd * 4)?;
        let q8_keys = if fuse_q8 {
            Some(alloc_q8_pooled(pool, be_, 1, nh * hd, Q8_TAGS_DECODE)?)
        } else {
            None
        };
        let kcb = match &kc_key {
            Some(k) => pool[k].as_ref(),
            None => r(*k_cache)?,
        };
        let vcb = match &vc_key {
            Some(k) => pool[k].as_ref(),
            None => r(*v_cache)?,
        };
        // KV u64/BDA (#74): fork the split-K partial read to the pointer twin when both KV
        // buffers expose a device address. `kcb`/`vcb` MAY be the dequant scratch (rows>1
        // quantized KV prefill) — those are Activations with no address and fall through to
        // the bound arm, which is why this kernel stays dual-arm. Bit-identical either way.
        // Lever 1: mainline low-bit KV decode → the INLINE-decode build (`kv_ml`), which
        // reads the compact cache directly (no f16 scratch was allocated: `decode_inline`
        // drove `deq_k`/`deq_v` false, so `kcb`/`vcb` ARE the quant cache with a device
        // address → the `(Some, Some)` arm). `decode_inline` ⟹ `split_ok` here, so this
        // is the arm that fires. None for f16/Q8/prefill.
        let kv_ml = if decode_inline { Some(kdt) } else { None };
        if let Some(q8) = q8_keys {
            let qa_b = pool[&q8.qa].as_ref();
            let dact_b = pool[&q8.dact].as_ref();
            let sact_b = pool[&q8.sact].as_ref();
            match (kcb.device_addr(), vcb.device_addr()) {
                (Some(ka), Some(va)) => rec.attn_kv_split_at_q8(
                    r(*q)?,
                    kcb,
                    vcb,
                    ka,
                    va,
                    r(*dst)?,
                    qa_b,
                    dact_b,
                    sact_b,
                    pool[&pm].as_ref(),
                    pool[&pl].as_ref(),
                    pool[&pacc].as_ref(),
                    rows,
                    pos,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    chunk,
                    n_chunks,
                    *scale,
                    window,
                    canvas_lo,
                    k_q8_eff,
                    v_q8_eff,
                    cap,
                    batched_attn,
                    kv_ml,
                ),
                _ => rec.attn_kv_split_q8(
                    r(*q)?,
                    kcb,
                    vcb,
                    r(*dst)?,
                    qa_b,
                    dact_b,
                    sact_b,
                    pool[&pm].as_ref(),
                    pool[&pl].as_ref(),
                    pool[&pacc].as_ref(),
                    rows,
                    pos,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    chunk,
                    n_chunks,
                    *scale,
                    window,
                    canvas_lo,
                    k_q8_eff,
                    v_q8_eff,
                    cap,
                    batched_attn,
                ),
            }
            *mmv_memo = Some(MmvMemo::q8(*dst, 1, nh * hd, "mmv", &q8));
        } else {
            match (kcb.device_addr(), vcb.device_addr()) {
                (Some(ka), Some(va)) => rec.attn_kv_split_at(
                    r(*q)?,
                    kcb,
                    vcb,
                    ka,
                    va,
                    r(*dst)?,
                    pool[&pm].as_ref(),
                    pool[&pl].as_ref(),
                    pool[&pacc].as_ref(),
                    rows,
                    pos,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    chunk,
                    n_chunks,
                    *scale,
                    window,
                    canvas_lo,
                    k_q8_eff,
                    v_q8_eff,
                    cap,
                    batched_attn,
                    kv_ml,
                ),
                _ => rec.attn_kv_split(
                    r(*q)?,
                    kcb,
                    vcb,
                    r(*dst)?,
                    pool[&pm].as_ref(),
                    pool[&pl].as_ref(),
                    pool[&pacc].as_ref(),
                    rows,
                    pos,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    chunk,
                    n_chunks,
                    *scale,
                    window,
                    canvas_lo,
                    k_q8_eff,
                    v_q8_eff,
                    cap,
                    batched_attn,
                ),
            }
        }
        Ok(())
    }

    /// The scalar `attn_kv`.
    fn scalar(&self, pool: &ScratchPool, route: &StaticRoute, keys: &PrepassKeys) -> Result<()> {
        let Recording { rec, r, .. } = *self;
        let AttnCall {
            q,
            k_cache,
            v_cache,
            dst,
            rows,
            kv_len,
            nh,
            nkv,
            hd,
            pos,
            scale,
            mask,
            cap,
            ..
        } = self.a;
        let StaticRoute {
            k_q8_eff, v_q8_eff, ..
        } = *route;
        let PrepassKeys { kc_key, vc_key } = *keys;
        let window = match mask {
            AttnMask::Causal => 0,
            AttnMask::SlidingWindow(w) => *w,
            AttnMask::Canvas { .. } => {
                return Err(be(
                    "vulkan adapter: AttnMask::Canvas requires the split-K attention \
                         path (split_ok) — the scalar attn_kv fallback doesn't carry \
                         a bidirectional `lo` override",
                ));
            }
        };
        let kcb = match &kc_key {
            Some(k) => pool[k].as_ref(),
            None => r(*k_cache)?,
        };
        let vcb = match &vc_key {
            Some(k) => pool[k].as_ref(),
            None => r(*v_cache)?,
        };
        // KV u64/BDA (#74): fork to the pointer-read twin when both KV buffers expose a
        // device address (KvCache always does; the dequant scratch may not). Bit-identical
        // to the bound dispatch below, which is why this kernel stays dual-arm.
        match (kcb.device_addr(), vcb.device_addr()) {
            (Some(ka), Some(va)) => rec.attn_kv_at(
                r(*q)?,
                kcb,
                vcb,
                ka,
                va,
                r(*dst)?,
                rows,
                kv_len,
                nh,
                nkv,
                hd,
                pos,
                window,
                *scale,
                k_q8_eff,
                v_q8_eff,
                cap,
            ),
            _ => rec.attn_kv(
                r(*q)?,
                kcb,
                vcb,
                r(*dst)?,
                rows,
                kv_len,
                nh,
                nkv,
                hd,
                pos,
                window,
                *scale,
                k_q8_eff,
                v_q8_eff,
                cap,
            ),
        }
        Ok(())
    }
}
