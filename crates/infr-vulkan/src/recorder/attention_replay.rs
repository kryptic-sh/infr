//! The `Recorder`'s split-KV decode attention for record-once replay: the dynamic-position forms
//! and the decisions that go with them.

use super::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// Split-K decode attention, kv_len from `params`. `chunk`/`n_chunks` stay push constants (they
    /// define the dispatch structure; the caller re-records when they change).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn attn_kv_split_dyn(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        params: &dyn Buffer,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
    ) {
        self.attn_kv_split_dyn_inner(
            q, kc, vc, o, pm, pl, pacc, params, nh, nkv, hd, chunk, n_chunks, scale, window, None,
        )
    }

    /// `-DKV_BDA` twin of [`Self::attn_kv_split_dyn`] (#74 slice 2): the plain record-once
    /// split-K partial pass reading K/V by 64-bit device address. Bit-identical to the bound build;
    /// `kc`/`vc` stay bound at slots 1/2 as inert descriptors for the store→read hazard edge.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn attn_kv_split_dyn_at(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        k_addr: u64,
        v_addr: u64,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        params: &dyn Buffer,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
    ) {
        self.attn_kv_split_dyn_inner(
            q,
            kc,
            vc,
            o,
            pm,
            pl,
            pacc,
            params,
            nh,
            nkv,
            hd,
            chunk,
            n_chunks,
            scale,
            window,
            Some((k_addr, v_addr)),
        )
    }

    /// Record the split-K replay prologue ONCE per execute: derives the live chunk count from the
    /// params SSBO's kv_len and writes `args = [wg_per_chunk·live, 1, 1, live]` — the indirect
    /// dispatch args and combine loop bound that every subsequent
    /// [`Self::attn_kv_split_dynac`] in the same execute shares (kv_len is the same for every
    /// layer of a token). `wg_per_chunk` is the pass-1 workgroups per chunk: the query heads
    /// divided by [`Self::attn_split_replay_gqa_heads`] for those passes.
    pub fn attn_live_prologue(
        &self,
        params: &dyn Buffer,
        args: &dyn Buffer,
        wg_per_chunk: usize,
        chunk: usize,
        window: usize,
    ) {
        let kl = self
            .be
            .kernel("attn_live", crate::kernels::attn_live_spv(), 2, 12);
        let mut p0 = [0u8; 12];
        p0[0..4].copy_from_slice(&(wg_per_chunk as u32).to_ne_bytes());
        p0[4..8].copy_from_slice(&(chunk as u32).to_ne_bytes());
        p0[8..12].copy_from_slice(&(window as u32).to_ne_bytes());
        self.neutral();
        self.dispatch(kl, &[Self::vkb(params), Self::vkb(args)], 1, &p0, 1);
        self.args_unfenced.set(true);
    }

    /// SELF-CHUNKING variant for record-once REPLAY over a growing kv_len. A one-thread prologue
    /// (`attn_live`) derives the adaptive chunk (~32 chunks/head, 64..512, floored by the baked
    /// minimum `chunk`) from the LIVE kv_len and writes the partial pass's INDIRECT dispatch args
    /// (`args`, ≥16 bytes: \[gx,gy,gz,live\]) — so one recorded plan launches exactly one
    /// workgroup per live chunk and per pass-1 head group at every depth (no dead workgroups
    /// shallow, no re-record deep). The combine
    /// loops the prologue's live count. `n_chunks` is only the pm/pl/pacc scratch STRIDE/capacity
    /// (cap.div_ceil(chunk), ≤1024).
    ///
    /// # Safety
    /// The pass-1 dispatch takes its group counts from `args`, so:
    /// - `args` is what an [`Self::attn_live_prologue`] writes, made with this `params`, `chunk`
    ///   and `window`, and with `nh` divided by [`Self::attn_split_replay_gqa_heads`]'s answer for
    ///   this call as its `wg_per_chunk`. The first pass that reads it follows the prologue in the
    ///   same recording: the barrier between the two is the one that covers the indirect read, for
    ///   the later passes as well, which may be in that recording or in one submitted after it.
    /// - Every span the recording runs with (`kv_len`, or `min(kv_len, window)` with a window) is
    ///   at most `n_chunks * chunk` keys.
    /// - `kv_len` is at least one: pass 1 divides by the live chunk count.
    /// - `args` lives until those submissions have completed.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub unsafe fn attn_kv_split_dynac(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        params: &dyn Buffer,
        args: &dyn Buffer,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
        q8: bool,
        cap: usize,
    ) {
        // SAFETY: the caller's.
        unsafe {
            let kv_dt = if q8 {
                infr_core::DType::Q8_0
            } else {
                infr_core::DType::F16
            };
            self.attn_kv_split_dynac_impl(
                q, kc, vc, o, pm, pl, pacc, params, args, kv_len, nh, nkv, hd, chunk, n_chunks,
                scale, window, kv_dt, cap, None, None, None,
            )
        };
    }

    /// Fused `-DQ8` twin of [`Self::attn_kv_split_dynac`]: pass 2 runs `attn_combine_live_q8`,
    /// writing `o` AND the Q8 activation blocks `(qa, dact, sact)` in one dispatch.
    ///
    /// # Safety
    /// As [`Self::attn_kv_split_dynac`]'s.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub unsafe fn attn_kv_split_dynac_q8(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        o: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        params: &dyn Buffer,
        args: &dyn Buffer,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
        q8: bool,
        cap: usize,
    ) {
        // SAFETY: the caller's.
        unsafe {
            let kv_dt = if q8 {
                infr_core::DType::Q8_0
            } else {
                infr_core::DType::F16
            };
            self.attn_kv_split_dynac_impl(
                q,
                kc,
                vc,
                o,
                pm,
                pl,
                pacc,
                params,
                args,
                kv_len,
                nh,
                nkv,
                hd,
                chunk,
                n_chunks,
                scale,
                window,
                kv_dt,
                cap,
                None,
                Some([qa, dact, sact]),
                None,
            )
        };
    }

    /// `-DKV_BDA` twin of [`Self::attn_kv_split_dynac`] (#74 slice 2) — the HOTTEST decode read
    /// path (record-once replay). Pass 1 reads K/V by 64-bit device address (`k_addr`/`v_addr`);
    /// `kc`/`vc` stay bound at slots 1/2 as inert descriptors purely for the store→read hazard edge.
    /// Bit-identical to the bound build. The caches persist across replay, so their addresses are
    /// stable in the baked push.
    ///
    /// # Safety
    /// As [`Self::attn_kv_split_dynac`]'s, and `k_addr` and `v_addr` are the addresses of `kc` and
    /// `vc`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub unsafe fn attn_kv_split_dynac_at(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        k_addr: u64,
        v_addr: u64,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        params: &dyn Buffer,
        args: &dyn Buffer,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
        q8: bool,
        cap: usize,
    ) {
        // SAFETY: the caller's.
        unsafe {
            let kv_dt = if q8 {
                infr_core::DType::Q8_0
            } else {
                infr_core::DType::F16
            };
            self.attn_kv_split_dynac_impl(
                q,
                kc,
                vc,
                o,
                pm,
                pl,
                pacc,
                params,
                args,
                kv_len,
                nh,
                nkv,
                hd,
                chunk,
                n_chunks,
                scale,
                window,
                kv_dt,
                cap,
                Some((k_addr, v_addr)),
                None,
                None,
            )
        };
    }

    /// Fused `-DQ8` twin of [`Self::attn_kv_split_dynac_at`]: pass 2 runs `attn_combine_live_q8`,
    /// writing `o` AND the Q8 activation blocks `(qa, dact, sact)` in one dispatch.
    ///
    /// # Safety
    /// As [`Self::attn_kv_split_dynac_at`]'s.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub unsafe fn attn_kv_split_dynac_at_q8(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        k_addr: u64,
        v_addr: u64,
        o: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        params: &dyn Buffer,
        args: &dyn Buffer,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
        q8: bool,
        cap: usize,
    ) {
        // SAFETY: the caller's.
        unsafe {
            let kv_dt = if q8 {
                infr_core::DType::Q8_0
            } else {
                infr_core::DType::F16
            };
            self.attn_kv_split_dynac_impl(
                q,
                kc,
                vc,
                o,
                pm,
                pl,
                pacc,
                params,
                args,
                kv_len,
                nh,
                nkv,
                hd,
                chunk,
                n_chunks,
                scale,
                window,
                kv_dt,
                cap,
                Some((k_addr, v_addr)),
                Some([qa, dact, sact]),
                None,
            )
        };
    }

    /// # Safety
    /// [`Self::attn_kv_split_dynac`]'s.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub(crate) unsafe fn attn_kv_split_dynac_impl(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        params: &dyn Buffer,
        args: &dyn Buffer,
        // The layer's live depth, for a ladder-valued `attn_split.decode_gqa_heads`; 0 when the
        // caller does not know it (auto then keeps one head).
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
        // Coupled KV cache dtype: F16, Q8_0, F32, Bf16, or inline low-bit (`Q4_0`, `Q4_1`, `Q5_0`,
        // `Q5_1`, `IQ4_NL`, which requires `kv_addr.is_some()`).
        kv_dt: infr_core::DType,
        // Planar Q8 scales region base = total cache elements (`cap`). Unused for non-Q8.
        cap: usize,
        // #74 slice 2: Some((k_addr, v_addr)) selects the `-DKV_BDA` twins; None keeps bound SSBOs.
        kv_addr: Option<(u64, u64)>,
        // Fused `-DQ8` pass-2 output `(qa, dact, sact)`; None keeps plain `attn_combine_live`.
        q8_out: Option<[&dyn Buffer; 3]>,
        // Optional per-head attention sinks `[nh]` folded in pass 2 (`attn_combine -DUSE_LIVE -DSINKS`).
        sinks: Option<&dyn Buffer>,
    ) {
        assert_split_limits("attn_kv_split_dynac", hd, chunk, n_chunks);
        let bda = kv_addr.is_some();
        let nohd = crate::kernels::attn_hd_spec_disabled(self.tuning());
        let kv_ml = matches!(
            kv_dt,
            infr_core::DType::Q4_0
                | infr_core::DType::Q4_1
                | infr_core::DType::Q5_0
                | infr_core::DType::Q5_1
                | infr_core::DType::Iq4Nl
        )
        .then_some(kv_dt);
        // pass 1: self-chunking partials, workgroup count from `args` (the caller records ONE
        // `attn_live_prologue` per (nh, chunk, window, gqa) key — kv_len is identical for every
        // layer of a token, so the args buffer is shared across same-key attention ops instead of
        // re-derived per layer). Each f16/q8/f32/bf16 variant has a `_bda` device-address twin.
        let (p1name, p1spv) = if let Some(dt) = kv_ml {
            debug_assert!(bda);
            crate::kernels::attn_partial_dynac_ml_kernel(dt, nohd)
        } else {
            match (kv_dt, nohd, bda) {
                (infr_core::DType::Q8_0, _, false) => (
                    "attn_partial_dynac_q8",
                    crate::kernels::attn_partial_dynac_q8_spv(),
                ),
                (infr_core::DType::Q8_0, _, true) => (
                    "attn_partial_dynac_q8_bda",
                    crate::kernels::attn_partial_dynac_q8_bda_spv(),
                ),
                (infr_core::DType::F32, _, false) => (
                    "attn_partial_dynac_f32",
                    crate::kernels::attn_partial_dynac_f32_spv(),
                ),
                (infr_core::DType::F32, _, true) => (
                    "attn_partial_dynac_f32_bda",
                    crate::kernels::attn_partial_dynac_f32_bda_spv(),
                ),
                (infr_core::DType::Bf16, _, false) => (
                    "attn_partial_dynac_bf16",
                    crate::kernels::attn_partial_dynac_bf16_spv(),
                ),
                (infr_core::DType::Bf16, _, true) => (
                    "attn_partial_dynac_bf16_bda",
                    crate::kernels::attn_partial_dynac_bf16_bda_spv(),
                ),
                (infr_core::DType::F16, true, false) => (
                    "attn_partial_dynac_nohd",
                    crate::kernels::attn_partial_dynac_nohd_spv(),
                ),
                (infr_core::DType::F16, true, true) => (
                    "attn_partial_dynac_nohd_bda",
                    crate::kernels::attn_partial_dynac_nohd_bda_spv(),
                ),
                (infr_core::DType::F16, false, false) => (
                    "attn_partial_dynac",
                    crate::kernels::attn_partial_dynac_spv(),
                ),
                (infr_core::DType::F16, false, true) => (
                    "attn_partial_dynac_bda",
                    crate::kernels::attn_partial_dynac_bda_spv(),
                ),
                (other, _, _) => {
                    unreachable!("attn_kv_split_dynac_impl for unsupported KV dtype {other:?}")
                }
            }
        };
        // docs/backlog/decode-at-depth-workgroup-width.md slice 3a — DECODE-ONLY pass 1 on the
        // REPLAY path (`attn_decode.comp -DUSE_PARAMS -DSELF_CHUNK`). This is the one that matters
        // end-to-end: real decode replays a recorded tape, so a specialization wired only into the
        // static path (`attention_split.rs`) measures as zero gain.
        // Its SELF_CHUNK arm re-derives the identical adaptive chunk (`max(pc.chunk,
        // min(max(span/32,64),512))`) from the live kv_len, so the `attn_live` prologue's indirect
        // grid — one workgroup per (query head, chunk), or per (GQA_G heads, chunk) for the
        // `-DGQA_G` builds, whose prologue gets nh/GQA_G — matches the kernel's decomposition.
        // `chunk <= 512` keeps the derived chunk inside the kernel's `sc[512]` slab (the policy's
        // own `min(.., 512)` only binds above the baked floor).
        //
        // Slice 3b widens this to `window > 0` (the `-DSWA -DRING` builds: the window mask floor
        // AND the ring row modulo an SWA layer's `window + ubatch`-row cache needs — this path
        // cannot check the row bound the static gate does, because the replayed kv_len is not known
        // at record time, so covering the ring is a precondition for covering SWA at all) and to
        // hd 256/512 (the `-DDHD4=64/128` builds). Anything else still falls back.
        let fast = if !matches!(kv_dt, infr_core::DType::F16 | infr_core::DType::Q8_0) {
            None
        } else {
            self.attn_decode_replay_kernel(
                kv_len,
                nh,
                nkv,
                hd,
                chunk,
                window,
                kv_dt == infr_core::DType::Q8_0,
                bda,
            )
        };
        let (p1name, p1spv) = fast.map_or((p1name, p1spv), |(name, spv, _)| (name, spv));
        // attn_partial.comp's `layout(push_constant) uniform PC {...}` block is declared
        // UNCONDITIONALLY (11 x 4-byte members = 44 bytes) — `pos`/`rows` (offsets 36..44) are
        // dead code under `-DUSE_PARAMS` (never read in the compiled SPIR-V for this variant, see
        // the shader's `#ifdef USE_PARAMS` guard), so a range of 36 looked sufficient. It isn't:
        // vkCreateComputePipelines validates the pipeline layout's range against the shader's
        // declared Block SIZE, not per-member static use (VUID-VkComputePipelineCreateInfo-layout-
        // 10069 — confirmed firing on the 7900 XTX under validation layers: "push constant buffer
        // Block with range [0, 44] which is outside the VkPushConstantRange of [0, 36]"). The
        // range must cover the full declared block; the trailing 8 bytes stay zero and unread.
        // BDA push grows to 60 (k_lo/k_hi/v_lo/v_hi at 44..60); bound stays 44. n_buf stays 7.
        let plen: usize = if bda { 60 } else { 44 };
        let p1_sg = self.native_sg();
        let p1_params = crate::kernels::attn_decode_kernel_params(
            p1name,
            p1_sg,
            self.capped_warps(p1_sg, crate::kernels::ATTN_DECODE_WG),
        );
        let k1 = self
            .be
            .kernel_params(p1name, p1spv, 7, plen as u32, p1_params);
        // The grid the prologue can write is held to the device's limit here, at the most live
        // chunks a `kv_len` within the recorded capacity (`n_chunks * chunk`) gives it.
        let combine_fast = self.be.tuning().attn_combine_fast;
        let bound = crate::attn_chunk::live_chunk_bound(chunk, n_chunks);
        let p_stride = crate::attn_chunk::replay_stride(combine_fast, chunk, n_chunks);
        let mut p1 = [0u8; 60];
        p1[4..8].copy_from_slice(&(nh as u32).to_ne_bytes());
        p1[8..12].copy_from_slice(&(nkv as u32).to_ne_bytes());
        p1[12..16].copy_from_slice(&(hd as u32).to_ne_bytes());
        p1[16..20].copy_from_slice(&(chunk as u32).to_ne_bytes());
        p1[20..24].copy_from_slice(&(p_stride as u32).to_ne_bytes());
        p1[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        p1[28..32].copy_from_slice(&scale.to_ne_bytes());
        p1[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        if let Some((k_addr, v_addr)) = kv_addr {
            p1[44..48].copy_from_slice(&(k_addr as u32).to_ne_bytes());
            p1[48..52].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
            p1[52..56].copy_from_slice(&(v_addr as u32).to_ne_bytes());
            p1[56..60].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        }
        let per_chunk = nh / fast.map_or(1, |(_, _, gqa)| gqa);
        let most = (per_chunk * bound) as u32;
        if let Err(why) = self.be.kernel_limits().check_grid(p1name, [most, 1, 1]) {
            self.fail(infr_core::error::backend(why));
            return;
        }
        let kv = om::kv_inline(kv_ml);
        self.math(om::attn_f32(kv, kv));
        let bound = [
            Self::vkb(q),
            Self::vkb(kc),
            Self::vkb(vc),
            Self::vkb(params),
            Self::vkb(pm),
            Self::vkb(pl),
            Self::vkb(pacc),
        ];
        // Where `args` starts in its `vk::Buffer`, which the prologue's binding wrote at.
        let args = Self::vk_of(args);
        let (indirect, at) = (args.buffer, args.sub_offset as u64);
        // SAFETY: by the caller's contract `args` is what an `attn_live_prologue` ahead of this
        // pass writes, `[wg, 1, 1, live]`, and lives as long as the submissions that read it; with
        // every attended span within `n_chunks * chunk`, `wg` is at most `most`, within the limit
        // (above).
        unsafe { self.dispatch_indirect(k1, &bound, 3, &p1[..plen], indirect, at) };

        // pass 2: combine over the live chunks
        // The packed builds have no sink term, so a layer with sinks keeps its own build and tile
        // count. Its partials are still laid out by `p_stride`: layers share them whatever their
        // sinks.
        let packed = combine_fast && sinks.is_none();
        let ntile = if packed {
            attn_combine_fast_ntile(hd, q8_out.is_some(), self.native_sg())
        } else {
            attn_combine_ntile(hd, q8_out.is_some())
        };
        // attn_combine.comp splits hd as `hdt = hd/ntile`; a non-divisor ntile drops the top
        // hd-ntile*hdt dims (left uninitialized). ntile is 4 only when hd%4==0 (or 4/2/1 with
        // hdt%32==0 for `-DQ8`, or hd/32 when packed), else 1, so hd%ntile==0 always
        // holds — this pins that invariant at the call site (never fires for shipped hd).
        debug_assert!(
            hd.is_multiple_of(ntile as usize),
            "attn_combine: hd ({hd}) must be a multiple of ntile ({ntile}); hdt=hd/ntile would drop dims"
        );
        let mut p2 = [0u8; 20];
        p2[0..4].copy_from_slice(&(nh as u32).to_ne_bytes());
        p2[4..8].copy_from_slice(&(hd as u32).to_ne_bytes());
        p2[8..12].copy_from_slice(&(p_stride as u32).to_ne_bytes());
        p2[12..16].copy_from_slice(&ntile.to_ne_bytes());
        p2[16..20].copy_from_slice(&(nh as u32).to_ne_bytes());
        let p2_len = if sinks.is_some() { 20 } else { 16 };
        if let Some([qa, dact, sact]) = q8_out {
            self.attn_combine_live_q8(
                [pm, pl, pacc, args],
                sinks,
                [o, qa, dact, sact],
                nh,
                hd,
                ntile,
                packed,
                &p2[..p2_len],
            );
        } else if let Some(sk) = sinks {
            let k2 = self.be.kernel(
                "attn_combine_live_sinks",
                crate::kernels::attn_combine_live_sinks_spv(),
                6,
                20,
            );
            self.neutral();
            self.dispatch(
                k2,
                &[
                    Self::vkb(pm),
                    Self::vkb(pl),
                    Self::vkb(pacc),
                    Self::vkb(args),
                    Self::vkb(sk),
                    Self::vkb(o),
                ],
                1,
                &p2[..20],
                nh as u32 * ntile,
            );
        } else {
            let k2 = if packed {
                self.be.kernel_params(
                    "attn_combine_live_fast",
                    crate::kernels::attn_combine_live_fast_spv(),
                    5,
                    16,
                    crate::spec::KernelParams::single(self.native_sg(), 1),
                )
            } else {
                self.be.kernel(
                    "attn_combine_live",
                    crate::kernels::attn_combine_live_spv(),
                    5,
                    16,
                )
            };
            self.neutral();
            self.dispatch(
                k2,
                &[
                    Self::vkb(pm),
                    Self::vkb(pl),
                    Self::vkb(pacc),
                    Self::vkb(args),
                    Self::vkb(o),
                ],
                1,
                &p2[..16],
                nh as u32 * ntile,
            );
        }
    }

    /// Fused `-DQ8` pass 2 of [`Self::attn_kv_split_dynac_impl`]: merges live chunks into `o` and
    /// quantizes `o` into `(qa, dact, sact)` in one dispatch. `packed`: with
    /// `attn_combine_live_fast_q8`, whose tile count `ntile` then is; never with `sinks`.
    #[expect(
        clippy::too_many_arguments,
        reason = "partials, args, optional sinks, fused Q8 outputs, shape, and push bytes"
    )]
    fn attn_combine_live_q8(
        &self,
        [pm, pl, pacc, args]: [&dyn Buffer; 4],
        sinks: Option<&dyn Buffer>,
        [o, qa, dact, sact]: [&dyn Buffer; 4],
        nh: usize,
        hd: usize,
        ntile: u32,
        packed: bool,
        p2: &[u8],
    ) {
        assert!(
            hd > 0 && (hd / ntile as usize).is_multiple_of(32),
            "attn_combine_live_q8: tile width hd/ntile ({hd}/{ntile}) must be a positive multiple of 32"
        );
        if let Some(sk) = sinks {
            let k2 = self.be.kernel_params(
                "attn_combine_live_q8_sinks",
                crate::kernels::attn_combine_live_q8_sinks_spv(),
                9,
                20,
                crate::spec::KernelParams::single(self.native_sg(), 1),
            );
            self.rounds_tail(Rounds::ActInt8(Q8_PLAIN), Outputs::RESULT_THEN_Q8);
            self.dispatch(
                k2,
                &[
                    Self::vkb(pm),
                    Self::vkb(pl),
                    Self::vkb(pacc),
                    Self::vkb(args),
                    Self::vkb(sk),
                    Self::vkb(o),
                    Self::vkb(qa),
                    Self::vkb(dact),
                    Self::vkb(sact),
                ],
                4,
                p2,
                nh as u32 * ntile,
            );
        } else {
            let (name, spv) = if packed {
                (
                    "attn_combine_live_fast_q8",
                    crate::kernels::attn_combine_live_fast_q8_spv(),
                )
            } else {
                (
                    "attn_combine_live_q8",
                    crate::kernels::attn_combine_live_q8_spv(),
                )
            };
            let k2 = self.be.kernel_params(
                name,
                spv,
                8,
                16,
                crate::spec::KernelParams::single(self.native_sg(), 1),
            );
            self.rounds_tail(Rounds::ActInt8(Q8_PLAIN), Outputs::RESULT_THEN_Q8);
            self.dispatch(
                k2,
                &[
                    Self::vkb(pm),
                    Self::vkb(pl),
                    Self::vkb(pacc),
                    Self::vkb(args),
                    Self::vkb(o),
                    Self::vkb(qa),
                    Self::vkb(dact),
                    Self::vkb(sact),
                ],
                4,
                p2,
                nh as u32 * ntile,
            );
        }
    }

    /// The replay pass 1's decode-only `attn_decode` build and the query heads each of its
    /// workgroups takes, or `None` when the shape keeps the general `attn_partial` builds. The one
    /// place that decision is made, so the kernel [`Self::attn_kv_split_dynac_impl`] records
    /// and the grid [`Self::attn_live_prologue`] writes for it cannot disagree. It records nothing
    /// itself: [`Self::attn_decode_replay_kernel`] wraps it for the lowering call.
    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is one input of the decode-kernel decision"
    )]
    fn attn_decode_replay_decision(
        &self,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        window: usize,
        q8: bool,
        bda: bool,
    ) -> Option<(&'static str, &'static [u32], usize)> {
        if !self.be.tuning().attn_decode_enabled
            || !bda
            || q8
            || chunk > crate::attn_chunk::ATTN_DECODE_MAX_CHUNK
            // attn_split.hd_spec=false A/Bs the hd 256/512 specialization; the family's hd256/hd512
            // builds ARE it, so leave those dims on `attn_partial_dynac_nohd_bda` when it is set.
            || (hd != 128 && crate::kernels::attn_hd_spec_disabled(self.tuning()))
        {
            return None;
        }
        let schedule = &self.tuning().attn_decode_gqa_heads;
        let size = crate::kernels::decode_kv_bytes(kv_len, nkv, hd, if q8 { 1 } else { 2 });
        // A fixed value needs no figure; a ladder without one keeps one head. `execute` settles
        // the figure before recording (its quiet point: nothing is in flight).
        let llc = if schedule.is_fixed() {
            0
        } else {
            self.be.llc().bytes.unwrap_or(0)
        };
        let gqa = crate::kernels::attn_decode_gqa_heads(
            schedule,
            nh,
            nkv,
            hd,
            window,
            size,
            llc,
            self.be.tuning().attn_decode_g4_rowsplit,
        );

        let build = crate::kernels::attn_decode_kernel(
            hd,
            window > 0,
            true,
            gqa,
            self.be.tuning().attn_decode_short_pipeline.covers(hd),
            self.be.tuning().attn_decode_g4_rowsplit,
        );
        build.map(|(n, s)| (n, s, gqa))
    }

    /// [`Self::attn_decode_replay_decision`], recording the group decision this decode tape keeps
    /// ([`Self::take_gqa_decisions`]). Only the lowering call records, so each grouped decode op
    /// adds one entry: [`Self::attn_split_replay_gqa_heads`] asks for the decision without it.
    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is one input of the decode-kernel decision"
    )]
    fn attn_decode_replay_kernel(
        &self,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        window: usize,
        q8: bool,
        bda: bool,
    ) -> Option<(&'static str, &'static [u32], usize)> {
        let decision =
            self.attn_decode_replay_decision(kv_len, nh, nkv, hd, chunk, window, q8, bda);
        if let Some((_, _, gqa)) = decision {
            self.gqa.borrow_mut().push(crate::kernels::DecodeGqa {
                nh,
                nkv,
                hd,
                window,
                element: if q8 { 1 } else { 2 },
                heads: gqa,
            });
        }
        decision
    }

    /// The query heads one replay split-K pass-1 workgroup takes for this shape (1 unless the
    /// `attn_split.decode_gqa_heads` builds serve it): the prologue recorded for those passes
    /// ([`Self::attn_live_prologue`]) gets `nh` divided by it. `q8` is a Q8_0 KV cache, `bda`
    /// whether the pass reads K/V by device address ([`Self::attn_kv_split_dynac_at`]).
    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is one input of the decode-kernel decision"
    )]
    pub fn attn_split_replay_gqa_heads(
        &self,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        window: usize,
        q8: bool,
        bda: bool,
    ) -> usize {
        self.attn_decode_replay_decision(kv_len, nh, nkv, hd, chunk, window, q8, bda)
            .map_or(1, |(_, _, gqa)| gqa)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    fn attn_kv_split_dyn_inner(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        params: &dyn Buffer,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
        // #74 slice 2: Some((k_addr, v_addr)) selects the `-DKV_BDA` twins; None keeps bound SSBOs.
        kv_addr: Option<(u64, u64)>,
    ) {
        assert_split_limits("attn_kv_split_dyn", hd, chunk, n_chunks);
        let bda = kv_addr.is_some();
        let (p1name, p1spv) = match (crate::kernels::attn_hd_spec_disabled(self.tuning()), bda) {
            (true, false) => (
                "attn_partial_dyn_nohd",
                crate::kernels::attn_partial_dyn_nohd_spv(),
            ),
            (true, true) => (
                "attn_partial_dyn_nohd_bda",
                crate::kernels::attn_partial_dyn_nohd_bda_spv(),
            ),
            (false, false) => ("attn_partial_dyn", crate::kernels::attn_partial_dyn_spv()),
            (false, true) => (
                "attn_partial_dyn_bda",
                crate::kernels::attn_partial_dyn_bda_spv(),
            ),
        };
        // Same fix as `attn_kv_split_dynac` above: attn_partial.comp's PC block is always 44
        // bytes (60 under -DKV_BDA); a shorter declared range fails
        // VUID-VkComputePipelineCreateInfo-layout-10069 even though `cap`/`pos`/`rows` are dead
        // code in this (`-DUSE_PARAMS`, no `-DSELF_CHUNK`) variant.
        let plen: usize = if bda { 60 } else { 44 };
        let p1_sg = self.native_sg();
        let k1 = self.be.kernel_params(
            p1name,
            p1spv,
            7,
            plen as u32,
            crate::spec::KernelParams::multi(
                p1_sg,
                self.capped_warps(p1_sg, crate::kernels::ATTN_DECODE_WG),
            ),
        );
        let mut p1 = [0u8; 60];
        // [0..4] kv_len: unused (from params)
        p1[4..8].copy_from_slice(&(nh as u32).to_ne_bytes());
        p1[8..12].copy_from_slice(&(nkv as u32).to_ne_bytes());
        p1[12..16].copy_from_slice(&(hd as u32).to_ne_bytes());
        p1[16..20].copy_from_slice(&(chunk as u32).to_ne_bytes());
        p1[20..24].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p1[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        p1[28..32].copy_from_slice(&scale.to_ne_bytes());
        if let Some((k_addr, v_addr)) = kv_addr {
            p1[44..48].copy_from_slice(&(k_addr as u32).to_ne_bytes());
            p1[48..52].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
            p1[52..56].copy_from_slice(&(v_addr as u32).to_ne_bytes());
            p1[56..60].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        }
        self.math(om::ATTN_F32);
        self.dispatch(
            k1,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(params),
                Self::vkb(pm),
                Self::vkb(pl),
                Self::vkb(pacc),
            ],
            3,
            &p1[..plen],
            (nh * n_chunks) as u32,
        );
        // pass 2: combine (structure-only, unchanged from the push-constant path)
        let k2 = self
            .be
            .kernel("attn_combine", crate::kernels::attn_combine_spv(), 4, 16);
        let ntile = if hd.is_multiple_of(4) { 4u32 } else { 1u32 };
        // attn_combine.comp splits hd as `hdt = hd/ntile`; a non-divisor ntile drops the top
        // hd-ntile*hdt dims (left uninitialized). ntile is 4 only when hd%4==0, else 1, so hd%ntile==0
        // always holds — this pins that invariant at the call site (never fires for shipped hd).
        debug_assert!(
            hd.is_multiple_of(ntile as usize),
            "attn_combine: hd ({hd}) must be a multiple of ntile ({ntile}); hdt=hd/ntile would drop dims"
        );
        let mut p2 = [0u8; 16];
        p2[0..4].copy_from_slice(&(nh as u32).to_ne_bytes());
        p2[4..8].copy_from_slice(&(hd as u32).to_ne_bytes());
        p2[8..12].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p2[12..16].copy_from_slice(&ntile.to_ne_bytes());
        self.neutral();
        self.dispatch(
            k2,
            &[Self::vkb(pm), Self::vkb(pl), Self::vkb(pacc), Self::vkb(o)],
            1,
            &p2,
            nh as u32 * ntile,
        );
    }
}
