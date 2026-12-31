//! The `Recorder`'s prefill attention: the non-fused, flash and non-coopmat
//! flash (`nc_fa`) kernels.

use super::*;

/// What [`Recorder::flash_plan`] settles a flash prefill from.
struct FlashShape {
    stage: FlashStage,
    /// The KV cache's device addresses, where the call may read it by address.
    kv_addr: Option<(u64, u64)>,
    /// The query rows, padded to a multiple of 64.
    mpad: u32,
    n: usize,
    kv_len: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
}

/// How a flash prefill call is tiled, split and built.
struct FlashPlan {
    /// Effective staging mode after checking the device's shared-memory limit.
    stage: FlashStage,
    /// The register-tiled warp builds apply.
    warp: bool,
    /// The `attn_flash.coopmat2` build applies.
    cm2: bool,
    /// The accumulator-O build applies.
    row_own: bool,
    /// The `attn_flash.sg_rows` subgroup-row build applies.
    sg_rows: bool,
    /// The GQA fold's tile and split count, where it applies.
    fold: Option<(u32, u32)>,
    n_splits: u32,
    /// The query rows a workgroup takes.
    bm: u32,
    /// The workgroups of one split.
    tile_wg: u32,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// Non-FA prefill attention: clean coopmat QK → row softmax → coopmat PV (ollama's approach).
    /// `q`=\[mpad,nh,hd\] f16, `kc`/`vc`=\[kv_len,nkv,hd\] f16, `attn`=\[mpad,nh*hd\] f32 out, `s`=
    /// \[nh,mpad,kv_pad\] f32 scratch (mpad=ceil(n/64)*64, kv_pad=ceil(kv_len/256)*256; the
    /// softmax overwrites each row's scores with its f16 P), or f16 under `f16_scores` (half the
    /// scratch, f16 scores as the tier stored them before the f32 ones). `pos_offset` is the
    /// absolute position of query row 0 (for causal masking).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn attention_prefill_nonfa(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        attn: &dyn Buffer,
        s: &dyn Buffer,
        pv_part: &dyn Buffer,
        n: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        window: usize,
        scale: f32,
        f16_scores: bool,
    ) {
        self.attention_prefill_nonfa_impl(
            q, kc, vc, attn, s, pv_part, n, kv_len, nh, nkv, hd, pos_offset, window, scale,
            f16_scores, None,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub(crate) fn attention_prefill_nonfa_impl(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        attn: &dyn Buffer,
        s: &dyn Buffer,
        pv_part: &dyn Buffer,
        n: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        window: usize,
        scale: f32,
        f16_scores: bool,
        sinks: Option<&dyn Buffer>,
    ) {
        let mpad = (n.div_ceil(64) * 64) as u32;
        // kv padded to NONFA_KV_TILE; extra cols are masked in softmax (and their V is not read by
        // attn_pv). Still %64 so the 4-warp fallback + softmax + attn_pv are unaffected.
        let kv_pad = (kv_len.div_ceil(NONFA_KV_TILE) * NONFA_KV_TILE) as u32;
        // attn_qk loads every K row up to kv_pad unguarded (softmax masks the scores past kv_len);
        // past the buffer that is undefined. attn_pv reads no V row at or past kv_len.
        let kv_bytes = kv_pad as usize * nkv * hd * 2;
        debug_assert!(
            kc.len_bytes() >= kv_bytes,
            "attention_prefill_nonfa: K ({} B) must cover the {kv_pad}-row padded read \
             ({kv_bytes} B)",
            kc.len_bytes(),
        );
        // The kernels write every score of the padded [nh, mpad, kv_pad] tile, and index P as f16
        // elements (`p_mul` per score slot) in 32 bits.
        let score_size = if f16_scores { 2 } else { 4 };
        let p_mul = score_size as u32 / 2;
        let score_bytes = nh * mpad as usize * kv_pad as usize * score_size;
        assert!(
            s.len_bytes() >= score_bytes,
            "attention_prefill_nonfa: the scores scratch ({} B) must hold the {score_bytes}-byte \
             padded tile",
            s.len_bytes(),
        );
        assert!(
            u32::try_from(score_bytes / 2).is_ok(),
            "attention_prefill_nonfa: the f16 P index of a {score_bytes}-byte tile overflows 32 bits",
        );
        let hdu = hd as u32;
        // scale override: >0 uses the caller's value (gemma4 = 1.0, QK-norm controls magnitude);
        // 0 keeps the default 1/√hd (qwen3, gemma3).
        let scale = if scale > 0.0 {
            scale
        } else {
            1.0f32 / (hd as f32).sqrt()
        };

        // stage 1: S = scale·Q·Kᵀ. 8-warp/256-thread warptile (BN=256, matches ollama's mul_mm)
        // unless `attn_nonfa.qk_warp` = false forces the 4-warp/2×2 attn_qk.
        let qk_warp = nonfa_qk_warp(self.be.tuning());
        let (qk_name, qk_spv, qk_bn) = match (qk_warp, f16_scores) {
            (true, false) => ("attn_qk_warp", crate::kernels::attn_qk_warp_spv(), 256u32),
            (true, true) => (
                "attn_qk_warp_s16",
                crate::kernels::attn_qk_warp_s16_spv(),
                256u32,
            ),
            (false, false) => ("attn_qk", crate::kernels::attn_qk_spv(), 64u32),
            (false, true) => ("attn_qk_s16", crate::kernels::attn_qk_s16_spv(), 64u32),
        };
        let three_pass = if f16_scores {
            om::ATTN_THREE_PASS_S16
        } else {
            om::ATTN_THREE_PASS
        };
        let kqk = self.be.kernel_sg(qk_name, qk_spv, 3, 24, 32);
        let mut p = [0u8; 24];
        p[0..4].copy_from_slice(&mpad.to_ne_bytes());
        p[4..8].copy_from_slice(&kv_pad.to_ne_bytes());
        p[8..12].copy_from_slice(&hdu.to_ne_bytes());
        p[12..16].copy_from_slice(&(nh as u32).to_ne_bytes());
        p[16..20].copy_from_slice(&(nkv as u32).to_ne_bytes());
        p[20..24].copy_from_slice(&scale.to_ne_bytes());
        let qk_tiles = (mpad / 64) * (kv_pad / qk_bn);
        self.math(three_pass);
        self.dispatch3(
            kqk,
            &[Self::vkb(q), Self::vkb(kc), Self::vkb(s)],
            1,
            &p,
            qk_tiles,
            1,
            nh as u32,
        );

        // stage 2: row softmax (causal + optional sliding window + optional sinks), scores S → f16 P, in place
        let mut ps = [0u8; 20];
        ps[0..4].copy_from_slice(&mpad.to_ne_bytes());
        ps[4..8].copy_from_slice(&kv_pad.to_ne_bytes());
        ps[8..12].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        ps[12..16].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        ps[16..20].copy_from_slice(&(window as u32).to_ne_bytes());
        match (f16_scores, sinks) {
            (true, Some(sk)) => {
                let ksm = self.be.kernel(
                    "attn_softmax_s16_sinks",
                    crate::kernels::attn_softmax_s16_sinks_spv(),
                    2,
                    20,
                );
                self.rounds(Rounds::ProbsF16);
                self.dispatch3(
                    ksm,
                    &[Self::vkb(sk), Self::vkb(s)],
                    1,
                    &ps,
                    mpad,
                    1,
                    nh as u32,
                );
            }
            (true, None) => {
                let ksm = self.be.kernel(
                    "attn_softmax_s16",
                    crate::kernels::attn_softmax_s16_spv(),
                    1,
                    20,
                );
                self.rounds(Rounds::ProbsF16);
                self.dispatch3(ksm, &[Self::vkb(s)], 1, &ps, mpad, 1, nh as u32);
            }
            (false, Some(sk)) => {
                let ksm = self.be.kernel(
                    "attn_softmax_sinks",
                    crate::kernels::attn_softmax_sinks_spv(),
                    3,
                    20,
                );
                self.rounds(Rounds::ProbsF16);
                self.dispatch3(
                    ksm,
                    &[Self::vkb(s), Self::vkb(sk), Self::vkb(s)],
                    1,
                    &ps,
                    mpad,
                    1,
                    nh as u32,
                );
            }
            (false, None) => {
                let ksm = self
                    .be
                    .kernel("attn_softmax", crate::kernels::attn_softmax_spv(), 2, 20);
                self.rounds(Rounds::ProbsF16);
                self.dispatch3(
                    ksm,
                    &[Self::vkb(s), Self::vkb(s)],
                    1,
                    &ps,
                    mpad,
                    1,
                    nh as u32,
                );
            }
        }

        // stage 3: O = P·V  (one coopmat GEMM per head). Split-K when under-occupied: at high ctx
        // mpad is small so the base workgroup count ((mpad/64)*(hd/64)*nh) is far below the GPU's
        // capacity while each grinds a huge kv reduction → split the kv dim across gl_WorkGroupID.y
        // into partials, then sum them.
        let pv_base_wg = (mpad / 64) * (hdu / 64) * nh as u32;
        // The `attn_pv.*` tuning parameters: a fixed count (`attn_pv.splits`, never 0 here — 0
        // selects the policy), else the adaptive policy.
        let n_splits = self.be.tuning().pv.count(pv_base_wg, kv_pad);
        let ksplit = kv_pad.div_ceil(n_splits).div_ceil(32) * 32;
        // 8-warp/256-thread PV warptile (BN=128=hd, matches ollama's mul_mm) when hd%128; else the
        // 4-warp/2×2 attn_pv (also handles hd<128, e.g. hd=64). `attn_nonfa.pv_warp` = false
        // forces the 4-warp.
        let pv_warp = nonfa_pv_warp(self.be.tuning(), hdu);
        let (pv_name, pv_spv, pv_bn) = if pv_warp {
            ("attn_pv_warp", crate::kernels::attn_pv_warp_spv(), 128u32)
        } else {
            ("attn_pv", crate::kernels::attn_pv_spv(), 64u32)
        };
        // attn_pv{,_warp}.comp derive `tilesN = hd/BN` as a comment-only precondition: hd<BN
        // div-by-zeros, a non-multiple hd truncates and never covers the top dims. All shipped head
        // dims are BN-multiples (64/128/256), so this never fires — it pins the invariant at dispatch.
        debug_assert!(
            hdu.is_multiple_of(pv_bn),
            "attn_pv: hd ({hdu}) must be a multiple of BN ({pv_bn}); tilesN=hd/BN would truncate dims / div-by-zero"
        );
        let kpv = self.be.kernel_sg(pv_name, pv_spv, 3, 44, 32);
        let mut pp = [0u8; 44];
        pp[0..4].copy_from_slice(&mpad.to_ne_bytes());
        pp[4..8].copy_from_slice(&kv_pad.to_ne_bytes());
        pp[8..12].copy_from_slice(&hdu.to_ne_bytes());
        pp[12..16].copy_from_slice(&(nh as u32).to_ne_bytes());
        pp[16..20].copy_from_slice(&(nkv as u32).to_ne_bytes());
        pp[20..24].copy_from_slice(&n_splits.to_ne_bytes());
        pp[24..28].copy_from_slice(&ksplit.to_ne_bytes());
        pp[28..32].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        pp[32..36].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        pp[36..40].copy_from_slice(&(window as u32).to_ne_bytes());
        pp[40..44].copy_from_slice(&p_mul.to_ne_bytes());
        let pv_tiles = (mpad / 64) * (hdu / pv_bn);
        let pv_out = if n_splits == 1 { attn } else { pv_part };
        self.math(three_pass);
        self.dispatch3(
            kpv,
            &[Self::vkb(s), Self::vkb(vc), Self::vkb(pv_out)],
            1,
            &pp,
            pv_tiles,
            n_splits,
            nh as u32,
        );
        if n_splits > 1 {
            // sum the per-split partials → attn
            let total = mpad * nh as u32 * hdu;
            let kr = self
                .be
                .kernel("attn_pv_reduce", crate::kernels::attn_pv_reduce_spv(), 2, 8);
            let mut pr = [0u8; 8];
            pr[0..4].copy_from_slice(&total.to_ne_bytes());
            pr[4..8].copy_from_slice(&n_splits.to_ne_bytes());
            self.neutral();
            self.dispatch_wide(
                kr,
                &[Self::vkb(pv_part), Self::vkb(attn)],
                1,
                &pr,
                total.div_ceil(256),
            );
        }
    }

    /// Flash-attention prefill: fused QK→softmax→PV, no materialized S buffer. `q`=\[mpad,nh,hd\] f16,
    /// `kc`/`vc`=\[kv_len,nkv,hd\] f16, `attn`=\[mpad,nh*hd\] f32 out. `pos_offset` = abs position of row
    /// 0 (causal). Split-K over kv for occupancy at high ctx (few q tiles): each (q-tile, head, split)
    /// emits an online-softmax partial into `po`/`pm`/`pl`, merged by attn_flash_combine. Scratch
    /// (caller, sized for ≤8 splits): `po` = 8·mpad·nh·hd f32, `pm`/`pl` = 8·mpad·nh f32. n_splits==1
    /// → single fused kernel writing `attn` directly (no scratch touched).
    ///
    /// `stage` (Levers 2 & 5): `Off` = the default (direct coopMatLoad from bound descriptor, f16
    /// `kc`/`vc`). `Dequant(dt)` (Lever 2) decodes the QUANTIZED GGUF block cache (dt) to f16 in the
    /// QK/PV stage — the caller passes the cache directly and skips the dequant_kv_f16 prepass; on the
    /// warp-eligible hd==128 geometry it uses the register-tiled `attn_flash_warp_deq_*` build (keeps
    /// the fast kernel), else the `attn_flash_partial` staged build. `Stage` (Lever 5, f16) has builds
    /// only for `attn_flash_partial`, so it alone forces the split-K partial+combine path (no fused
    /// `attn_flash`, no `attn_flash_warp`). When `n_splits == 1`, all partial builds except
    /// `attn_flash_cm2` normalize directly into `attn` and skip `attn_flash_combine`.
    ///
    /// `attn_flash.gqa_fold` sends eligible small-m GQA calls (bound `Off` path at hd 128 with
    /// warp enabled, where `flash_fold_plan` activates) to the folded `attn_flash_own` build
    /// (`attn_flash_own_fold{,_bm32,_bm16}`), taking precedence over `attn_flash.sg_rows` and
    /// `attn_flash.row_own` while keeping unfolded prefill on those builds. Scratch must be sized
    /// for the resolved split count (up to `attn_flash.fold_max_splits` when folded, else
    /// `ATTN_PREFILL_MAX_SPLITS`).
    ///
    /// `attn_flash.coopmat2` (with `caps.coopmat2` and the f16 coopmat tier) sends the bound `Off`
    /// path at hd 128 with the warp kernel enabled to `attn_flash_cm2` (64 rows a workgroup,
    /// in-fragment softmax), taking precedence over `attn_flash.gqa_fold`, `attn_flash.sg_rows` and
    /// `attn_flash.row_own`.
    ///
    /// `attn_flash.sg_rows` sends the bound `Off` path at hd 128 with the warp kernel enabled to
    /// `attn_flash_sg` (64 rows a workgroup, each subgroup owning 16, bit-identical to
    /// `attn_flash_warp{,_bm32}` and `attn_flash_own`), taking precedence over `attn_flash.row_own`
    /// and `attn_flash_warp`; every other path (another head dim, `kv_addr`, `Stage`, `Dequant`,
    /// `attn_flash.warp = false`) keeps the build it takes
    /// with the parameter off.
    ///
    /// `scale` multiplies the raw Q·K score; `0.0` takes the kernel's own `1/√hd`, the arithmetic
    /// every caller before the parameter ran (the convention of the other attention kernels'
    /// `scale` push constant).
    ///
    /// At `hd == 256` the call takes the dedicated `attn_flash_own_bm16_hd256` build (BM=16,
    /// `HD_TILE=256`, bound `Off` only, 9,408 B shared): split-K partial + `attn_flash_combine`,
    /// or a direct normalized output at `n_splits == 1`. Any other head dim past
    /// `ATTN_FLASH_MAX_HD` stays refused.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn attention_prefill_flash(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        attn: &dyn Buffer,
        po: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        n: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        stage: FlashStage,
        kv_addr: Option<(u64, u64)>,
        scale: f32,
    ) {
        self.attention_prefill_flash_impl(
            q,
            kc,
            vc,
            attn,
            po,
            pm,
            pl,
            n,
            kv_len,
            nh,
            nkv,
            hd,
            pos_offset,
            stage,
            kv_addr,
            scale,
            None,
            kv_len * nkv * hd,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub(crate) fn attention_prefill_flash_impl(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        attn: &dyn Buffer,
        po: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        n: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        stage: FlashStage,
        kv_addr: Option<(u64, u64)>,
        scale: f32,
        sinks: Option<&dyn Buffer>,
        kv_cap: usize,
    ) {
        if hd == ATTN_FLASH_HD256_MAX_HD {
            // The hd=256 path is its own BM=16 accumulator-O build, not the shared-O hd<=128
            // limit's wider form.
        } else if hd == 512
            && matches!(stage, FlashStage::Off)
            && kv_addr.is_none()
            && crate::kernels::flash_coopmat2_hd_ok(self.be.caps(), self.be.tuning(), hd)
        {
            // Opt-in VK_NV_cooperative_matrix2 hd=512 build (attn_flash_cm2_hd512).
        } else {
            assert_shared_limit("attention_prefill_flash", "hd", hd, ATTN_FLASH_MAX_HD);
        }
        let mpad = (n.div_ceil(64) * 64) as u32;
        let stage = resolve_flash_stage(self.be.max_shared_memory_bytes(), stage);
        // The `Off` builds load whole K tiles straight from the bound buffer with no kv_len guard
        // (their V tiles past kv_len are staged as zeros, attn_flash_vtile.glsl; the staged builds
        // guard both), so K must cover the padded rows.
        if matches!(stage, FlashStage::Off) {
            let kv_bytes = kv_len.div_ceil(FLASH_KV_TILE) * FLASH_KV_TILE * nkv * hd * 2;
            debug_assert!(
                kc.len_bytes() >= kv_bytes,
                "attention_prefill_flash: K ({} B) must cover the tile-padded read ({kv_bytes} B)",
                kc.len_bytes(),
            );
        }
        let FlashPlan {
            stage,
            warp,
            cm2,
            row_own,
            sg_rows,
            fold,
            n_splits,
            bm,
            tile_wg,
        } = match self.flash_plan(FlashShape {
            stage,
            kv_addr,
            mpad,
            n,
            kv_len,
            nh,
            nkv,
            hd,
        }) {
            Ok(plan) => plan,
            Err(e) => {
                self.fail(e);
                return;
            }
        };
        // The dequant builds decode the quantized cache and stage K and V as f16.
        let kv = om::kv_inline(match stage {
            FlashStage::Dequant(dt) => Some(dt),
            _ => None,
        });
        if n_splits == 1
            && !warp
            && !cm2
            && !sg_rows
            && matches!(stage, FlashStage::Off)
            && hd != ATTN_FLASH_HD256_MAX_HD
            && sinks.is_none()
        {
            let (fname, fspv): (&'static str, &[u32]) = if bm == 32 {
                ("attn_flash_bm32", crate::kernels::attn_flash_bm32_spv())
            } else {
                ("attn_flash", crate::kernels::attn_flash_spv())
            };
            let k = self.be.kernel_sg(fname, fspv, 4, 28, 32);
            let mut p = [0u8; 28];
            p[0..4].copy_from_slice(&mpad.to_ne_bytes());
            p[4..8].copy_from_slice(&(kv_len as u32).to_ne_bytes());
            p[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
            p[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
            p[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
            p[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
            p[24..28].copy_from_slice(&scale.to_ne_bytes());
            self.math(om::attn_flash(kv, kv));
            self.dispatch(
                k,
                &[Self::vkb(q), Self::vkb(kc), Self::vkb(vc), Self::vkb(attn)],
                1,
                &p,
                tile_wg,
            );
            return;
        }
        // split-K partials; when n_splits == 1 (except cm2 or sinks), the partial normalizes
        // directly into `attn` and skips `attn_flash_combine`. With `sinks`, always emit
        // unnormalized partials and let `attn_flash_combine_sinks` fold the per-head sink logit.
        let direct_out = n_splits == 1 && !cm2 && sinks.is_none();
        if direct_out {
            debug_assert!(
                attn.len_bytes() >= mpad as usize * nh * hd * 4,
                "attention_prefill_flash: output buffer too small ({} B < {} B)",
                attn.len_bytes(),
                mpad as usize * nh * hd * 4,
            );
        } else {
            debug_assert!(
                po.len_bytes() >= n_splits as usize * mpad as usize * nh * hd * 4
                    && pm.len_bytes() >= n_splits as usize * mpad as usize * nh * 4
                    && pl.len_bytes() >= n_splits as usize * mpad as usize * nh * 4,
                "attention_prefill_flash: partials scratch too small for {n_splits} splits \
                 (po={} B, pm={} B, pl={} B)",
                po.len_bytes(),
                pm.len_bytes(),
                pl.len_bytes(),
            );
        }
        let ksplit = (kv_len as u32).div_ceil(n_splits).div_ceil(64) * 64;
        // BDA is only wired for the Off (f16) split-K path — the Stage/Dequant experimental builds have
        // no `_bda` twin (a separate, mutually-exclusive flag family). So opt into BDA only when Off.
        let bda = kv_addr.is_some() && matches!(stage, FlashStage::Off);
        // hd=256 → the BM=16 accumulator-O build; hd=128 → register-blocked warp partial; else
        // the 4-subgroup partial. Each picks its bm-sized shared build (the default builds at
        // most bm*972 B unstaged, or bm*908+4096 B staged; the accumulator-O builds hold no `Os`
        // slab, bm*588 B) verified to fit `maxComputeSharedMemorySize` in `flash_plan`, and
        // covers `tile_wg` groups.
        let (pname, pspv): (&'static str, &[u32]) = match stage {
            FlashStage::Off if fold.is_some() => {
                let bm = fold.expect("checked").0;
                if hd == ATTN_FLASH_HD256_MAX_HD {
                    crate::kernels::attn_flash_own_fold_hd256_spv(bm)
                } else if hd == 64 {
                    crate::kernels::attn_flash_own_fold_hd64_spv(bm)
                } else {
                    crate::kernels::attn_flash_own_fold_spv(bm)
                }
            }
            FlashStage::Off if cm2 => {
                let (name, spv, _) = crate::kernels::attn_flash_cm2_spv_for_hd(hd)
                    .expect("attention_prefill_flash: cm2 gated on hd in 64|128|256|512");
                (name, spv)
            }
            FlashStage::Off if sg_rows => {
                if hd == 64 {
                    (
                        "attn_flash_sg_hd64",
                        crate::kernels::attn_flash_sg_hd64_spv(),
                    )
                } else {
                    ("attn_flash_sg", crate::kernels::attn_flash_sg_spv())
                }
            }
            FlashStage::Off if hd == ATTN_FLASH_HD256_MAX_HD => {
                crate::kernels::attn_flash_own_hd256_spv()
            }
            FlashStage::Stage => crate::kernels::attn_flash_partial_stage_spv(bm == 32),
            FlashStage::Dequant(dt) if hd == ATTN_FLASH_HD256_MAX_HD => {
                crate::kernels::attn_flash_own_hd256_deq_spv(dt).expect(
                    "attention_prefill_flash: no hd=256 dequant-in-flash build for KV dtype",
                )
            }
            // Dequant on the warp-eligible geometry keeps the register-tiled warp path; otherwise
            // (hd!=128 impossible here, or `attn_flash.warp = false`) falls to the split-K partial
            // build.
            FlashStage::Dequant(dt) if warp => {
                crate::kernels::attn_flash_warp_deq_spv(dt, bm == 32)
                    .expect("attention_prefill_flash: no warp dequant-in-flash build for KV dtype")
            }
            FlashStage::Dequant(dt) => crate::kernels::attn_flash_partial_deq_spv(dt, bm == 32)
                .expect("attention_prefill_flash: no dequant-in-flash build for KV dtype"),
            FlashStage::Off => {
                if row_own {
                    crate::kernels::attn_flash_own_spv(bm)
                } else {
                    match (warp, bm, bda) {
                        (true, 32, true) => (
                            "attn_flash_warp_bm32_bda",
                            crate::kernels::attn_flash_warp_bm32_bda_spv(),
                        ),
                        (true, 32, false) => (
                            "attn_flash_warp_bm32",
                            crate::kernels::attn_flash_warp_bm32_spv(),
                        ),
                        (true, _, true) => (
                            "attn_flash_warp_bda",
                            crate::kernels::attn_flash_warp_bda_spv(),
                        ),
                        (true, _, false) => {
                            ("attn_flash_warp", crate::kernels::attn_flash_warp_spv())
                        }
                        (false, 32, true) => (
                            "attn_flash_partial_bm32_bda",
                            crate::kernels::attn_flash_partial_bm32_bda_spv(),
                        ),
                        (false, 32, false) => (
                            "attn_flash_partial_bm32",
                            crate::kernels::attn_flash_partial_bm32_spv(),
                        ),
                        (false, _, true) => (
                            "attn_flash_partial_bda",
                            crate::kernels::attn_flash_partial_bda_spv(),
                        ),
                        (false, _, false) => (
                            "attn_flash_partial",
                            crate::kernels::attn_flash_partial_spv(),
                        ),
                    }
                }
            }
        };
        // BDA grows the push by four u32 (k_lo/k_hi/v_lo/v_hi) after the 8 base fields and the
        // scale; planar Q8_0 in-flash dequant appends `cap` (1 u32 = 40 B); bound keeps 36 B.
        let q8_planar = matches!(stage, FlashStage::Dequant(infr_core::DType::Q8_0));
        let plen: usize = if bda {
            52
        } else if q8_planar {
            40
        } else {
            36
        };
        let (pname, pspv) = flash_kernel(self.be.tuning(), (pname, pspv));
        let kp = self.be.kernel_sg(pname, pspv, 6, plen as u32, 32);
        let mut pp = [0u8; 52];
        pp[0..4].copy_from_slice(&mpad.to_ne_bytes());
        pp[4..8].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        pp[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
        pp[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
        pp[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
        pp[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        // When `sinks` is present at `n_splits == 1`, pass 0 for `pc.n_splits` on non-cm2 partials
        // so they skip their `pc.n_splits == 1u` direct-normalize shortcut and emit unnormalized
        // `(po, pm, pl)` for `attn_flash_combine_sinks` (which still receives `n_splits == 1`).
        let n_splits_pc = if !direct_out && !cm2 && n_splits == 1 {
            0u32
        } else {
            n_splits
        };
        pp[24..28].copy_from_slice(&n_splits_pc.to_ne_bytes());
        pp[28..32].copy_from_slice(&ksplit.to_ne_bytes());
        pp[32..36].copy_from_slice(&scale.to_ne_bytes());
        if q8_planar {
            pp[36..40].copy_from_slice(&(kv_cap as u32).to_ne_bytes());
        } else if let Some((k_addr, v_addr)) = kv_addr.filter(|_| bda) {
            pp[36..40].copy_from_slice(&(k_addr as u32).to_ne_bytes());
            pp[40..44].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
            pp[44..48].copy_from_slice(&(v_addr as u32).to_ne_bytes());
            pp[48..52].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        }
        let out_buf = if direct_out { attn } else { po };
        self.math(om::attn_flash(kv, kv));
        self.dispatch3(
            kp,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(out_buf),
                Self::vkb(pm),
                Self::vkb(pl),
            ],
            3,
            &pp[..plen],
            tile_wg,
            n_splits,
            1,
        );
        if !direct_out {
            // combine → attn
            self.attn_flash_combine(
                [po, pm, pl],
                sinks,
                attn,
                [mpad, nh as u32, hd as u32, n_splits],
            );
        }
    }

    /// The tile, split count and build family of an [`Self::attention_prefill_flash`] call, or an
    /// error when even the smallest tile for the chosen family exceeds the device's
    /// `maxComputeSharedMemorySize`.
    fn flash_plan(&self, shape: FlashShape) -> Result<FlashPlan> {
        let FlashShape {
            stage,
            kv_addr,
            mpad,
            n,
            kv_len,
            nh,
            nkv,
            hd,
        } = shape;
        let shared = self.be.max_shared_memory_bytes();
        let staged = !matches!(stage, FlashStage::Off);
        // `attn_flash.splits`, else the `attn_flash.*` policy.
        let base_wg = (mpad / 64) * nh as u32;
        // `attn_flash.coopmat2`: bound f16 flash at hd=64/128/256/512 takes the
        // `VK_NV_cooperative_matrix2` build ahead of the fold, `sg_rows`, `row_own` and hd=256
        // `attn_flash_own` paths.
        if matches!(stage, FlashStage::Off)
            && kv_addr.is_none()
            && crate::kernels::flash_coopmat2_hd_ok(self.be.caps(), self.be.tuning(), hd)
        {
            let (_, _, bm) = crate::kernels::attn_flash_cm2_spv_for_hd(hd).expect("checked");
            let tile_wg = (mpad / bm) * nh as u32;
            let n_splits = self.be.tuning().flash.count(tile_wg, kv_len as u32);
            return Ok(FlashPlan {
                stage,
                warp: false,
                cm2: true,
                row_own: false,
                sg_rows: false,
                fold: None,
                n_splits,
                bm,
                tile_wg,
            });
        }
        // hd=256: supports GQA-folded `attn_flash_own_fold*_hd256`, subgroup-row
        // `attn_flash_sg_hd256`, in-flash KV dequant `attn_flash_own_bm16_hd256_deq_*`, and the
        // BM=16 accumulator-O `attn_flash_own_bm16_hd256` fallback. No f16 `Stage` or BDA builds.
        if hd == ATTN_FLASH_HD256_MAX_HD {
            if matches!(stage, FlashStage::Stage) {
                return Err(be(format!(
                    "attention_prefill_flash: hd=256 has no f16 Stage build, got {stage:?}"
                )));
            }
            if kv_addr.is_some() {
                return Err(be(
                    "attention_prefill_flash: hd=256 has no KV device-address (BDA) build"
                        .to_string(),
                ));
            }
            let bound_off_warp =
                matches!(stage, FlashStage::Off) && flash_warp_on(self.be.tuning());
            let fold = if bound_off_warp {
                flash_fold_plan(
                    self.be.tuning(),
                    shared,
                    self.be.caps().compute_units,
                    n,
                    nh,
                    nkv,
                    kv_len,
                )
            } else {
                None
            };
            // Unfolded hd=256 stays on `attn_flash_own_bm16_hd256` (BM=16, 9,408 B LDS): on RDNA3
            // it beats wider BM=32/BM=64 tiles and `attn_flash_sg` at HD=256 (which holds oacc[16]
            // in registers and reloads Q every block). Small-M GQA calls take `fold` above.
            let bm = match fold {
                Some((bm, _)) => bm,
                None => flash_bm_checked(hd, shared, n, false, false, staged).ok_or_else(|| {
                    let need = if staged {
                        flash_hd256_deq_shared_bytes()
                    } else {
                        flash_hd256_tile_shared_bytes()
                    };
                    be(format!(
                        "attention_prefill_flash: hd=256 BM={FLASH_HD256_BM} tile ({stage:?}) \
                         needs {need} B of shared memory, exceeding \
                         maxComputeSharedMemorySize ({shared} B)"
                    ))
                })?,
            };
            let tile_wg = match fold {
                Some((bm, _)) => (n as u32).div_ceil(bm / (nh / nkv) as u32) * nkv as u32,
                None => (mpad / bm) * nh as u32,
            };
            let n_splits = match fold {
                Some((_, splits)) => splits,
                None => self.be.tuning().flash.count(tile_wg, kv_len as u32),
            };
            return Ok(FlashPlan {
                stage,
                warp: false,
                cm2: false,
                row_own: false,
                sg_rows: false,
                fold,
                n_splits,
                bm,
                tile_wg,
            });
        }
        let unfolded_splits = self.be.tuning().flash.count(base_wg, kv_len as u32);
        // hd=128 → register-blocked partial (always via partial+combine). Other hd → the
        // 4-subgroup path: single fused kernel for n_splits==1, else the scalar partial.
        //
        // Shared scratch (BN=64, HD=128):
        // - Unstaged warp partial (`FlashStage::Off`): `bm * 972` B (`Ss+Ps+Os+mrow/lrow/corr` +
        //   masked V tiles): `bm=64` → 62,208 B (64 KB device, e.g. RADV); `bm=32` → 31,104 B
        //   (fits NVIDIA 48 KB / MoltenVK & AMD Windows 32 KB).
        // - Staged / dequant (`-DSTAGE` / `-DDEQUANT`): `bm * 908 + 4096` B (`KVstg` slab in place
        //   of `Vt`): `bm=64` → 62,208 B (64 KB); `bm=32` → 33,152 B (exceeds 32 KB).
        //
        // `resolve_flash_stage` already falls `FlashStage::Stage` back to `FlashStage::Off` when
        // staged `bm=32` does not fit and unstaged `bm=32` does; the adapter's `flash_dequant_fmt`
        // gates `FlashStage::Dequant` on the same check so quantized KV uses the f16 prepass, and
        // `flash_gate` skips coopmat flash entirely below `flash_min_shared_bytes()` (31,104 B).
        // `flash_bm_checked` still checks the chosen tile here so direct recorder callers get an
        // explicit error instead of a pipeline-creation failure.
        // `attn_flash.force_bm32` forces the small tile even on a 64 KB device: a tuning row sets
        // it where the small tile is the faster one (bit-identical output), and a test pins it so
        // the bm=32 shaders run on any GPU.
        let force_bm32 = self.be.tuning().flash_force_bm32;
        // `attn_flash.warp = false` routes to the non-warp partial. Both
        // warp and non-warp paths have a bm=32 build (at most 31104 B) that fits sub-64 KB
        // devices, so the knob is honored everywhere — no longer forced back to warp on NVIDIA /
        // MoltenVK.
        // Dequant-in-flash (Lever 2) now has a WARP build (attn_flash_warp_deq_*), so `Dequant` also
        // keeps the fast register-tiled warp path here — it no longer forfeits warp to the ~2x-slower
        // `attn_flash_partial` (kv-decode-perf-levers). `Stage` (Lever 5, f16) still has builds only
        // for the split-K `attn_flash_partial`, so it alone forces that path (no fused `attn_flash`).
        let warp = matches!(stage, FlashStage::Off | FlashStage::Dequant(_))
            && hd == 128
            && flash_warp_on(self.be.tuning());
        let bound_off_warp = warp && matches!(stage, FlashStage::Off) && kv_addr.is_none();
        // `attn_flash.row_own` takes the accumulator-O build, which has no BDA twin —
        // an address-read KV cache keeps the shared-O `_bda` build.
        let row_own = bound_off_warp && self.be.tuning().flash_row_own;
        // The GQA fold picks its own tile (the build the folded rows fill) and split
        // count (raised to refill the grid the fold shrank). When it activates it takes precedence
        // over `attn_flash.sg_rows` and `attn_flash.row_own`; unfolded calls keep their own route.
        let fold = if bound_off_warp
            || (hd == 64
                && matches!(stage, FlashStage::Off)
                && kv_addr.is_none()
                && flash_warp_on(self.be.tuning()))
        {
            flash_fold_plan(
                self.be.tuning(),
                shared,
                self.be.caps().compute_units,
                n,
                nh,
                nkv,
                kv_len,
            )
        } else {
            None
        };
        // `attn_flash.sg_rows`: the bound f16 warp path takes the build whose subgroups each own
        // 16 rows, 64 rows a workgroup (16,384 B shared, bit-identical to either tile), taking
        // precedence over `attn_flash.row_own` and `attn_flash_warp` — except when
        // `attn_flash.gqa_fold` activates for a small-m GQA call, which takes the folded build.
        let bound_off_sg = (bound_off_warp
            || (hd == 64
                && matches!(stage, FlashStage::Off)
                && kv_addr.is_none()
                && flash_warp_on(self.be.tuning())))
            && fold.is_none();
        let sg_rows = bound_off_sg && self.be.tuning().flash_sg_rows;
        let n_splits = fold.map_or(unfolded_splits, |(_, splits)| splits);
        // Partial tiles (rows < 64, the small-m deep-kv tier) take BM=32 (or BM=16 for row_own at
        // n <= 16): less padded-row waste and less shared scratch. Full tiles (rows >= 64) keep
        // the device-based pick — BM=64 wins there when shared fits.
        let bm = match fold {
            Some((bm, _)) => bm,
            None if sg_rows => {
                if shared < FLASH_SG_SHARED_BYTES {
                    return Err(be(format!(
                        "attention_prefill_flash: attn_flash_sg needs {FLASH_SG_SHARED_BYTES} B \
                         of shared memory, exceeding maxComputeSharedMemorySize ({shared} B)"
                    )));
                }
                64
            }
            None => {
                flash_bm_checked(hd, shared, n, force_bm32, row_own, staged).ok_or_else(|| {
                    let (label, min_bm, need) = if staged {
                        (
                            "staged/dequant flash tile",
                            32u32,
                            flash_tile_shared_bytes(32, true),
                        )
                    } else if row_own {
                        let min_bm = if n <= 16 { 16 } else { 32 };
                        (
                            "attn_flash_own",
                            min_bm,
                            flash_own_tile_shared_bytes(min_bm),
                        )
                    } else {
                        (
                            "unstaged flash tile",
                            32,
                            flash_tile_shared_bytes(32, false),
                        )
                    };
                    be(format!(
                        "attention_prefill_flash: {label} ({stage:?}) needs {need} B of shared \
                     memory at BM={min_bm}, exceeding maxComputeSharedMemorySize ({shared} B)"
                    ))
                })?
            }
        };
        // Each workgroup covers `bm` query rows → mpad/bm×nh groups (mpad is 64-aligned → /16, /32
        // exact). Folded, a workgroup covers bm/g tokens of one KV head: ceil(rows/(bm/g))×nkv
        // groups, so the padding tokens do not dispatch.
        let tile_wg = match fold {
            Some((bm, _)) => (n as u32).div_ceil(bm / (nh / nkv) as u32) * nkv as u32,
            None => (mpad / bm) * nh as u32,
        };
        Ok(FlashPlan {
            stage,
            warp,
            cm2: false,
            row_own,
            sg_rows,
            fold,
            n_splits,
            bm,
            tile_wg,
        })
    }

    /// Non-coopmat shared-memory fma flash-attention prefill (`attn_nc_fa.comp`,
    /// adapter/lower/attention/route.rs `nc_fa_ok` — the Intel Arc tier): fused tile QK^T → online
    /// softmax → PV, one workgroup per (BM-row query tile, head), no subgroup ops, no pinned
    /// subgroup size, no scratch buffers. Handles causal + sliding-window masks, ring KV caches
    /// (position → row via the `cap` push constant, attn_partial's mapping), caller scale (0 →
    /// 1/√hd) and GQA. f16 KV only (the adapter dequants quantized KV to the f16 ring-layout
    /// scratch before rows>1 attention). `q`/`attn` rows need NOT be tile-padded: pad rows stage
    /// zeros / are never written. The P·V loop's shape is the backend's `attn_nc_fa.pv_unroll8`;
    /// `attn_nc_fa.gqa_heads` lets a workgroup take 2 or 4 heads of one kv group (narrowed by
    /// `kernels::attn_gqa_heads`), bit-identical to the one-head tiles, and `attn_nc_fa.rows = 64`
    /// doubles a GQA tile's rows where `kernels::attn_nc_fa_rows` allows it, bit-identical to 32
    /// (for finite inputs).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn attention_prefill_nc_fa(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        attn: &dyn Buffer,
        rows: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos: usize,
        window: usize,
        scale: f32,
        cap: usize,
    ) {
        self.attention_prefill_nc_fa_impl(
            q, kc, vc, attn, rows, kv_len, nh, nkv, hd, pos, window, scale, cap, None,
        );
    }

    /// Bidirectional non-causal FlashAttention (`attn_nc_fa.comp -DBIDIR`): handles
    /// `AttnMask::Canvas` (`mask_type = 0`, `param = lo`), `AttnMask::BidirectionalSwa`
    /// (`mask_type = 1`, `param = window`), `AttnMask::BidirectionalAlibi` (`mask_type = 2`,
    /// `param = max_bias_bits`), and `AttnMask::BidirectionalLeftWindow` (`mask_type = 3`,
    /// `param = window`). A Canvas launch over hd 257..=512 takes the wider tile build where
    /// `attn_nc_fa.canvas_tile` asks for it (`kernels::attn_nc_fa_bidir_tiled`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub(crate) fn attention_prefill_nc_fa_bidir_impl(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        attn: &dyn Buffer,
        rows: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos: usize,
        mask_type: u32,
        mask_param: u32,
        scale: f32,
        cap: usize,
    ) {
        let tiled = crate::kernels::attn_nc_fa_bidir_tiled(
            self.tuning().attn_nc_fa_canvas_tile,
            mask_type == 0,
            hd,
            rows,
            self.be.max_shared_memory_bytes(),
        );
        let (name, spv, bm) = crate::kernels::attn_nc_fa_bidir_spv(hd, tiled)
            .expect("attention_prefill_nc_fa_bidir: hd gated <= 512");
        let k = self.be.kernel(name, spv, 4, 40);
        let mut p = [0u8; 40];
        p[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        p[4..8].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        p[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
        p[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
        p[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
        p[20..24].copy_from_slice(&(pos as u32).to_ne_bytes());
        p[24..28].copy_from_slice(&mask_param.to_ne_bytes());
        p[28..32].copy_from_slice(&scale.to_ne_bytes());
        p[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        p[36..40].copy_from_slice(&mask_type.to_ne_bytes());
        let groups = (rows.div_ceil(bm) * nh) as u32;
        if rows > 1 {
            self.work_next(
                crate::work::Family::FloatTile,
                4 * rows as u64 * kv_len as u64 * hd as u64 * nh as u64,
                crate::work::Split::Flat,
            );
        }
        self.math(om::ATTN_F32);
        self.dispatch(
            k,
            &[Self::vkb(q), Self::vkb(kc), Self::vkb(vc), Self::vkb(attn)],
            1,
            &p,
            groups,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub(crate) fn attention_prefill_nc_fa_impl(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        attn: &dyn Buffer,
        rows: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos: usize,
        window: usize,
        scale: f32,
        cap: usize,
        sinks: Option<&dyn Buffer>,
    ) {
        let (gqa, name, spv, bm) = if sinks.is_some() {
            let (name, spv, bm) = crate::kernels::attn_nc_fa_sinks_spv(hd)
                .expect("attention_prefill_nc_fa: hd gated <= 512");
            (1usize, name, spv, bm)
        } else {
            let gqa = crate::kernels::attn_gqa_heads(self.tuning().attn_nc_fa_gqa_heads, nh, nkv);
            let rows64 = crate::kernels::attn_nc_fa_rows(
                self.tuning().attn_nc_fa_rows,
                gqa,
                hd,
                self.be.max_shared_memory_bytes(),
            );
            let (name, spv, bm) = crate::kernels::attn_nc_fa_spv(
                hd,
                self.tuning().attn_nc_fa_pv_unroll8,
                gqa,
                rows64,
            )
            .expect("attention_prefill_nc_fa: hd gated <= 512");
            (gqa, name, spv, bm)
        };
        let n_bufs = if sinks.is_some() { 5 } else { 4 };
        let k = self.be.kernel(name, spv, n_bufs, 36);
        let p = prefill_tile_push(rows, kv_len, nh, nkv, hd, pos, window, scale, cap);
        // One workgroup per (query tile of bm / gqa rows, group of gqa heads; gqa divides nh),
        // reading only `gl_WorkGroupID`.
        let groups = (rows.div_ceil(bm / gqa) * (nh / gqa)) as u32;
        // QK^T and PV over at most `kv_len` keys, two FLOPs per multiply-add.
        if rows > 1 {
            self.work_next(
                crate::work::Family::FloatTile,
                4 * rows as u64 * kv_len as u64 * hd as u64 * nh as u64,
                crate::work::Split::Flat,
            );
        }
        if let Some(sk) = sinks {
            self.math(om::ATTN_F32);
            self.dispatch(
                k,
                &[
                    Self::vkb(q),
                    Self::vkb(kc),
                    Self::vkb(vc),
                    Self::vkb(sk),
                    Self::vkb(attn),
                ],
                1,
                &p,
                groups,
            );
        } else {
            self.math(om::ATTN_F32);
            self.dispatch(
                k,
                &[Self::vkb(q), Self::vkb(kc), Self::vkb(vc), Self::vkb(attn)],
                1,
                &p,
                groups,
            );
        }
    }

    /// FlashAttention-2 register-O prefill (Br=128, per-thread register accumulator → no \[Br\]\[HD\]
    /// shared O; 2× the query tile of the shared-Os flash → fewer q-tiles). hd MUST be 128 and the
    /// caller MUST allocate q/attn/po to mpad128 = ceil(n/128)*128 rows. Split-K → partials → combine.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn attention_prefill_flash_reg(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        attn: &dyn Buffer,
        po: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        n: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        // #74 slice 4 resurrection: Some((k_addr, v_addr)) → read KV by device address via the `_bda`
        // builds (kc/vc stay bound inert for the store→read hazard edge); None → bound, as before.
        kv_addr: Option<(u64, u64)>,
    ) {
        // Register-O shared = BR*FLASH_REG_SHARED_PER_ROW: BR=128 → 62976 B (needs 64 KB); BR=64 →
        // 31488 B (NVIDIA 48 KB / MoltenVK 32 KB). BR=128 where it fits, else BR=64, with no
        // check that BR=64 fits.
        let br = flash_reg_br(self.be.max_shared_memory_bytes());
        self.attention_prefill_flash_reg_br(
            q, kc, vc, attn, po, pm, pl, n, kv_len, nh, nkv, hd, pos_offset, kv_addr, br,
        );
    }

    /// The last pass of a split flash prefill: merges each (row, head)'s `n_splits` partials into
    /// `attn`.
    pub(super) fn attn_flash_combine(
        &self,
        [po, pm, pl]: [&dyn Buffer; 3],
        sinks: Option<&dyn Buffer>,
        attn: &dyn Buffer,
        [mpad, nh, hd, n_splits]: [u32; 4],
    ) {
        let mut pc2 = [0u8; 16];
        pc2[0..4].copy_from_slice(&mpad.to_ne_bytes());
        pc2[4..8].copy_from_slice(&nh.to_ne_bytes());
        pc2[8..12].copy_from_slice(&hd.to_ne_bytes());
        pc2[12..16].copy_from_slice(&n_splits.to_ne_bytes());
        if let Some(sk) = sinks {
            let kc2 = self.be.kernel_sg(
                "attn_flash_combine_sinks",
                crate::kernels::attn_flash_combine_sinks_spv(),
                5,
                16,
                32,
            );
            self.neutral();
            self.dispatch_wide(
                kc2,
                &[
                    Self::vkb(po),
                    Self::vkb(pm),
                    Self::vkb(pl),
                    Self::vkb(sk),
                    Self::vkb(attn),
                ],
                1,
                &pc2,
                mpad * nh,
            );
        } else {
            let kc2 = self.be.kernel_sg(
                "attn_flash_combine",
                crate::kernels::attn_flash_combine_spv(),
                4,
                16,
                32,
            );
            self.neutral();
            self.dispatch_wide(
                kc2,
                &[Self::vkb(po), Self::vkb(pm), Self::vkb(pl), Self::vkb(attn)],
                1,
                &pc2,
                mpad * nh,
            );
        }
    }

    /// [`Self::attention_prefill_flash_reg`] with the row tile `br` (128 or 64) given, so a test
    /// can run the BR=64 build on a device whose shared memory would pick 128.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub(crate) fn attention_prefill_flash_reg_br(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        attn: &dyn Buffer,
        po: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        n: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        kv_addr: Option<(u64, u64)>,
        br: u32,
    ) {
        assert!(
            hd == 128,
            "attention_prefill_flash_reg: hd={hd}, its shader takes hd=128 only"
        );
        // mpad is 128-aligned → divisible by both BR tiles.
        let mpad = (n.div_ceil(128) * 128) as u32;
        let base_wg = (mpad / br) * nh as u32;
        // `attn_flash.splits`, else the `attn_flash.*` policy.
        let n_splits = self.be.tuning().flash.count(base_wg, kv_len as u32);
        let ksplit = (kv_len as u32).div_ceil(n_splits).div_ceil(64) * 64;
        let bda = kv_addr.is_some();
        let (rname, rspv): (&'static str, &[u32]) = match (br == 64, bda) {
            (true, true) => (
                "attn_flash_reg_br64_bda",
                crate::kernels::attn_flash_reg_br64_bda_spv(),
            ),
            (true, false) => (
                "attn_flash_reg_br64",
                crate::kernels::attn_flash_reg_br64_spv(),
            ),
            (false, true) => (
                "attn_flash_reg_bda",
                crate::kernels::attn_flash_reg_bda_spv(),
            ),
            (false, false) => ("attn_flash_reg", crate::kernels::attn_flash_reg_spv()),
        };
        let plen: usize = if bda { 48 } else { 32 };
        let kp = self.be.kernel_sg(rname, rspv, 6, plen as u32, 32);
        let mut pp = [0u8; 48];
        pp[0..4].copy_from_slice(&mpad.to_ne_bytes());
        pp[4..8].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        pp[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
        pp[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
        pp[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
        pp[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        pp[24..28].copy_from_slice(&n_splits.to_ne_bytes());
        pp[28..32].copy_from_slice(&ksplit.to_ne_bytes());
        if let Some((k_addr, v_addr)) = kv_addr {
            pp[32..36].copy_from_slice(&(k_addr as u32).to_ne_bytes());
            pp[36..40].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
            pp[40..44].copy_from_slice(&(v_addr as u32).to_ne_bytes());
            pp[44..48].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        }
        let direct_out = n_splits == 1;
        let out_buf = if direct_out { attn } else { po };
        self.math(om::ATTN_FLASH);
        self.dispatch3(
            kp,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(out_buf),
                Self::vkb(pm),
                Self::vkb(pl),
            ],
            3,
            &pp[..plen],
            base_wg,
            n_splits,
            1,
        );
        if !direct_out {
            // combine → attn
            self.attn_flash_combine(
                [po, pm, pl],
                None,
                attn,
                [mpad, nh as u32, hd as u32, n_splits],
            );
        }
    }
}

/// The bytes [`prefill_tile_push`] writes.
pub(super) const PREFILL_TILE_PUSH_BYTES: usize = 36;

/// The push block `attn_nc_fa` and `attn_flash_cm8` share. `scale` 0 takes the kernel's `1/√hd`,
/// and `cap` is the cache's elements, from which it derives the ring's rows.
#[expect(clippy::too_many_arguments, reason = "one argument per push constant")]
pub(super) fn prefill_tile_push(
    rows: usize,
    kv_len: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    pos: usize,
    window: usize,
    scale: f32,
    cap: usize,
) -> [u8; PREFILL_TILE_PUSH_BYTES] {
    let mut p = [0u8; PREFILL_TILE_PUSH_BYTES];
    let words = [rows, kv_len, nh, nkv, hd, pos, window].map(|v| v as u32);
    p[..28].copy_from_slice(bytemuck::cast_slice(&words));
    p[28..32].copy_from_slice(&scale.to_ne_bytes());
    p[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
    p
}
