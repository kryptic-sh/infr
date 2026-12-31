//! The `Recorder`'s MLA, lightning indexer and compressor ops: `mla`, the indexer and its top-k
//! mask, the row gather and the pooled compress.

use super::*;

/// Query-row tile of the 576/512 MLA cooperative-matrix flash core
/// (`attn_flash_own_bm16_hd576_512`).
pub const MLA_FLASH_BM: u32 = 16;

/// Key/query width of the 576/512 MLA flash core (`kv_lora_rank + qk_rope_dim`).
pub const MLA_FLASH_HD_K: u32 = 576;

/// Value/output width of the 576/512 MLA flash core (`kv_lora_rank`).
pub const MLA_FLASH_HD_V: u32 = 512;

/// Shared memory required by `attn_flash_own_bm16_hd576_512` (`BM=16`, `BN=64`, `WARPS_N=4`):
/// `Ss[16*64]` f32 (4096) + `Ps[16*64]` f16 (2048) + `Oscr[4*256]` f32 (4096) + `mrow`/`lrow`/
/// `corr` (192) + `Vt[4*256]` f16 (2048) = 12,480 B.
pub const MLA_FLASH_SHARED_BYTES: u32 = 12_480;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// MLA attention (DeepSeek V2/V3 absorbed form). One workgroup per (token, head), laid out as
    /// an `n_head` by `rows` grid, and that group's 128 lanes cooperate on the one head's
    /// math. The KV cache holds ONE row per token (key_length = kv_lora_rank + qk_rope_dim wide).
    ///
    /// The kernel's `sq`/`sv` shared arrays are fixed-size; the caller must have checked the dims
    /// against `MLA_MAX_KEY_LEN` / `MLA_MAX_KV_LORA_RANK` in `adapter/lower/attention_mla.rs` (the
    /// `Op::Mla` arm there does) — a wider latent overruns shared memory here with no diagnostic.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn mla(
        &self,
        q: &dyn Buffer,
        k_cache: &dyn Buffer,
        wk_b: &dyn Buffer,
        wv_b: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        kv_len: u32,
        n_head: u32,
        q_head_dim: u32,
        kv_lora_rank: u32,
        qk_nope_dim: u32,
        qk_rope_dim: u32,
        v_head_dim: u32,
        scale: f32,
        pos: u32,
        mask_type: u32,
        window: u32,
        theta: f32,
        // The internal q_pe rope's per-pair frequencies (`qk_rope_dim/2` floats):
        // `VulkanBackend::rope_freq_table` for `theta` and `qk_rope_dim`. `None` selects the
        // `-DNO_ROPE` build (`theta == 0.0`, skipping RoPE and copying `q_pe` directly).
        freqs: Option<&dyn Buffer>,
        cache_cap_rows: u32,
        // `AttnMask::Canvas { lo }`'s lower bound. Read by the shader on `mask_type == 2` only;
        // pass 0 for the causal and sliding-window masks, which derive their own `lo`.
        canvas_lo: u32,
        // YaRN per-pair frequency divisors for the internal q_pe rope (`qk_rope_dim/2` floats) —
        // selects the `-DFREQ_FACTORS` kernel build (ignored when `freqs` is `None`).
        freq_factors: Option<&dyn Buffer>,
        // deepseek32's additive `[rows, kv_len]` top-k score mask — selects the `-DKEY_BIAS`
        // build. Independent of `freq_factors` and `sinks`.
        key_bias: Option<&dyn Buffer>,
        // Per-head attention-sink logits `[n_head]` (`Op::Mla::sinks`) — selects the `-DSINKS`
        // build. Binds before `dst`, which stays the trailing (hazard-tracked write) binding.
        sinks: Option<&dyn Buffer>,
    ) {
        let key_len = (kv_lora_rank + qk_rope_dim) as usize;
        assert_shared_limit("mla", "key_len", key_len, MLA_MAX_KEY_LEN);
        let lora = kv_lora_rank as usize;
        assert_shared_limit("mla", "kv_lora_rank", lora, MLA_MAX_KV_LORA_RANK);
        assert!(
            kv_lora_rank.is_multiple_of(2) && qk_rope_dim.is_multiple_of(2),
            "mla: kv_lora_rank={kv_lora_rank} and qk_rope_dim={qk_rope_dim} must both be even \
             (kread2 reads u32-packed f16 pairs)"
        );
        let mut push = [0u8; 60];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&kv_len.to_ne_bytes());
        push[8..12].copy_from_slice(&n_head.to_ne_bytes());
        push[12..16].copy_from_slice(&q_head_dim.to_ne_bytes());
        push[16..20].copy_from_slice(&kv_lora_rank.to_ne_bytes());
        push[20..24].copy_from_slice(&qk_nope_dim.to_ne_bytes());
        push[24..28].copy_from_slice(&qk_rope_dim.to_ne_bytes());
        push[28..32].copy_from_slice(&v_head_dim.to_ne_bytes());
        push[32..36].copy_from_slice(&scale.to_ne_bytes());
        push[36..40].copy_from_slice(&pos.to_ne_bytes());
        push[40..44].copy_from_slice(&mask_type.to_ne_bytes());
        push[44..48].copy_from_slice(&window.to_ne_bytes());
        push[48..52].copy_from_slice(&theta.to_ne_bytes());
        push[52..56].copy_from_slice(&cache_cap_rows.to_ne_bytes());
        push[56..60].copy_from_slice(&canvas_lo.to_ne_bytes());
        // The optional reads bind BEFORE dst, in the exact order `mla.comp` declares them:
        // [q, k_cache, wk_b, wv_b, (rf), (ff), (kbias), (sinks), dst]. The hazard tracker treats
        // the trailing `n_out` bindings as writes, so `dst` must stay last.
        let mut bufs = vec![
            Self::vkb(q),
            Self::vkb(k_cache),
            Self::vkb(wk_b),
            Self::vkb(wv_b),
        ];
        let rope = match (freqs, freq_factors) {
            (None, _) => crate::kernels::MlaRope::NoRope,
            (Some(rf), Some(ff)) => {
                bufs.push(Self::vkb(rf));
                bufs.push(Self::vkb(ff));
                crate::kernels::MlaRope::FreqFactors
            }
            (Some(rf), None) => {
                bufs.push(Self::vkb(rf));
                crate::kernels::MlaRope::Plain
            }
        };
        bufs.extend(key_bias.map(Self::vkb));
        bufs.extend(sinks.map(Self::vkb));
        bufs.push(Self::vkb(dst));
        let sg = crate::kernels::mla_sg_tier(self.be.tuning(), self.be.caps());
        let (name, spv) = crate::kernels::mla_kernel(sg, rope, key_bias.is_some(), sinks.is_some());
        // The `-DMLA_SG` builds specialize `P_SG` / `P_WARPS` via `params.glsl` (`P_WG_X = 128`
        // with `REQUIRE_FULL_SUBGROUPS`, pinning `mla.sg_width`). The scalar builds need neither
        // and keep the unpinned pipeline they have always had.
        let k = if sg {
            self.be.kernel_params(
                name,
                spv,
                bufs.len(),
                60,
                self.wg128_params(self.be.tuning().mla_sg_width),
            )
        } else {
            self.be.kernel(name, spv, bufs.len(), 60)
        };
        self.math(om::ATTN_F32_Q);
        // Tagged for one row too: a decode step over a deep cache is seconds over the layers.
        let work = crate::work::MlaWork {
            rows,
            n_head,
            kv_len,
            pos,
            mask_type,
            window,
            canvas_lo,
            kv_lora_rank,
            qk_nope_dim,
            qk_rope_dim,
            v_head_dim,
        };
        self.work_next(
            crate::work::Family::Latent,
            work.flops(),
            crate::work::Split::WideGrid,
        );
        // The shader takes its flat (row, head) index as `x + y * gl_NumWorkGroups.x`, so a
        // head per `x` and a row per `y` is that index with no padding, and the work bound cuts
        // between whole rows however many workgroups there are (`Split::WideGrid`). A grid with a
        // side past the guaranteed limit takes `dispatch_wide`'s layout instead.
        let split = Self::split_point_x();
        let (x, y) = if rows.max(n_head) <= split {
            (n_head, rows)
        } else {
            Self::wide_grid(rows * n_head, split)
        };
        self.dispatch3(k, &bufs, 1, &push, x, y, 1);
    }

    /// Batched multi-head `Q8_0` coopmat GEMM (`native_gemm_warp.comp` built with `-DFMT_Q8_0
    /// -DNARROW_N -DBK32 -DBATCHED_HEADS`): for each head `h` in `0..n_head` (grid Z), computes
    /// `C[m, h, n] = A[m, h, k] · W[h, n, k]^T` with arbitrary row/head strides on `A` and `C`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding, shape, and stride push constant"
    )]
    pub fn matmul_native_q8_batched_heads(
        &self,
        a: &dyn Buffer,
        w: &dyn Buffer,
        c: &dyn Buffer,
        m: u32,
        n_head: u32,
        n: u32,
        k: u32,
        a_row_stride: u32,
        a_head_stride: u32,
        c_row_stride: u32,
        c_head_stride: u32,
    ) {
        assert!(
            k.is_multiple_of(32),
            "matmul_native_q8_batched_heads: k ({k}) must be a multiple of 32"
        );
        let (name, spv, bm) = crate::kernels::native_gemm_warp_q8_batched_heads_spv(m);
        let kern = self.be.kernel_sg(name, spv, 3, 28, 32);
        let mut push = [0u8; 28];
        push[0..4].copy_from_slice(&m.to_ne_bytes());
        push[4..8].copy_from_slice(&n.to_ne_bytes());
        push[8..12].copy_from_slice(&k.to_ne_bytes());
        push[12..16].copy_from_slice(&a_row_stride.to_ne_bytes());
        push[16..20].copy_from_slice(&a_head_stride.to_ne_bytes());
        push[20..24].copy_from_slice(&c_row_stride.to_ne_bytes());
        push[24..28].copy_from_slice(&c_head_stride.to_ne_bytes());
        let tiles_m = m.div_ceil(bm);
        let tiles_n = n.div_ceil(128);
        let groups_x = tiles_m * tiles_n;
        self.tag_gemm(
            crate::work::Family::Matrix,
            (m as usize) * (n_head as usize),
            k as usize,
            n as usize,
        );
        self.math(om::f16_operand(infr_core::DType::Q8_0));
        self.dispatch3(
            kern,
            &[Self::vkb(a), Self::vkb(w), Self::vkb(c)],
            1,
            &push,
            groups_x,
            1,
            n_head,
        );
    }

    /// Non-coopmat batched multi-head `Q8_0` FMA GEMM (`native_gemm_fma.comp` built with
    /// `-DFMT_Q8_0 -DBATCHED_HEADS`, `BM=64`, `BN=64`, `BK=32`, no subgroup ops or cooperative
    /// matrices): serves three-step `Op::Mla` on devices without `16x16x16` f16 coopmat.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding, shape, and stride push constant"
    )]
    pub fn matmul_native_q8_batched_heads_fma(
        &self,
        a: &dyn Buffer,
        w: &dyn Buffer,
        c: &dyn Buffer,
        m: u32,
        n_head: u32,
        n: u32,
        k: u32,
        a_row_stride: u32,
        a_head_stride: u32,
        c_row_stride: u32,
        c_head_stride: u32,
    ) {
        assert!(
            k.is_multiple_of(32),
            "matmul_native_q8_batched_heads_fma: k ({k}) must be a multiple of 32"
        );
        let (name, spv, bm) = crate::kernels::native_gemm_fma_q8_batched_heads_spv();
        let kern = self.be.kernel(name, spv, 3, 28);
        let mut push = [0u8; 28];
        push[0..4].copy_from_slice(&m.to_ne_bytes());
        push[4..8].copy_from_slice(&n.to_ne_bytes());
        push[8..12].copy_from_slice(&k.to_ne_bytes());
        push[12..16].copy_from_slice(&a_row_stride.to_ne_bytes());
        push[16..20].copy_from_slice(&a_head_stride.to_ne_bytes());
        push[20..24].copy_from_slice(&c_row_stride.to_ne_bytes());
        push[24..28].copy_from_slice(&c_head_stride.to_ne_bytes());
        let tiles_m = m.div_ceil(bm);
        let tiles_n = n.div_ceil(64);
        let groups_x = tiles_m * tiles_n;
        self.tag_gemm(
            crate::work::Family::Matrix,
            (m as usize) * (n_head as usize),
            k as usize,
            n as usize,
        );
        self.math(om::F32_LINEAR);
        self.dispatch3(
            kern,
            &[Self::vkb(a), Self::vkb(w), Self::vkb(c)],
            1,
            &push,
            groups_x,
            1,
            n_head,
        );
    }

    /// Rotary query tail for three-step MLA (`mla_q_rope.comp`): rotates `q_pe` from `q[rows,
    /// n_head, q_head_dim]` (offset `qk_nope_dim`) and writes it into the rotary tail of
    /// `q_abs[rows, n_head, kv_lora_rank + qk_rope_dim]` (offset `kv_lora_rank`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn mla_q_rope(
        &self,
        q: &dyn Buffer,
        q_abs: &dyn Buffer,
        rows: u32,
        n_head: u32,
        q_head_dim: u32,
        kv_lora_rank: u32,
        qk_nope_dim: u32,
        qk_rope_dim: u32,
        pos: u32,
        freqs: Option<&dyn Buffer>,
        freq_factors: Option<&dyn Buffer>,
    ) {
        if qk_rope_dim == 0 {
            return;
        }
        assert!(
            qk_rope_dim.is_multiple_of(2),
            "mla_q_rope: qk_rope_dim ({qk_rope_dim}) must be even"
        );
        let mut push = [0u8; 28];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&n_head.to_ne_bytes());
        push[8..12].copy_from_slice(&q_head_dim.to_ne_bytes());
        push[12..16].copy_from_slice(&kv_lora_rank.to_ne_bytes());
        push[16..20].copy_from_slice(&qk_nope_dim.to_ne_bytes());
        push[20..24].copy_from_slice(&qk_rope_dim.to_ne_bytes());
        push[24..28].copy_from_slice(&pos.to_ne_bytes());
        let mut bufs = vec![Self::vkb(q)];
        let rope = match (freqs, freq_factors) {
            (None, _) => crate::kernels::MlaRope::NoRope,
            (Some(rf), Some(ff)) => {
                bufs.push(Self::vkb(rf));
                bufs.push(Self::vkb(ff));
                crate::kernels::MlaRope::FreqFactors
            }
            (Some(rf), None) => {
                bufs.push(Self::vkb(rf));
                crate::kernels::MlaRope::Plain
            }
        };
        bufs.push(Self::vkb(q_abs));
        let (name, spv) = crate::kernels::mla_q_rope_kernel(rope);
        let k = self.be.kernel(name, spv, bufs.len(), 28);
        let total = rows * n_head * (qk_rope_dim / 2);
        self.neutral();
        self.dispatch_wide(k, &bufs, 1, &push, total.div_ceil(64));
    }

    /// Absorbed-query MLA core (`mla.comp` built with `-DABSORBED`): reads a pre-absorbed,
    /// pre-roped query `[rows, n_head, kv_lora_rank + qk_rope_dim]` and writes the latent
    /// attention output `[rows, n_head, kv_lora_rank]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn mla_absorbed(
        &self,
        q_abs: &dyn Buffer,
        k_cache: &dyn Buffer,
        lat_out: &dyn Buffer,
        rows: u32,
        kv_len: u32,
        n_head: u32,
        kv_lora_rank: u32,
        qk_rope_dim: u32,
        scale: f32,
        pos: u32,
        mask_type: u32,
        window: u32,
        cache_cap_rows: u32,
        canvas_lo: u32,
        key_bias: Option<&dyn Buffer>,
        sinks: Option<&dyn Buffer>,
    ) {
        let key_len = (kv_lora_rank + qk_rope_dim) as usize;
        assert_shared_limit("mla_absorbed", "key_len", key_len, MLA_MAX_KEY_LEN);
        let lora = kv_lora_rank as usize;
        assert_shared_limit("mla_absorbed", "kv_lora_rank", lora, MLA_MAX_KV_LORA_RANK);
        assert!(
            kv_lora_rank.is_multiple_of(2) && qk_rope_dim.is_multiple_of(2),
            "mla_absorbed: kv_lora_rank={kv_lora_rank} and qk_rope_dim={qk_rope_dim} must both be even"
        );
        let mut push = [0u8; 60];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&kv_len.to_ne_bytes());
        push[8..12].copy_from_slice(&n_head.to_ne_bytes());
        push[12..16].copy_from_slice(&(key_len as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&kv_lora_rank.to_ne_bytes());
        push[20..24].copy_from_slice(&0u32.to_ne_bytes());
        push[24..28].copy_from_slice(&qk_rope_dim.to_ne_bytes());
        push[28..32].copy_from_slice(&kv_lora_rank.to_ne_bytes());
        push[32..36].copy_from_slice(&scale.to_ne_bytes());
        push[36..40].copy_from_slice(&pos.to_ne_bytes());
        push[40..44].copy_from_slice(&mask_type.to_ne_bytes());
        push[44..48].copy_from_slice(&window.to_ne_bytes());
        push[48..52].copy_from_slice(&0.0f32.to_ne_bytes());
        push[52..56].copy_from_slice(&cache_cap_rows.to_ne_bytes());
        push[56..60].copy_from_slice(&canvas_lo.to_ne_bytes());
        let mut bufs = vec![Self::vkb(q_abs), Self::vkb(k_cache)];
        bufs.extend(key_bias.map(Self::vkb));
        bufs.extend(sinks.map(Self::vkb));
        bufs.push(Self::vkb(lat_out));
        let sg = crate::kernels::mla_sg_tier(self.be.tuning(), self.be.caps());
        let (name, spv) =
            crate::kernels::mla_absorbed_kernel(sg, key_bias.is_some(), sinks.is_some());
        let k = if sg {
            self.be.kernel_params(
                name,
                spv,
                bufs.len(),
                60,
                self.wg128_params(self.be.tuning().mla_sg_width),
            )
        } else {
            self.be.kernel(name, spv, bufs.len(), 60)
        };
        self.math(om::ATTN_F32_Q);
        let work = crate::work::MlaWork {
            rows,
            n_head,
            kv_len,
            pos,
            mask_type,
            window,
            canvas_lo,
            kv_lora_rank,
            qk_nope_dim: 0,
            qk_rope_dim,
            v_head_dim: 0,
        };
        self.work_next(
            crate::work::Family::Latent,
            work.flops(),
            crate::work::Split::WideGrid,
        );
        let split = Self::split_point_x();
        let (x, y) = if rows.max(n_head) <= split {
            (n_head, rows)
        } else {
            Self::wide_grid(rows * n_head, split)
        };
        self.dispatch3(k, &bufs, 1, &push, x, y, 1);
    }

    /// 576/512 cooperative-matrix flash core for absorbed MLA (`attn_flash_own_bm16_hd576_512` +
    /// `attn_flash_combine`): `q_f16` is `[mpad, n_head, 576]` f16, `k_cache` and `v_cache` are
    /// `[cache_cap_rows, 576]` f16 (MQA: `n_head` query heads over 1 KV head, reading values from
    /// the first 512 columns at row stride 576), and `lat_out` is `[mpad, n_head, 512]` f32.
    /// When `n_splits == 1`, normalizes directly into `lat_out` and ignores `po`; when
    /// `n_splits > 1`, emits partials into `(po, pm, pl)` and merges via `attn_flash_combine`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn mla_flash_576_512(
        &self,
        q_f16: &dyn Buffer,
        k_cache: &dyn Buffer,
        v_cache: &dyn Buffer,
        lat_out: &dyn Buffer,
        po: Option<&dyn Buffer>,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        rows: u32,
        kv_len: u32,
        n_head: u32,
        pos_offset: u32,
        scale: f32,
        n_splits: u32,
    ) {
        let mpad = rows.div_ceil(MLA_FLASH_BM) * MLA_FLASH_BM;
        let use_cm2 =
            po.is_some() && crate::kernels::flash_coopmat2_ok(self.be.caps(), self.be.tuning());
        let tile_wg = if use_cm2 {
            mpad.div_ceil(32) * n_head
        } else {
            (mpad / MLA_FLASH_BM) * n_head
        };
        let ksplit = kv_len.div_ceil(n_splits).div_ceil(64) * 64;
        let kv_pad_bytes = kv_len.div_ceil(64) as usize * 64 * (MLA_FLASH_HD_K as usize) * 2;
        debug_assert!(
            k_cache.len_bytes() >= kv_pad_bytes,
            "mla_flash_576_512: k_cache ({} B) must cover 64-row-padded read ({kv_pad_bytes} B)",
            k_cache.len_bytes(),
        );
        debug_assert!(
            q_f16.len_bytes() >= mpad as usize * n_head as usize * MLA_FLASH_HD_K as usize * 2,
            "mla_flash_576_512: q_f16 buffer too small",
        );
        debug_assert!(
            lat_out.len_bytes() >= mpad as usize * n_head as usize * MLA_FLASH_HD_V as usize * 4,
            "mla_flash_576_512: lat_out buffer too small",
        );
        let direct_out = n_splits == 1 && !use_cm2;
        let out_buf = if direct_out {
            lat_out
        } else {
            let po = po.expect("mla_flash_576_512: n_splits > 1 or cm2 requires po scratch");
            debug_assert!(
                po.len_bytes()
                    >= n_splits as usize
                        * mpad as usize
                        * n_head as usize
                        * MLA_FLASH_HD_V as usize
                        * 4
                    && pm.len_bytes() >= n_splits as usize * mpad as usize * n_head as usize * 4
                    && pl.len_bytes() >= n_splits as usize * mpad as usize * n_head as usize * 4,
                "mla_flash_576_512: partials scratch too small for {n_splits} splits",
            );
            po
        };
        let (pname, pspv) = if use_cm2 {
            crate::kernels::attn_flash_cm2_hd576_512_spv()
        } else {
            crate::kernels::attn_flash_own_hd576_512_spv()
        };
        let kp = self.be.kernel_sg(pname, pspv, 6, 36, 32);
        let mut pp = [0u8; 36];
        pp[0..4].copy_from_slice(&mpad.to_ne_bytes());
        pp[4..8].copy_from_slice(&kv_len.to_ne_bytes());
        pp[8..12].copy_from_slice(&n_head.to_ne_bytes());
        pp[12..16].copy_from_slice(&1u32.to_ne_bytes()); // nkv = 1 (MQA over latent cache)
        pp[16..20].copy_from_slice(&MLA_FLASH_HD_V.to_ne_bytes());
        pp[20..24].copy_from_slice(&pos_offset.to_ne_bytes());
        pp[24..28].copy_from_slice(&n_splits.to_ne_bytes());
        pp[28..32].copy_from_slice(&ksplit.to_ne_bytes());
        pp[32..36].copy_from_slice(&scale.to_ne_bytes());
        self.math(om::ATTN_FLASH);
        self.dispatch3(
            kp,
            &[
                Self::vkb(q_f16),
                Self::vkb(k_cache),
                Self::vkb(v_cache),
                Self::vkb(out_buf),
                Self::vkb(pm),
                Self::vkb(pl),
            ],
            3,
            &pp,
            tile_wg,
            n_splits,
            1,
        );
        if !direct_out {
            self.attn_flash_combine(
                [out_buf, pm, pl],
                None,
                lat_out,
                [mpad, n_head, MLA_FLASH_HD_V, n_splits],
            );
        }
    }

    /// Head-folded 576/512 cooperative-matrix flash core for low-row / decode absorbed MLA
    /// (`attn_flash_own_bm16_hd576_512_hfold` + `attn_flash_combine`): packs `BM = 16`
    /// consecutive query heads of one token into each tile over the shared latent KV head (`nkv =
    /// 1`), reading unpadded `[rows, n_head, 576]` f16 queries and writing unpadded `[rows,
    /// n_head, 512]` f32 outputs.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn mla_flash_576_512_hfold(
        &self,
        q_f16: &dyn Buffer,
        k_cache: &dyn Buffer,
        v_cache: &dyn Buffer,
        lat_out: &dyn Buffer,
        po: Option<&dyn Buffer>,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        rows: u32,
        kv_len: u32,
        n_head: u32,
        pos_offset: u32,
        scale: f32,
        n_splits: u32,
    ) {
        let tile_wg = rows * n_head.div_ceil(MLA_FLASH_BM);
        let ksplit = kv_len.div_ceil(n_splits).div_ceil(64) * 64;
        let kv_pad_bytes = kv_len.div_ceil(64) as usize * 64 * (MLA_FLASH_HD_K as usize) * 2;
        debug_assert!(
            k_cache.len_bytes() >= kv_pad_bytes,
            "mla_flash_576_512_hfold: k_cache ({} B) must cover 64-row-padded read ({kv_pad_bytes} B)",
            k_cache.len_bytes(),
        );
        debug_assert!(
            q_f16.len_bytes() >= rows as usize * n_head as usize * MLA_FLASH_HD_K as usize * 2,
            "mla_flash_576_512_hfold: q_f16 buffer too small",
        );
        debug_assert!(
            lat_out.len_bytes() >= rows as usize * n_head as usize * MLA_FLASH_HD_V as usize * 4,
            "mla_flash_576_512_hfold: lat_out buffer too small",
        );
        let out_buf = if n_splits == 1 {
            lat_out
        } else {
            let po = po.expect("mla_flash_576_512_hfold: n_splits > 1 requires po scratch");
            debug_assert!(
                po.len_bytes()
                    >= n_splits as usize
                        * rows as usize
                        * n_head as usize
                        * MLA_FLASH_HD_V as usize
                        * 4
                    && pm.len_bytes() >= n_splits as usize * rows as usize * n_head as usize * 4
                    && pl.len_bytes() >= n_splits as usize * rows as usize * n_head as usize * 4,
                "mla_flash_576_512_hfold: partials scratch too small for {n_splits} splits",
            );
            po
        };
        let (pname, pspv) = crate::kernels::attn_flash_own_hd576_512_hfold_spv();
        let kp = self.be.kernel_sg(pname, pspv, 6, 36, 32);
        let mut pp = [0u8; 36];
        pp[0..4].copy_from_slice(&rows.to_ne_bytes());
        pp[4..8].copy_from_slice(&kv_len.to_ne_bytes());
        pp[8..12].copy_from_slice(&n_head.to_ne_bytes());
        pp[12..16].copy_from_slice(&1u32.to_ne_bytes());
        pp[16..20].copy_from_slice(&MLA_FLASH_HD_V.to_ne_bytes());
        pp[20..24].copy_from_slice(&pos_offset.to_ne_bytes());
        pp[24..28].copy_from_slice(&n_splits.to_ne_bytes());
        pp[28..32].copy_from_slice(&ksplit.to_ne_bytes());
        pp[32..36].copy_from_slice(&scale.to_ne_bytes());
        self.math(om::ATTN_FLASH);
        self.dispatch3(
            kp,
            &[
                Self::vkb(q_f16),
                Self::vkb(k_cache),
                Self::vkb(v_cache),
                Self::vkb(out_buf),
                Self::vkb(pm),
                Self::vkb(pl),
            ],
            3,
            &pp,
            tile_wg,
            n_splits,
            1,
        );
        if n_splits > 1 {
            self.attn_flash_combine(
                [out_buf, pm, pl],
                None,
                lat_out,
                [rows, n_head, MLA_FLASH_HD_V, n_splits],
            );
        }
    }

    /// Non-coopmat 576/512 shared-memory flash core for absorbed MLA (`attn_nc_fa_hd576_512*`):
    /// `q_f16` is unpadded `[rows, n_head, 576]` f16, `k_cache` and `v_cache` are `[cache_cap_rows,
    /// 576]` f16 (MQA: `nkv = 1`, values read from the first 512 columns at row stride 576), and
    /// `lat_out` is unpadded `[rows, n_head, 512]` f32. No subgroup ops or cooperative matrices.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn mla_nc_fa_576_512(
        &self,
        q_f16: &dyn Buffer,
        k_cache: &dyn Buffer,
        v_cache: &dyn Buffer,
        lat_out: &dyn Buffer,
        rows: u32,
        kv_len: u32,
        n_head: u32,
        pos_offset: u32,
        window: u32,
        scale: f32,
        cache_cap_rows: u32,
        sinks: Option<&dyn Buffer>,
    ) {
        let gqa = if sinks.is_some() {
            1
        } else {
            crate::kernels::attn_gqa_heads(self.tuning().attn_nc_fa_gqa_heads, n_head as usize, 1)
        };
        let (name, spv, bm) = crate::kernels::attn_nc_fa_hd576_512_spv(gqa, sinks.is_some());
        let n_bufs = if sinks.is_some() { 5 } else { 4 };
        let k = self.be.kernel(name, spv, n_bufs, 36);
        let cap_elems = cache_cap_rows * MLA_FLASH_HD_K;
        let mut p = [0u8; 36];
        p[0..4].copy_from_slice(&rows.to_ne_bytes());
        p[4..8].copy_from_slice(&kv_len.to_ne_bytes());
        p[8..12].copy_from_slice(&n_head.to_ne_bytes());
        p[12..16].copy_from_slice(&1u32.to_ne_bytes());
        p[16..20].copy_from_slice(&MLA_FLASH_HD_V.to_ne_bytes());
        p[20..24].copy_from_slice(&pos_offset.to_ne_bytes());
        p[24..28].copy_from_slice(&window.to_ne_bytes());
        p[28..32].copy_from_slice(&scale.to_ne_bytes());
        p[32..36].copy_from_slice(&cap_elems.to_ne_bytes());
        let groups = (rows as usize).div_ceil(bm / gqa) * (n_head as usize / gqa);
        if rows > 1 {
            self.work_next(
                crate::work::Family::FloatTile,
                4 * u64::from(rows)
                    * u64::from(kv_len)
                    * u64::from(MLA_FLASH_HD_K)
                    * u64::from(n_head),
                crate::work::Split::Flat,
            );
        }
        if let Some(sk) = sinks {
            self.math(om::ATTN_F32);
            self.dispatch(
                k,
                &[
                    Self::vkb(q_f16),
                    Self::vkb(k_cache),
                    Self::vkb(v_cache),
                    Self::vkb(sk),
                    Self::vkb(lat_out),
                ],
                1,
                &p,
                groups as u32,
            );
        } else {
            self.math(om::ATTN_F32);
            self.dispatch(
                k,
                &[
                    Self::vkb(q_f16),
                    Self::vkb(k_cache),
                    Self::vkb(v_cache),
                    Self::vkb(lat_out),
                ],
                1,
                &p,
                groups as u32,
            );
        }
    }

    /// Expand `Op::LightningIndexer`'s `[rows, top_k]` key (or block) indices into the additive
    /// `[rows, kv_len]` f32 score mask `Op::Mla` / `Op::Attention` adds (`topk_mask.comp`,
    /// `Op::TopkMask`): one workgroup per query row, `-inf` fill then a coalesced scatter of `0.0`
    /// (with block-to-token expansion and optional incomplete-tail unmasking when `block_ratio > 1`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn topk_mask(
        &self,
        idx: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        kv_len: u32,
        top_k: u32,
        block_ratio: u32,
        pos: u32,
        select_tail: bool,
    ) {
        let k = self
            .be
            .kernel("topk_mask", crate::kernels::topk_mask_spv(), 2, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&kv_len.to_ne_bytes());
        push[8..12].copy_from_slice(&top_k.to_ne_bytes());
        push[12..16].copy_from_slice(&block_ratio.to_ne_bytes());
        push[16..20].copy_from_slice(&pos.to_ne_bytes());
        push[20..24].copy_from_slice(&u32::from(select_tail).to_ne_bytes());
        self.neutral();
        self.dispatch_wide(k, &[Self::vkb(idx), Self::vkb(dst)], 1, &push, rows);
    }

    /// DeepSeek V3.2 lightning indexer (`lightning_indexer.comp`, `Op::LightningIndexer`): scores
    /// every cached key against the row's indexer heads and writes the top-`top_k` key indices.
    /// One workgroup per query row — the dispatch below is `rows` groups, and each group's 256
    /// lanes split the KEY axis.
    ///
    /// `scores` is caller-provided scratch of at least `rows * kv_len` f32s; the kernel fills it
    /// (phase 1) and reads it back (phase 2), so it must not alias anything else live. It is
    /// counted as a written binding alongside `dst` so the hazard tracker barriers it.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn lightning_indexer(
        &self,
        q: &dyn Buffer,
        k_cache: &dyn Buffer,
        w: &dyn Buffer,
        scores: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        kv_len: u32,
        n_head: u32,
        head_dim: u32,
        top_k: u32,
        scale: f32,
        pos: u32,
        block_ratio: u32,
    ) {
        let k = self.be.kernel_params(
            "lightning_indexer",
            crate::kernels::lightning_indexer_spv(),
            5,
            32,
            self.wg256_params(),
        );
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&kv_len.to_ne_bytes());
        push[8..12].copy_from_slice(&n_head.to_ne_bytes());
        push[12..16].copy_from_slice(&head_dim.to_ne_bytes());
        push[16..20].copy_from_slice(&top_k.to_ne_bytes());
        push[20..24].copy_from_slice(&scale.to_ne_bytes());
        push[24..28].copy_from_slice(&pos.to_ne_bytes());
        push[28..32].copy_from_slice(&block_ratio.to_ne_bytes());
        self.math(om::ATTN_F32_Q);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(q),
                Self::vkb(k_cache),
                Self::vkb(w),
                Self::vkb(scores),
                Self::vkb(dst),
            ],
            2, // scores + dst are both written
            &push,
            rows,
        );
    }

    /// Record-once decode-replay twin of [`Self::lightning_indexer`] (`lightning_indexer_dyn`):
    /// reads `pos` and `kv_len` from `params`, with `cap_rows` in the `kv_len` push slot.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn lightning_indexer_dyn(
        &self,
        q: &dyn Buffer,
        k_cache: &dyn Buffer,
        w: &dyn Buffer,
        params: &dyn Buffer,
        scores: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        cap_rows: u32,
        n_head: u32,
        head_dim: u32,
        top_k: u32,
        scale: f32,
        block_ratio: u32,
    ) {
        let k = self.be.kernel_params(
            "lightning_indexer_dyn",
            crate::kernels::lightning_indexer_dyn_spv(),
            6,
            32,
            self.wg256_params(),
        );
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&cap_rows.to_ne_bytes());
        push[8..12].copy_from_slice(&n_head.to_ne_bytes());
        push[12..16].copy_from_slice(&head_dim.to_ne_bytes());
        push[16..20].copy_from_slice(&top_k.to_ne_bytes());
        push[20..24].copy_from_slice(&scale.to_ne_bytes());
        push[28..32].copy_from_slice(&block_ratio.to_ne_bytes());
        self.math(om::ATTN_F32_Q);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(q),
                Self::vkb(k_cache),
                Self::vkb(w),
                Self::vkb(params),
                Self::vkb(scores),
                Self::vkb(dst),
            ],
            2,
            &push,
            rows,
        );
    }

    /// DeepSeek V4 compressor source gather (`gather_rows.comp`, `Op::GatherRows`): f32 rows by
    /// i32 index, `n` columns from `src_col`, into the grouped destination rows the op's doc
    /// defines. One thread per output element. `n_src` is the source's logical row count; an index
    /// at or past it, or a negative one, writes `fill`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn gather_rows(
        &self,
        src: &dyn Buffer,
        idx: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        idx_off: u32,
        src_stride: u32,
        src_col: u32,
        n: u32,
        group: u32,
        dst_group_stride: u32,
        dst_row_off: u32,
        n_src: u32,
        fill: f32,
    ) {
        self.gather_rows_marking(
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
            n_src,
            fill,
            None,
        );
    }

    /// [`Self::gather_rows`] copying bytes that are already rounded as `rounds` (the batched MoE's
    /// quantized-row gather): the dispatch declares the rounding the quantizer that wrote `src`
    /// did, so the precision log traces the destination buffer to it, exactly as it did to the
    /// fused `quant_q8_gather`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, plus the rounding declared"
    )]
    pub fn gather_rows_rounded(
        &self,
        src: &dyn Buffer,
        idx: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        idx_off: u32,
        src_stride: u32,
        src_col: u32,
        n: u32,
        group: u32,
        dst_group_stride: u32,
        dst_row_off: u32,
        n_src: u32,
        fill: f32,
        rounds: infr_core::precision::Rounds,
    ) {
        self.gather_rows_marking(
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
            n_src,
            fill,
            Some(rounds),
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, plus the optional rounding declared"
    )]
    fn gather_rows_marking(
        &self,
        src: &dyn Buffer,
        idx: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        idx_off: u32,
        src_stride: u32,
        src_col: u32,
        n: u32,
        group: u32,
        dst_group_stride: u32,
        dst_row_off: u32,
        n_src: u32,
        fill: f32,
        rounds: Option<infr_core::precision::Rounds>,
    ) {
        let total = rows * n;
        let k = self
            .be
            .kernel("gather_rows", crate::kernels::gather_rows_spv(), 3, 40);
        let mut push = [0u8; 40];
        for (i, v) in [
            rows,
            idx_off,
            src_stride,
            src_col,
            n,
            group,
            dst_group_stride,
            dst_row_off,
            n_src,
            fill.to_bits(),
        ]
        .into_iter()
        .enumerate()
        {
            push[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
        }
        match rounds {
            Some(r) => self.rounds(r),
            None => self.neutral(),
        }
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(idx), Self::vkb(dst)],
            1,
            &push,
            total.div_ceil(64),
        );
    }

    /// DeepSeek V4 compressor pooling (`compress_pool.comp`, `Op::CompressPool`): per channel,
    /// softmax `scores` over the `window` axis and average `values` under it. One thread per
    /// output element (`blocks * n_embd`), each walking its own window.
    pub fn compress_pool(
        &self,
        values: &dyn Buffer,
        scores: &dyn Buffer,
        dst: &dyn Buffer,
        blocks: u32,
        window: u32,
        n_embd: u32,
    ) {
        let total = blocks * n_embd;
        let k = self
            .be
            .kernel("compress_pool", crate::kernels::compress_pool_spv(), 3, 12);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&window.to_ne_bytes());
        push[4..8].copy_from_slice(&n_embd.to_ne_bytes());
        push[8..12].copy_from_slice(&total.to_ne_bytes());
        // `dispatch_wide`, not `dispatch`: one thread per output element puts `blocks*n_embd`
        // over `MAX_GROUP_COUNT_X` on a real V4 context (a CSA layer's block count is
        // `ceil(n_ctx/4)`), and the shader recovers the flat index across the 2-D split.
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(values), Self::vkb(scores), Self::vkb(dst)],
            1,
            &push,
            total.div_ceil(64),
        );
    }
}
