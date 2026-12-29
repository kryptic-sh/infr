//! The fused DeepSeek dispatches: the MLA key-row fold, the indexer key/query folds and the fused
//! lightning-indexer top-k mask.

use super::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// Fused MLA key row (`mla_kv_norm_rope_write.comp`): RMSNorm the first `kv_lora` columns,
    /// NORM-RoPE the last `qk_rope`, and write the f16 cache row directly.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn mla_kv_norm_rope_write(
        &self,
        src: &dyn Buffer,
        w: &dyn Buffer,
        rf: &dyn Buffer,
        ff: Option<&dyn Buffer>,
        cache: &dyn Buffer,
        rows: usize,
        key_len: usize,
        kv_lora: usize,
        qk_rope: usize,
        cache_pos: usize,
        rope_pos: usize,
        eps: f32,
    ) {
        let mut push = [0u8; 28];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(key_len as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(kv_lora as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(qk_rope as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(cache_pos as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(rope_pos as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&eps.to_ne_bytes());
        match ff {
            Some(ff) => {
                let k = self.be.kernel_params(
                    "mla_kv_norm_rope_write_ff",
                    crate::kernels::mla_kv_norm_rope_write_ff_spv(),
                    5,
                    28,
                    self.wg256_params(),
                );
                self.rounds(om::kv_store(false, infr_core::DType::F16));
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(src),
                        Self::vkb(w),
                        Self::vkb(rf),
                        Self::vkb(ff),
                        Self::vkb(cache),
                    ],
                    1,
                    &push,
                    rows as u32,
                );
            }
            None => {
                let k = self.be.kernel_params(
                    "mla_kv_norm_rope_write",
                    crate::kernels::mla_kv_norm_rope_write_spv(),
                    4,
                    28,
                    self.wg256_params(),
                );
                self.rounds(om::kv_store(false, infr_core::DType::F16));
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(src),
                        Self::vkb(w),
                        Self::vkb(rf),
                        Self::vkb(cache),
                    ],
                    1,
                    &push,
                    rows as u32,
                );
            }
        }
    }

    /// Fused indexer key row (`indexer_kv_write.comp`): mean-centred LayerNorm with bias, NEOX
    /// rope over the first `rope_dim` columns, and the f16 cache row write.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn indexer_kv_write(
        &self,
        src: &dyn Buffer,
        w: &dyn Buffer,
        b: &dyn Buffer,
        rf: &dyn Buffer,
        ff: Option<&dyn Buffer>,
        cache: &dyn Buffer,
        rows: usize,
        head_dim: usize,
        rope_dim: usize,
        cache_pos: usize,
        rope_pos: usize,
        eps: f32,
    ) {
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(head_dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(cache_pos as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(rope_pos as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&eps.to_ne_bytes());
        match ff {
            Some(ff) => {
                let k = self.be.kernel_params(
                    "indexer_kv_write_ff",
                    crate::kernels::indexer_kv_write_ff_spv(),
                    6,
                    24,
                    self.wg256_params(),
                );
                self.rounds(om::kv_store(false, infr_core::DType::F16));
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(src),
                        Self::vkb(w),
                        Self::vkb(b),
                        Self::vkb(rf),
                        Self::vkb(ff),
                        Self::vkb(cache),
                    ],
                    1,
                    &push,
                    rows as u32,
                );
            }
            None => {
                let k = self.be.kernel_params(
                    "indexer_kv_write",
                    crate::kernels::indexer_kv_write_spv(),
                    5,
                    24,
                    self.wg256_params(),
                );
                self.rounds(om::kv_store(false, infr_core::DType::F16));
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(src),
                        Self::vkb(w),
                        Self::vkb(b),
                        Self::vkb(rf),
                        Self::vkb(cache),
                    ],
                    1,
                    &push,
                    rows as u32,
                );
            }
        }
    }

    /// In-place NEOX RoPE + broadcast gain (`rope_gain.comp`): the indexer query fold.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn rope_gain(
        &self,
        x: &dyn Buffer,
        rf: &dyn Buffer,
        ff: Option<&dyn Buffer>,
        vec_buf: &dyn Buffer,
        dst: &dyn Buffer,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        pos_offset: usize,
    ) {
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(t as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n_heads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        push[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        match ff {
            Some(ff) => {
                let k = self
                    .be
                    .kernel("rope_gain_ff", crate::kernels::rope_gain_ff_spv(), 5, 24);
                self.neutral();
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(rf),
                        Self::vkb(ff),
                        Self::vkb(vec_buf),
                        Self::vkb(dst),
                    ],
                    1,
                    &push,
                    (t * n_heads) as u32,
                );
            }
            None => {
                let k = self
                    .be
                    .kernel("rope_gain", crate::kernels::rope_gain_spv(), 4, 24);
                self.neutral();
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(rf),
                        Self::vkb(vec_buf),
                        Self::vkb(dst),
                    ],
                    1,
                    &push,
                    (t * n_heads) as u32,
                );
            }
        }
    }

    /// Fused `LightningIndexer → TopkMask` (`lightning_indexer.comp`, `-DTOPK_MASK`): writes
    /// the top-k indices AND their additive `-inf`/`0` score mask (supporting both
    /// `mask_block_ratio == 1` and block-sparse `mask_block_ratio > 1` with optional
    /// `mask_select_tail`) in one dispatch.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn lightning_indexer_mask(
        &self,
        q: &dyn Buffer,
        k_cache: &dyn Buffer,
        w: &dyn Buffer,
        scores: &dyn Buffer,
        dst: &dyn Buffer,
        mask: &dyn Buffer,
        rows: u32,
        kv_len: u32,
        n_head: u32,
        head_dim: u32,
        top_k: u32,
        scale: f32,
        pos: u32,
        block_ratio: u32,
        mask_kv_len: u32,
        mask_block_ratio: u32,
        mask_pos: u32,
        mask_select_tail: bool,
    ) {
        let k = self.be.kernel_params(
            "lightning_indexer_mask",
            crate::kernels::lightning_indexer_mask_spv(),
            6,
            48,
            self.wg256_params(),
        );
        let mut push = [0u8; 48];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&kv_len.to_ne_bytes());
        push[8..12].copy_from_slice(&n_head.to_ne_bytes());
        push[12..16].copy_from_slice(&head_dim.to_ne_bytes());
        push[16..20].copy_from_slice(&top_k.to_ne_bytes());
        push[20..24].copy_from_slice(&scale.to_ne_bytes());
        push[24..28].copy_from_slice(&pos.to_ne_bytes());
        push[28..32].copy_from_slice(&block_ratio.to_ne_bytes());
        push[32..36].copy_from_slice(&mask_kv_len.to_ne_bytes());
        push[36..40].copy_from_slice(&mask_block_ratio.to_ne_bytes());
        push[40..44].copy_from_slice(&mask_pos.to_ne_bytes());
        push[44..48].copy_from_slice(&u32::from(mask_select_tail).to_ne_bytes());
        self.math(om::ATTN_F32_Q);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(q),
                Self::vkb(k_cache),
                Self::vkb(w),
                Self::vkb(scores),
                Self::vkb(dst),
                Self::vkb(mask),
            ],
            3,
            &push,
            rows,
        );
    }

    /// Two-stage candidate lightning indexer — consumer mode (`lightning_indexer.comp`,
    /// `-DCAND_SRC`, `Op::LightningIndexerCand` with `cand_src: Some`): scores only keys whose
    /// block is listed in `cand_src` (leaving disallowed eligible keys at `-inf`) and selects
    /// the top-`top_k` keys into `dst`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn lightning_indexer_cand_src(
        &self,
        q: &dyn Buffer,
        k_cache: &dyn Buffer,
        w: &dyn Buffer,
        cand_src: &dyn Buffer,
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
        cand_block_size: u32,
        cand_top_k: u32,
    ) {
        let k = self.be.kernel_params(
            "lightning_indexer_cand_src",
            crate::kernels::lightning_indexer_cand_src_spv(),
            6,
            40,
            self.wg256_params(),
        );
        let mut push = [0u8; 40];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&kv_len.to_ne_bytes());
        push[8..12].copy_from_slice(&n_head.to_ne_bytes());
        push[12..16].copy_from_slice(&head_dim.to_ne_bytes());
        push[16..20].copy_from_slice(&top_k.to_ne_bytes());
        push[20..24].copy_from_slice(&scale.to_ne_bytes());
        push[24..28].copy_from_slice(&pos.to_ne_bytes());
        push[28..32].copy_from_slice(&block_ratio.to_ne_bytes());
        push[32..36].copy_from_slice(&cand_block_size.to_ne_bytes());
        push[36..40].copy_from_slice(&cand_top_k.to_ne_bytes());
        self.math(om::ATTN_F32_Q);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(q),
                Self::vkb(k_cache),
                Self::vkb(w),
                Self::vkb(cand_src),
                Self::vkb(scores),
                Self::vkb(dst),
            ],
            2, // scores + dst are written
            &push,
            rows,
        );
    }

    /// Two-stage candidate lightning indexer — source mode (`lightning_indexer.comp`,
    /// `-DCAND_DST`, `Op::LightningIndexerCand` with `cand_dst: Some`): scores all eligible keys,
    /// selects top-`top_k` keys into `dst`, subgroup-pools per-block maxes into `bmax` (pinning
    /// the newest visible block with `+1e30`), and selects top-`cand_top_k` blocks into
    /// `cand_dst`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn lightning_indexer_cand_dst(
        &self,
        q: &dyn Buffer,
        k_cache: &dyn Buffer,
        w: &dyn Buffer,
        scores: &dyn Buffer,
        bmax: &dyn Buffer,
        dst: &dyn Buffer,
        cand_dst: &dyn Buffer,
        rows: u32,
        kv_len: u32,
        n_head: u32,
        head_dim: u32,
        top_k: u32,
        scale: f32,
        pos: u32,
        block_ratio: u32,
        cand_block_size: u32,
        cand_top_k: u32,
    ) {
        let k = self.be.kernel_params(
            "lightning_indexer_cand_dst",
            crate::kernels::lightning_indexer_cand_dst_spv(),
            7,
            40,
            self.wg256_params(),
        );
        let mut push = [0u8; 40];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&kv_len.to_ne_bytes());
        push[8..12].copy_from_slice(&n_head.to_ne_bytes());
        push[12..16].copy_from_slice(&head_dim.to_ne_bytes());
        push[16..20].copy_from_slice(&top_k.to_ne_bytes());
        push[20..24].copy_from_slice(&scale.to_ne_bytes());
        push[24..28].copy_from_slice(&pos.to_ne_bytes());
        push[28..32].copy_from_slice(&block_ratio.to_ne_bytes());
        push[32..36].copy_from_slice(&cand_block_size.to_ne_bytes());
        push[36..40].copy_from_slice(&cand_top_k.to_ne_bytes());
        self.math(om::ATTN_F32_Q);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(q),
                Self::vkb(k_cache),
                Self::vkb(w),
                Self::vkb(scores),
                Self::vkb(bmax),
                Self::vkb(dst),
                Self::vkb(cand_dst),
            ],
            4, // scores + bmax + dst + cand_dst are written
            &push,
            rows,
        );
    }

    /// Record-once decode-replay twin of [`Self::lightning_indexer_mask`]
    /// (`lightning_indexer_mask_dyn`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn lightning_indexer_mask_dyn(
        &self,
        q: &dyn Buffer,
        k_cache: &dyn Buffer,
        w: &dyn Buffer,
        params: &dyn Buffer,
        scores: &dyn Buffer,
        dst: &dyn Buffer,
        mask: &dyn Buffer,
        rows: u32,
        cap_rows: u32,
        n_head: u32,
        head_dim: u32,
        top_k: u32,
        scale: f32,
        block_ratio: u32,
        mask_kv_len: u32,
        mask_block_ratio: u32,
        mask_select_tail: bool,
    ) {
        let k = self.be.kernel_params(
            "lightning_indexer_mask_dyn",
            crate::kernels::lightning_indexer_mask_dyn_spv(),
            7,
            48,
            self.wg256_params(),
        );
        let mut push = [0u8; 48];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&cap_rows.to_ne_bytes());
        push[8..12].copy_from_slice(&n_head.to_ne_bytes());
        push[12..16].copy_from_slice(&head_dim.to_ne_bytes());
        push[16..20].copy_from_slice(&top_k.to_ne_bytes());
        push[20..24].copy_from_slice(&scale.to_ne_bytes());
        push[28..32].copy_from_slice(&block_ratio.to_ne_bytes());
        push[32..36].copy_from_slice(&mask_kv_len.to_ne_bytes());
        push[36..40].copy_from_slice(&mask_block_ratio.to_ne_bytes());
        push[44..48].copy_from_slice(&u32::from(mask_select_tail).to_ne_bytes());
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
                Self::vkb(mask),
            ],
            3,
            &push,
            rows,
        );
    }

    /// Record-once decode-replay twin of [`Self::lightning_indexer_cand_src`]
    /// (`lightning_indexer_cand_src_dyn`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn lightning_indexer_cand_src_dyn(
        &self,
        q: &dyn Buffer,
        k_cache: &dyn Buffer,
        w: &dyn Buffer,
        cand_src: &dyn Buffer,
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
        cand_block_size: u32,
        cand_top_k: u32,
    ) {
        let k = self.be.kernel_params(
            "lightning_indexer_cand_src_dyn",
            crate::kernels::lightning_indexer_cand_src_dyn_spv(),
            7,
            40,
            self.wg256_params(),
        );
        let mut push = [0u8; 40];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&cap_rows.to_ne_bytes());
        push[8..12].copy_from_slice(&n_head.to_ne_bytes());
        push[12..16].copy_from_slice(&head_dim.to_ne_bytes());
        push[16..20].copy_from_slice(&top_k.to_ne_bytes());
        push[20..24].copy_from_slice(&scale.to_ne_bytes());
        push[28..32].copy_from_slice(&block_ratio.to_ne_bytes());
        push[32..36].copy_from_slice(&cand_block_size.to_ne_bytes());
        push[36..40].copy_from_slice(&cand_top_k.to_ne_bytes());
        self.math(om::ATTN_F32_Q);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(q),
                Self::vkb(k_cache),
                Self::vkb(w),
                Self::vkb(cand_src),
                Self::vkb(params),
                Self::vkb(scores),
                Self::vkb(dst),
            ],
            2,
            &push,
            rows,
        );
    }

    /// Record-once decode-replay twin of [`Self::lightning_indexer_cand_dst`]
    /// (`lightning_indexer_cand_dst_dyn`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn lightning_indexer_cand_dst_dyn(
        &self,
        q: &dyn Buffer,
        k_cache: &dyn Buffer,
        w: &dyn Buffer,
        params: &dyn Buffer,
        scores: &dyn Buffer,
        bmax: &dyn Buffer,
        dst: &dyn Buffer,
        cand_dst: &dyn Buffer,
        rows: u32,
        cap_rows: u32,
        n_head: u32,
        head_dim: u32,
        top_k: u32,
        scale: f32,
        block_ratio: u32,
        cand_block_size: u32,
        cand_top_k: u32,
    ) {
        let k = self.be.kernel_params(
            "lightning_indexer_cand_dst_dyn",
            crate::kernels::lightning_indexer_cand_dst_dyn_spv(),
            8,
            40,
            self.wg256_params(),
        );
        let mut push = [0u8; 40];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&cap_rows.to_ne_bytes());
        push[8..12].copy_from_slice(&n_head.to_ne_bytes());
        push[12..16].copy_from_slice(&head_dim.to_ne_bytes());
        push[16..20].copy_from_slice(&top_k.to_ne_bytes());
        push[20..24].copy_from_slice(&scale.to_ne_bytes());
        push[28..32].copy_from_slice(&block_ratio.to_ne_bytes());
        push[32..36].copy_from_slice(&cand_block_size.to_ne_bytes());
        push[36..40].copy_from_slice(&cand_top_k.to_ne_bytes());
        self.math(om::ATTN_F32_Q);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(q),
                Self::vkb(k_cache),
                Self::vkb(w),
                Self::vkb(params),
                Self::vkb(scores),
                Self::vkb(bmax),
                Self::vkb(dst),
                Self::vkb(cand_dst),
            ],
            4,
            &push,
            rows,
        );
    }
}
