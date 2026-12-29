//! MiniMax Sparse Attention (MSA) dispatches (`Op::MsaIndexer` and `Op::MsaAttention`).

use super::checks::{ATTN_KV_MAX_HD, assert_shared_limit};
use super::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// MiniMax M3 sparse attention indexer (`msa_indexer.comp`, `Op::MsaIndexer`): scores
    /// causally visible keys, max-pools per block with local-block forcing, and selects the top
    /// `top_k` block indices into `dst`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn msa_indexer(
        &self,
        q: &dyn Buffer,
        k_cache: &dyn Buffer,
        bmax: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        kv_len: u32,
        n_head: u32,
        head_dim: u32,
        block_size: u32,
        top_k: u32,
        local_blocks: u32,
        pos: u32,
        n_blk: u32,
        q_f16: bool,
    ) {
        assert_shared_limit("msa_indexer", "head_dim", head_dim as usize, ATTN_KV_MAX_HD);
        let (name, spv) = if q_f16 {
            ("msa_indexer_q16", crate::kernels::msa_indexer_q16_spv())
        } else {
            ("msa_indexer", crate::kernels::msa_indexer_spv())
        };
        let k = self.be.kernel_params(name, spv, 4, 36, self.wg256_params());
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&kv_len.to_ne_bytes());
        push[8..12].copy_from_slice(&n_head.to_ne_bytes());
        push[12..16].copy_from_slice(&head_dim.to_ne_bytes());
        push[16..20].copy_from_slice(&block_size.to_ne_bytes());
        push[20..24].copy_from_slice(&top_k.to_ne_bytes());
        push[24..28].copy_from_slice(&local_blocks.to_ne_bytes());
        push[28..32].copy_from_slice(&pos.to_ne_bytes());
        push[32..36].copy_from_slice(&n_blk.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[
                Self::vkb(q),
                Self::vkb(k_cache),
                Self::vkb(bmax),
                Self::vkb(dst),
            ],
            2,
            &push,
            rows * n_head,
        );
    }

    /// MiniMax M3 sparse grouped-query attention (`msa_attention.comp`, `Op::MsaAttention`):
    /// attends over only the causally visible keys inside the blocks listed in `block_idx`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn msa_attention(
        &self,
        q: &dyn Buffer,
        k_cache: &dyn Buffer,
        v_cache: &dyn Buffer,
        block_idx: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        kv_len: u32,
        n_head: u32,
        n_kv: u32,
        head_dim: u32,
        scale: f32,
        block_size: u32,
        top_k: u32,
        pos: u32,
        n_blk: u32,
    ) {
        assert_shared_limit(
            "msa_attention",
            "head_dim",
            head_dim as usize,
            ATTN_KV_MAX_HD,
        );
        let k = self.be.kernel_params(
            "msa_attention",
            crate::kernels::msa_attention_spv(),
            5,
            40,
            self.wg64_native_params(),
        );
        let mut push = [0u8; 40];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&kv_len.to_ne_bytes());
        push[8..12].copy_from_slice(&n_head.to_ne_bytes());
        push[12..16].copy_from_slice(&n_kv.to_ne_bytes());
        push[16..20].copy_from_slice(&head_dim.to_ne_bytes());
        push[20..24].copy_from_slice(&scale.to_ne_bytes());
        push[24..28].copy_from_slice(&block_size.to_ne_bytes());
        push[28..32].copy_from_slice(&top_k.to_ne_bytes());
        push[32..36].copy_from_slice(&pos.to_ne_bytes());
        push[36..40].copy_from_slice(&n_blk.to_ne_bytes());
        self.math(om::ATTN_F32_Q);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(q),
                Self::vkb(k_cache),
                Self::vkb(v_cache),
                Self::vkb(block_idx),
                Self::vkb(dst),
            ],
            1,
            &push,
            rows * n_head,
        );
    }

    /// Record-once decode-replay twin of [`Self::msa_indexer`] (`msa_indexer_dyn` /
    /// `msa_indexer_q16_dyn`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn msa_indexer_dyn(
        &self,
        q: &dyn Buffer,
        k_cache: &dyn Buffer,
        params: &dyn Buffer,
        bmax: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        cap_rows: u32,
        n_head: u32,
        head_dim: u32,
        block_size: u32,
        top_k: u32,
        local_blocks: u32,
        cap_n_blk: u32,
        q_f16: bool,
    ) {
        assert_shared_limit(
            "msa_indexer_dyn",
            "head_dim",
            head_dim as usize,
            ATTN_KV_MAX_HD,
        );
        let (name, spv) = if q_f16 {
            (
                "msa_indexer_q16_dyn",
                crate::kernels::msa_indexer_q16_dyn_spv(),
            )
        } else {
            ("msa_indexer_dyn", crate::kernels::msa_indexer_dyn_spv())
        };
        let k = self.be.kernel_params(name, spv, 5, 36, self.wg256_params());
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&cap_rows.to_ne_bytes());
        push[8..12].copy_from_slice(&n_head.to_ne_bytes());
        push[12..16].copy_from_slice(&head_dim.to_ne_bytes());
        push[16..20].copy_from_slice(&block_size.to_ne_bytes());
        push[20..24].copy_from_slice(&top_k.to_ne_bytes());
        push[24..28].copy_from_slice(&local_blocks.to_ne_bytes());
        push[32..36].copy_from_slice(&cap_n_blk.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[
                Self::vkb(q),
                Self::vkb(k_cache),
                Self::vkb(params),
                Self::vkb(bmax),
                Self::vkb(dst),
            ],
            2,
            &push,
            rows * n_head,
        );
    }

    /// Record-once decode-replay twin of [`Self::msa_attention`] (`msa_attention_dyn`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn msa_attention_dyn(
        &self,
        q: &dyn Buffer,
        k_cache: &dyn Buffer,
        v_cache: &dyn Buffer,
        block_idx: &dyn Buffer,
        params: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        cap_rows: u32,
        n_head: u32,
        n_kv: u32,
        head_dim: u32,
        scale: f32,
        block_size: u32,
        top_k: u32,
        cap_n_blk: u32,
    ) {
        assert_shared_limit(
            "msa_attention_dyn",
            "head_dim",
            head_dim as usize,
            ATTN_KV_MAX_HD,
        );
        let k = self.be.kernel_params(
            "msa_attention_dyn",
            crate::kernels::msa_attention_dyn_spv(),
            6,
            40,
            self.wg64_native_params(),
        );
        let mut push = [0u8; 40];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&cap_rows.to_ne_bytes());
        push[8..12].copy_from_slice(&n_head.to_ne_bytes());
        push[12..16].copy_from_slice(&n_kv.to_ne_bytes());
        push[16..20].copy_from_slice(&head_dim.to_ne_bytes());
        push[20..24].copy_from_slice(&scale.to_ne_bytes());
        push[24..28].copy_from_slice(&block_size.to_ne_bytes());
        push[28..32].copy_from_slice(&top_k.to_ne_bytes());
        push[36..40].copy_from_slice(&cap_n_blk.to_ne_bytes());
        self.math(om::ATTN_F32_Q);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(q),
                Self::vkb(k_cache),
                Self::vkb(v_cache),
                Self::vkb(block_idx),
                Self::vkb(params),
                Self::vkb(dst),
            ],
            1,
            &push,
            rows * n_head,
        );
    }
}
