//! Recorder entry points for pooled sparse-indexer ops (`Op::IndexPool` and
//! `Op::IndexPoolSelect`).

use super::*;

impl Recorder<'_> {
    /// Pooled sparse-indexer key builder (`index_pool.comp`, `Op::IndexPool`): gathers packed
    /// `[value | gate]` f16 rows from `k_cache` via `pool_idxs`, adds `ape` to the gate half,
    /// takes a per-channel softmax across `kpool`, and writes the weighted value sum to `dst`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn index_pool(
        &self,
        k_cache: &dyn Buffer,
        pool_idxs: &dyn Buffer,
        ape: &dyn Buffer,
        dst: &dyn Buffer,
        n_pool: u32,
        kpool: u32,
        n_embd: u32,
        cap_rows: u32,
    ) {
        if n_pool == 0 {
            return;
        }
        let k = self
            .be
            .kernel("index_pool", crate::kernels::index_pool_spv(), 4, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&n_pool.to_ne_bytes());
        push[4..8].copy_from_slice(&kpool.to_ne_bytes());
        push[8..12].copy_from_slice(&n_embd.to_ne_bytes());
        push[12..16].copy_from_slice(&cap_rows.to_ne_bytes());
        let total_pairs = n_pool * (n_embd / 2);
        let groups = total_pairs.div_ceil(64);
        self.neutral();
        self.dispatch_wide(
            k,
            &[
                Self::vkb(k_cache),
                Self::vkb(pool_idxs),
                Self::vkb(ape),
                Self::vkb(dst),
            ],
            1,
            &push,
            groups,
        );
    }

    /// Pooled sparse-indexer scoring, top-`n_top_pool` pool selection, and causal mask expansion
    /// (`index_pool_select.comp`, plain or `-DTAIL_IDXS`, `Op::IndexPoolSelect`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn index_pool_select(
        &self,
        q: &dyn Buffer,
        k_pooled: &dyn Buffer,
        weights: &dyn Buffer,
        pool_mask: &dyn Buffer,
        pool_idxs: &dyn Buffer,
        tail_idxs: Option<&dyn Buffer>,
        scores: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        kv_len: u32,
        n_pool: u32,
        kpool: u32,
        n_head: u32,
        head_dim: u32,
        n_top_pool: u32,
        scale: f32,
        pos: u32,
    ) {
        if rows == 0 {
            return;
        }
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&kv_len.to_ne_bytes());
        push[8..12].copy_from_slice(&n_pool.to_ne_bytes());
        push[12..16].copy_from_slice(&kpool.to_ne_bytes());
        push[16..20].copy_from_slice(&n_head.to_ne_bytes());
        push[20..24].copy_from_slice(&head_dim.to_ne_bytes());
        push[24..28].copy_from_slice(&n_top_pool.to_ne_bytes());
        push[28..32].copy_from_slice(&scale.to_ne_bytes());
        push[32..36].copy_from_slice(&pos.to_ne_bytes());
        if let Some(tail) = tail_idxs {
            let k = self.be.kernel_params(
                "index_pool_select_tail",
                crate::kernels::index_pool_select_tail_spv(),
                8,
                36,
                self.wg256_params(),
            );
            self.neutral();
            self.dispatch_wide(
                k,
                &[
                    Self::vkb(q),
                    Self::vkb(k_pooled),
                    Self::vkb(weights),
                    Self::vkb(pool_mask),
                    Self::vkb(pool_idxs),
                    Self::vkb(tail),
                    Self::vkb(scores),
                    Self::vkb(dst),
                ],
                2,
                &push,
                rows,
            );
        } else {
            let k = self.be.kernel_params(
                "index_pool_select",
                crate::kernels::index_pool_select_spv(),
                7,
                36,
                self.wg256_params(),
            );
            self.neutral();
            self.dispatch_wide(
                k,
                &[
                    Self::vkb(q),
                    Self::vkb(k_pooled),
                    Self::vkb(weights),
                    Self::vkb(pool_mask),
                    Self::vkb(pool_idxs),
                    Self::vkb(scores),
                    Self::vkb(dst),
                ],
                2,
                &push,
                rows,
            );
        }
    }

    /// Record-once decode-replay twin of [`Self::index_pool_select`] (`index_pool_select_dyn` /
    /// `index_pool_select_tail_dyn`): reads `pos` from `params`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn index_pool_select_dyn(
        &self,
        q: &dyn Buffer,
        k_pooled: &dyn Buffer,
        weights: &dyn Buffer,
        pool_mask: &dyn Buffer,
        pool_idxs: &dyn Buffer,
        tail_idxs: Option<&dyn Buffer>,
        params: &dyn Buffer,
        scores: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        kv_len: u32,
        n_pool: u32,
        kpool: u32,
        n_head: u32,
        head_dim: u32,
        n_top_pool: u32,
        scale: f32,
    ) {
        if rows == 0 {
            return;
        }
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&kv_len.to_ne_bytes());
        push[8..12].copy_from_slice(&n_pool.to_ne_bytes());
        push[12..16].copy_from_slice(&kpool.to_ne_bytes());
        push[16..20].copy_from_slice(&n_head.to_ne_bytes());
        push[20..24].copy_from_slice(&head_dim.to_ne_bytes());
        push[24..28].copy_from_slice(&n_top_pool.to_ne_bytes());
        push[28..32].copy_from_slice(&scale.to_ne_bytes());
        if let Some(tail) = tail_idxs {
            let k = self.be.kernel_params(
                "index_pool_select_tail_dyn",
                crate::kernels::index_pool_select_tail_dyn_spv(),
                9,
                36,
                self.wg256_params(),
            );
            self.neutral();
            self.dispatch_wide(
                k,
                &[
                    Self::vkb(q),
                    Self::vkb(k_pooled),
                    Self::vkb(weights),
                    Self::vkb(pool_mask),
                    Self::vkb(pool_idxs),
                    Self::vkb(tail),
                    Self::vkb(params),
                    Self::vkb(scores),
                    Self::vkb(dst),
                ],
                2,
                &push,
                rows,
            );
        } else {
            let k = self.be.kernel_params(
                "index_pool_select_dyn",
                crate::kernels::index_pool_select_dyn_spv(),
                8,
                36,
                self.wg256_params(),
            );
            self.neutral();
            self.dispatch_wide(
                k,
                &[
                    Self::vkb(q),
                    Self::vkb(k_pooled),
                    Self::vkb(weights),
                    Self::vkb(pool_mask),
                    Self::vkb(pool_idxs),
                    Self::vkb(params),
                    Self::vkb(scores),
                    Self::vkb(dst),
                ],
                2,
                &push,
                rows,
            );
        }
    }
}
