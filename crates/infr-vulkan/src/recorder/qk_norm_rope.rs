//! The `Recorder`'s fused per-head QK norm and rope, its interleaved and dynamic-position forms.

use super::*;

/// Fill the 52-byte common push-constant header of `qk_norm_rope.comp`.
#[expect(
    clippy::too_many_arguments,
    reason = "matches the common header of PC in shaders/qk_norm_rope.comp"
)]
fn qk_norm_rope_pc_base(
    push: &mut [u8],
    rows: usize,
    nheads: usize,
    hd: usize,
    rope_dim: usize,
    theta: f32,
    rope_pos: usize,
    out_base: usize,
    eps: f32,
    kcap: usize,
    x_off: usize,
    x_stride: usize,
    x_head_stride: usize,
    pos_stride: usize,
) {
    push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
    push[4..8].copy_from_slice(&(nheads as u32).to_ne_bytes());
    push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
    push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
    push[16..20].copy_from_slice(&theta.to_ne_bytes());
    push[20..24].copy_from_slice(&(rope_pos as u32).to_ne_bytes());
    push[24..28].copy_from_slice(&(out_base as u32).to_ne_bytes());
    push[28..32].copy_from_slice(&eps.to_ne_bytes());
    push[32..36].copy_from_slice(&(kcap as u32).to_ne_bytes());
    push[36..40].copy_from_slice(&(x_off as u32).to_ne_bytes());
    push[40..44].copy_from_slice(&(x_stride as u32).to_ne_bytes());
    push[44..48].copy_from_slice(&(x_head_stride as u32).to_ne_bytes());
    push[48..52].copy_from_slice(&(pos_stride as u32).to_ne_bytes());
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// `-DKV_BDA` twin of [`Self::qk_norm_rope`]: writes the fused K cache at `y_addr`. `y` stays
    /// bound at its (last) write slot (inert) for the store→read barrier.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn qk_norm_rope_at(
        &self,
        x: &dyn Buffer,
        nw: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        rope_pos: usize,
        out_base: usize,
        eps: f32,
        freq_factors: Option<&dyn Buffer>,
        x_off: usize,
        x_stride: usize,
        x_head_stride: usize,
    ) {
        self.qk_norm_rope_at_step(
            x,
            nw,
            y,
            y_addr,
            rows,
            nheads,
            hd,
            rope_dim,
            theta,
            freqs,
            rope_pos,
            1,
            out_base,
            eps,
            freq_factors,
            x_off,
            x_stride,
            x_head_stride,
        );
    }

    /// Twin of [`Self::qk_norm_rope_at`] with an explicit per-row position increment `pos_stride`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub(crate) fn qk_norm_rope_at_step(
        &self,
        x: &dyn Buffer,
        nw: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        rope_pos: usize,
        pos_stride: usize,
        out_base: usize,
        eps: f32,
        freq_factors: Option<&dyn Buffer>,
        x_off: usize,
        x_stride: usize,
        x_head_stride: usize,
    ) {
        assert_shared_limit("qk_norm_rope_at", "hd", hd, QK_NORM_ROPE_MAX_HD);
        let mut push = [0u8; 60];
        qk_norm_rope_pc_base(
            &mut push,
            rows,
            nheads,
            hd,
            rope_dim,
            theta,
            rope_pos,
            out_base,
            eps,
            0,
            x_off,
            x_stride,
            x_head_stride,
            pos_stride,
        );
        push[52..56].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[56..60].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        match freq_factors {
            Some(ff) => {
                let k = self.be.kernel(
                    "qk_norm_rope_ff_bda",
                    crate::kernels::qk_norm_rope_ff_bda_spv(),
                    5,
                    60,
                );
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(nw),
                        Self::vkb(freqs),
                        Self::vkb(ff),
                        Self::vkb(y),
                    ],
                    1,
                    &push,
                    (rows * nheads) as u32,
                );
            }
            None => {
                let k = self.be.kernel(
                    "qk_norm_rope_bda",
                    crate::kernels::qk_norm_rope_bda_spv(),
                    4,
                    60,
                );
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(nw), Self::vkb(freqs), Self::vkb(y)],
                    1,
                    &push,
                    (rows * nheads) as u32,
                );
            }
        }
    }

    /// `-DKV_BDA` twin of [`Self::qk_norm_rope_interleaved`]: writes the fused K cache at `y_addr`.
    /// `y` stays bound at slot 2 (inert) for the store→read barrier.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn qk_norm_rope_interleaved_at(
        &self,
        qg: &dyn Buffer,
        nw: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        rope_pos: usize,
        out_base: usize,
        eps: f32,
        src_stride: usize,
    ) {
        assert_shared_limit("qk_norm_rope_interleaved_at", "hd", hd, QK_NORM_ROPE_MAX_HD);
        let k = self.be.kernel(
            "qk_norm_rope_interleaved_bda",
            crate::kernels::qk_norm_rope_interleaved_bda_spv(),
            4,
            44,
        );
        let mut push = [0u8; 44];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nheads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        push[20..24].copy_from_slice(&(rope_pos as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(out_base as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&eps.to_ne_bytes());
        push[32..36].copy_from_slice(&(src_stride as u32).to_ne_bytes());
        push[36..40].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[40..44].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        self.rounds(Rounds::F16);
        self.dispatch_wide(
            k,
            &[Self::vkb(qg), Self::vkb(nw), Self::vkb(freqs), Self::vkb(y)],
            1,
            &push,
            (rows * nheads) as u32,
        );
    }

    /// `qk_norm_rope_q8`: static fused Q8_0-cache write (`-DQ8_CACHE`). `out_base` is the write row
    /// (already ring-modded by the adapter) and `cap_rows` is the cache row capacity (the planar
    /// scales base is `cap_rows * nheads * hd` elements). Pinned to wave32 for the per-block
    /// `subgroupMax` quantization.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn qk_norm_rope_q8_at(
        &self,
        x: &dyn Buffer,
        nw: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        rope_pos: usize,
        out_base: usize,
        eps: f32,
        cap_rows: usize,
        freq_factors: Option<&dyn Buffer>,
        x_off: usize,
        x_stride: usize,
        x_head_stride: usize,
    ) {
        self.qk_norm_rope_q8_at_step(
            x,
            nw,
            y,
            y_addr,
            rows,
            nheads,
            hd,
            rope_dim,
            theta,
            freqs,
            rope_pos,
            1,
            out_base,
            eps,
            cap_rows,
            freq_factors,
            x_off,
            x_stride,
            x_head_stride,
        );
    }

    /// Twin of [`Self::qk_norm_rope_q8_at`] with an explicit per-row position increment
    /// `pos_stride`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub(crate) fn qk_norm_rope_q8_at_step(
        &self,
        x: &dyn Buffer,
        nw: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        rope_pos: usize,
        pos_stride: usize,
        out_base: usize,
        eps: f32,
        cap_rows: usize,
        freq_factors: Option<&dyn Buffer>,
        x_off: usize,
        x_stride: usize,
        x_head_stride: usize,
    ) {
        assert_shared_limit("qk_norm_rope_q8_at", "hd", hd, QK_NORM_ROPE_MAX_HD);
        let mut push = [0u8; 60];
        qk_norm_rope_pc_base(
            &mut push,
            rows,
            nheads,
            hd,
            rope_dim,
            theta,
            rope_pos,
            out_base,
            eps,
            cap_rows,
            x_off,
            x_stride,
            x_head_stride,
            pos_stride,
        );
        push[52..56].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[56..60].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        match freq_factors {
            Some(ff) => {
                let k = self.be.kernel_params(
                    "qk_norm_rope_q8_ff_bda",
                    crate::kernels::qk_norm_rope_q8_ff_bda_spv(),
                    5,
                    60,
                    self.wg64_q8_params(),
                );
                self.rounds(om::kv_store(true, infr_core::DType::Q8_0));
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(nw),
                        Self::vkb(freqs),
                        Self::vkb(ff),
                        Self::vkb(y),
                    ],
                    1,
                    &push,
                    (rows * nheads) as u32,
                );
            }
            None => {
                let k = self.be.kernel_params(
                    "qk_norm_rope_q8_bda",
                    crate::kernels::qk_norm_rope_q8_bda_spv(),
                    4,
                    60,
                    self.wg64_q8_params(),
                );
                self.rounds(om::kv_store(true, infr_core::DType::Q8_0));
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(nw), Self::vkb(freqs), Self::vkb(y)],
                    1,
                    &push,
                    (rows * nheads) as u32,
                );
            }
        }
    }

    /// Record-once twin of [`Self::qk_norm_rope_q8_at`]: pos and the ring-wrapped write row come
    /// from `params`, `cap_rows` is the cache's row capacity.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn qk_norm_rope_q8_dyn_at(
        &self,
        x: &dyn Buffer,
        nw: &dyn Buffer,
        params: &dyn Buffer,
        ff: Option<&dyn Buffer>,
        y: &dyn Buffer,
        y_addr: u64,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        out_base_mul: usize,
        eps: f32,
        cap_rows: usize,
        x_off: usize,
        x_stride: usize,
        x_head_stride: usize,
    ) {
        assert_shared_limit("qk_norm_rope_q8_dyn_at", "hd", hd, QK_NORM_ROPE_MAX_HD);
        let k = match ff {
            Some(_) => self.be.kernel_params(
                "qk_norm_rope_q8_dyn_ff_bda",
                crate::kernels::qk_norm_rope_q8_dyn_ff_bda_spv(),
                6,
                60,
                self.wg64_q8_params(),
            ),
            None => self.be.kernel_params(
                "qk_norm_rope_q8_dyn_bda",
                crate::kernels::qk_norm_rope_q8_dyn_bda_spv(),
                5,
                60,
                self.wg64_q8_params(),
            ),
        };
        let mut push = [0u8; 60];
        qk_norm_rope_pc_base(
            &mut push,
            rows,
            nheads,
            hd,
            rope_dim,
            theta,
            0,
            out_base_mul,
            eps,
            cap_rows,
            x_off,
            x_stride,
            x_head_stride,
            1,
        );
        push[52..56].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[56..60].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        self.rounds(om::kv_store(true, infr_core::DType::Q8_0));
        match ff {
            Some(f) => self.dispatch_wide(
                k,
                &[
                    Self::vkb(x),
                    Self::vkb(nw),
                    Self::vkb(params),
                    Self::vkb(freqs),
                    Self::vkb(f),
                    Self::vkb(y),
                ],
                1,
                &push,
                (rows * nheads) as u32,
            ),
            None => self.dispatch_wide(
                k,
                &[
                    Self::vkb(x),
                    Self::vkb(nw),
                    Self::vkb(params),
                    Self::vkb(freqs),
                    Self::vkb(y),
                ],
                1,
                &push,
                (rows * nheads) as u32,
            ),
        }
    }

    /// `-DKV_BDA` twin of [`Self::qk_norm_rope_dyn`]: writes the fused K cache at `y_addr` (pos from
    /// `params`). `y` stays bound at its (last) write slot (inert) for the store→read barrier.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn qk_norm_rope_dyn_at(
        &self,
        x: &dyn Buffer,
        nw: &dyn Buffer,
        params: &dyn Buffer,
        ff: Option<&dyn Buffer>,
        y: &dyn Buffer,
        y_addr: u64,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        out_base_mul: usize,
        eps: f32,
        kcap: usize,
        x_off: usize,
        x_stride: usize,
        x_head_stride: usize,
    ) {
        assert_shared_limit("qk_norm_rope_dyn_at", "hd", hd, QK_NORM_ROPE_MAX_HD);
        let k = match ff {
            Some(_) => self.be.kernel(
                "qk_norm_rope_dyn_ff_bda",
                crate::kernels::qk_norm_rope_dyn_ff_bda_spv(),
                6,
                60,
            ),
            None => self.be.kernel(
                "qk_norm_rope_dyn_bda",
                crate::kernels::qk_norm_rope_dyn_bda_spv(),
                5,
                60,
            ),
        };
        let mut push = [0u8; 60];
        qk_norm_rope_pc_base(
            &mut push,
            rows,
            nheads,
            hd,
            rope_dim,
            theta,
            0,
            out_base_mul,
            eps,
            kcap,
            x_off,
            x_stride,
            x_head_stride,
            1,
        );
        push[52..56].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[56..60].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        self.rounds(Rounds::F16);
        match ff {
            Some(f) => self.dispatch_wide(
                k,
                &[
                    Self::vkb(x),
                    Self::vkb(nw),
                    Self::vkb(params),
                    Self::vkb(freqs),
                    Self::vkb(f),
                    Self::vkb(y),
                ],
                1,
                &push,
                (rows * nheads) as u32,
            ),
            None => self.dispatch_wide(
                k,
                &[
                    Self::vkb(x),
                    Self::vkb(nw),
                    Self::vkb(params),
                    Self::vkb(freqs),
                    Self::vkb(y),
                ],
                1,
                &push,
                (rows * nheads) as u32,
            ),
        }
    }

    /// `-DKV_BDA` twin of [`Self::qk_norm_rope_interleaved_dyn`]: writes the fused K cache at
    /// `y_addr` (pos from `params`). `y` stays bound at slot 3 (inert) for the store→read barrier.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn qk_norm_rope_interleaved_dyn_at(
        &self,
        qg: &dyn Buffer,
        nw: &dyn Buffer,
        params: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        out_base_mul: usize,
        eps: f32,
        src_stride: usize,
    ) {
        assert_shared_limit(
            "qk_norm_rope_interleaved_dyn_at",
            "hd",
            hd,
            QK_NORM_ROPE_MAX_HD,
        );
        let k = self.be.kernel(
            "qk_norm_rope_interleaved_dyn_bda",
            crate::kernels::qk_norm_rope_interleaved_dyn_bda_spv(),
            5,
            44,
        );
        let mut push = [0u8; 44];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nheads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        // [20..24] rope_pos: unused (from params)
        push[24..28].copy_from_slice(&(out_base_mul as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&eps.to_ne_bytes());
        push[32..36].copy_from_slice(&(src_stride as u32).to_ne_bytes());
        push[36..40].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[40..44].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        self.rounds(Rounds::F16);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(qg),
                Self::vkb(nw),
                Self::vkb(params),
                Self::vkb(freqs),
                Self::vkb(y),
            ],
            1,
            &push,
            (rows * nheads) as u32,
        );
    }

    /// Qwen3 QK-norm + RoPE over `x[rows, nheads, hd]` → `y` at rows `out_base..`. `nw` is the
    /// per-head \[hd\] norm weight. (q: out_base=0; k: out_base=pos so it lands in the cache.)
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn qk_norm_rope(
        &self,
        x: &dyn Buffer,
        nw: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        // The per-pair frequencies (`rope_dim/2` floats): `VulkanBackend::rope_freq_table`
        // for `theta` and `rope_dim`, the CPU reference's own table.
        freqs: &dyn Buffer,
        rope_pos: usize,
        out_base: usize,
        eps: f32,
        // gemma4 full-attention layers: per-pair RoPE frequency divisors (`Some`); `None` = normal
        // RoPE (qwen3 / gemma3 / gemma4 SWA layers).
        freq_factors: Option<&dyn Buffer>,
        x_off: usize,
        x_stride: usize,
        x_head_stride: usize,
    ) {
        self.qk_norm_rope_step(
            x,
            nw,
            y,
            rows,
            nheads,
            hd,
            rope_dim,
            theta,
            freqs,
            rope_pos,
            1,
            out_base,
            eps,
            freq_factors,
            x_off,
            x_stride,
            x_head_stride,
        );
    }

    /// Twin of [`Self::qk_norm_rope`] with an explicit per-row position increment `pos_stride`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub(crate) fn qk_norm_rope_step(
        &self,
        x: &dyn Buffer,
        nw: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        rope_pos: usize,
        pos_stride: usize,
        out_base: usize,
        eps: f32,
        freq_factors: Option<&dyn Buffer>,
        x_off: usize,
        x_stride: usize,
        x_head_stride: usize,
    ) {
        assert_shared_limit("qk_norm_rope", "hd", hd, QK_NORM_ROPE_MAX_HD);
        // 52 bytes: `kcap` (ring row capacity) is dyn-only and stays 0 here — the STATIC fused-K
        // cache write pre-mods its baked `out_base` row in the adapter instead.
        let mut push = [0u8; 52];
        qk_norm_rope_pc_base(
            &mut push,
            rows,
            nheads,
            hd,
            rope_dim,
            theta,
            rope_pos,
            out_base,
            eps,
            0,
            x_off,
            x_stride,
            x_head_stride,
            pos_stride,
        );
        match freq_factors {
            Some(ff) => {
                let k = self.be.kernel(
                    "qk_norm_rope_ff",
                    crate::kernels::qk_norm_rope_ff_spv(),
                    5,
                    52,
                );
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(nw),
                        Self::vkb(freqs),
                        Self::vkb(ff),
                        Self::vkb(y),
                    ],
                    1,
                    &push,
                    (rows * nheads) as u32,
                );
            }
            None => {
                let k = self
                    .be
                    .kernel("qk_norm_rope", crate::kernels::qk_norm_rope_spv(), 4, 52);
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(nw), Self::vkb(freqs), Self::vkb(y)],
                    1,
                    &push,
                    (rows * nheads) as u32,
                );
            }
        }
    }

    /// Fused QkNormRope reading from an INTERLEAVED q+g buffer (stride = nh*2*hd per row,
    /// query for head h at offset h*2*hd). Eliminates per-head CopyStrided dispatches for
    /// qwen35 attention layers (768 dispatches on 27B, 204 on 4B).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn qk_norm_rope_interleaved(
        &self,
        qg: &dyn Buffer, // interleaved q+g [rows, nh*2*hd]
        nw: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        // The per-pair frequencies (`rope_dim/2` floats): `VulkanBackend::rope_freq_table`
        // for `theta` and `rope_dim`, the CPU reference's own table.
        freqs: &dyn Buffer,
        rope_pos: usize,
        out_base: usize,
        eps: f32,
        src_stride: usize, // per-row stride in the qg buffer = nh*2*hd
    ) {
        assert_shared_limit("qk_norm_rope_interleaved", "hd", hd, QK_NORM_ROPE_MAX_HD);
        let k = self.be.kernel(
            "qk_norm_rope_interleaved",
            crate::kernels::qk_norm_rope_interleaved_spv(),
            4,
            36,
        );
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nheads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        push[20..24].copy_from_slice(&(rope_pos as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(out_base as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&eps.to_ne_bytes());
        push[32..36].copy_from_slice(&(src_stride as u32).to_ne_bytes());
        self.rounds(Rounds::F16);
        self.dispatch_wide(
            k,
            &[Self::vkb(qg), Self::vkb(nw), Self::vkb(freqs), Self::vkb(y)],
            1,
            &push,
            (rows * nheads) as u32,
        );
    }

    /// Fused QkNormRope reading from interleaved buffer, Dynamic/record-once variant.
    /// Same as qk_norm_rope_interleaved but with USE_PARAMS: pos from SSBO for decode replay.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn qk_norm_rope_interleaved_dyn(
        &self,
        qg: &dyn Buffer,
        nw: &dyn Buffer,
        params: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        out_base_mul: usize,
        eps: f32,
        src_stride: usize,
    ) {
        assert_shared_limit(
            "qk_norm_rope_interleaved_dyn",
            "hd",
            hd,
            QK_NORM_ROPE_MAX_HD,
        );
        let k = self.be.kernel(
            "qk_norm_rope_interleaved_dyn",
            crate::kernels::qk_norm_rope_interleaved_dyn_spv(),
            5,
            36,
        );
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nheads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        push[20..24].copy_from_slice(&0u32.to_ne_bytes()); // unused rope_pos
        push[24..28].copy_from_slice(&(out_base_mul as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&eps.to_ne_bytes());
        push[32..36].copy_from_slice(&(src_stride as u32).to_ne_bytes());
        self.rounds(Rounds::F16);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(qg),
                Self::vkb(nw),
                Self::vkb(params),
                Self::vkb(freqs),
                Self::vkb(y),
            ],
            1,
            &push,
            (rows * nheads) as u32,
        );
    }

    /// QK-norm + RoPE, pos from `params`. `out_base_mul` = 0 for Q (write to a temp), 1 for K (write
    /// to the cache at row pos).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn qk_norm_rope_dyn(
        &self,
        x: &dyn Buffer,
        nw: &dyn Buffer,
        params: &dyn Buffer,
        ff: Option<&dyn Buffer>,
        y: &dyn Buffer,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        // The per-pair frequencies (`rope_dim/2` floats): `VulkanBackend::rope_freq_table`
        // for `theta` and `rope_dim`, the CPU reference's own table.
        freqs: &dyn Buffer,
        out_base_mul: usize,
        eps: f32,
        // Fused-K cache write only: the cache's ROW capacity — an SWA ring cache writes row
        // `pos % kcap` (identity on a full-context cache). 0 (no modulo) for the Q write.
        kcap: usize,
        x_off: usize,
        x_stride: usize,
        x_head_stride: usize,
    ) {
        assert_shared_limit("qk_norm_rope_dyn", "hd", hd, QK_NORM_ROPE_MAX_HD);
        // With freq_factors (gemma4 full-attention layers) `ff` binds at 4, after `freqs`, and the
        // output shifts to 5 — same PC layout either way.
        let k = match ff {
            Some(_) => self.be.kernel(
                "qk_norm_rope_dyn_ff",
                crate::kernels::qk_norm_rope_dyn_ff_spv(),
                6,
                52,
            ),
            None => self.be.kernel(
                "qk_norm_rope_dyn",
                crate::kernels::qk_norm_rope_dyn_spv(),
                5,
                52,
            ),
        };
        let mut push = [0u8; 52];
        qk_norm_rope_pc_base(
            &mut push,
            rows,
            nheads,
            hd,
            rope_dim,
            theta,
            0,
            out_base_mul,
            eps,
            kcap,
            x_off,
            x_stride,
            x_head_stride,
            1,
        );
        self.rounds(Rounds::F16);
        match ff {
            Some(f) => self.dispatch_wide(
                k,
                &[
                    Self::vkb(x),
                    Self::vkb(nw),
                    Self::vkb(params),
                    Self::vkb(freqs),
                    Self::vkb(f),
                    Self::vkb(y),
                ],
                1,
                &push,
                (rows * nheads) as u32,
            ),
            None => self.dispatch_wide(
                k,
                &[
                    Self::vkb(x),
                    Self::vkb(nw),
                    Self::vkb(params),
                    Self::vkb(freqs),
                    Self::vkb(y),
                ],
                1,
                &push,
                (rows * nheads) as u32,
            ),
        }
    }
}
