//! The `Recorder`'s rotary position embeddings, in f32 and f16.

use super::*;

/// Fill the 32-byte common push-constant header of `rope.comp`.
#[expect(
    clippy::too_many_arguments,
    reason = "matches the common header of PC in shaders/rope.comp"
)]
fn rope_pc_base(
    push: &mut [u8],
    t: usize,
    n_heads: usize,
    hd: usize,
    rope_dim: usize,
    theta: f32,
    pos_offset: usize,
    out_base: usize,
    pos_stride: usize,
) {
    push[0..4].copy_from_slice(&(t as u32).to_ne_bytes());
    push[4..8].copy_from_slice(&(n_heads as u32).to_ne_bytes());
    push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
    push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
    push[16..20].copy_from_slice(&theta.to_ne_bytes());
    push[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
    push[24..28].copy_from_slice(&(out_base as u32).to_ne_bytes());
    push[28..32].copy_from_slice(&(pos_stride as u32).to_ne_bytes());
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// RoPE in place is allowed (`x` and `y` may be the same buffer). `pos_offset` shifts the
    /// absolute position of the first row (for cached decode).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn rope(
        &self,
        x: &dyn Buffer,
        y: &dyn Buffer,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        // The per-pair frequencies (`rope_dim/2` floats): `VulkanBackend::rope_freq_table`
        // for `theta` and `rope_dim`, the CPU reference's own table.
        freqs: &dyn Buffer,
        pos_offset: usize,
        // YaRN per-pair frequency divisors (`rope_dim/2` floats) — binds at 2, after `freqs`, and
        // selects the `rope_ff` kernel build (compile-time presence; the plain `rope` build has no
        // ff binding).
        freq_factors: Option<&dyn Buffer>,
        // NEOX split-half pairing instead of the interleaved NORM one (`Op::Rope::neox`) — a
        // second compile-time build rather than a push-constant branch, so the existing NORM
        // pipelines and their push layout are untouched.
        neox: bool,
        // De-rope: negate `sin`, leave `cos` (`Op::Rope::backward` / `ggml_rope_ext_back`). Same
        // compile-time-build treatment as `neox`. NORM only — deepseek4's de-rope is NORM, and a
        // build nothing dispatches is a build nothing tests, so the adapter refuses neox+backward.
        backward: bool,
    ) {
        self.rope_step(
            x,
            y,
            t,
            n_heads,
            hd,
            rope_dim,
            theta,
            freqs,
            pos_offset,
            1,
            freq_factors,
            neox,
            backward,
        );
    }

    /// Twin of [`Self::rope`] with an explicit per-row position increment `pos_stride`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub(crate) fn rope_step(
        &self,
        x: &dyn Buffer,
        y: &dyn Buffer,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        pos_offset: usize,
        pos_stride: usize,
        freq_factors: Option<&dyn Buffer>,
        neox: bool,
        backward: bool,
    ) {
        let mut push = [0u8; 32];
        rope_pc_base(
            &mut push, t, n_heads, hd, rope_dim, theta, pos_offset, 0, pos_stride,
        );
        match freq_factors {
            Some(ff) => {
                let k = if neox {
                    self.be
                        .kernel("rope_ff_neox", crate::kernels::rope_ff_neox_spv(), 4, 32)
                } else if backward {
                    self.be
                        .kernel("rope_ff_back", crate::kernels::rope_ff_back_spv(), 4, 32)
                } else {
                    self.be
                        .kernel("rope_ff", crate::kernels::rope_ff_spv(), 4, 32)
                };
                self.neutral();
                self.dispatch_wide(
                    k,
                    // ff BEFORE y: the trailing `n_out` bindings are the hazard-tracked writes,
                    // and `y` (index 3) must be that write — binding ff last would mark the
                    // read-only divisors as written and leave `y` untracked (same race as mla_ff).
                    &[Self::vkb(x), Self::vkb(freqs), Self::vkb(ff), Self::vkb(y)],
                    1,
                    &push,
                    (t * n_heads) as u32,
                );
            }
            None => {
                let k = if neox {
                    self.be
                        .kernel("rope_neox", crate::kernels::rope_neox_spv(), 3, 32)
                } else if backward {
                    self.be
                        .kernel("rope_back", crate::kernels::rope_back_spv(), 3, 32)
                } else {
                    self.be.kernel("rope", crate::kernels::rope_spv(), 3, 32)
                };
                self.neutral();
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(freqs), Self::vkb(y)],
                    1,
                    &push,
                    (t * n_heads) as u32,
                );
            }
        }
    }

    /// Interleaved (llama NORM) RoPE writing f16 — the llama q/k analogue of `qk_norm_rope`'s
    /// f16 output: `out_base` shifts the output row (0 for the Q scratch; `pos` for the fused
    /// K cache write via the kv_write peephole). `freq_factors` (`rope_dim/2` per-pair angle
    /// divisors — the llama3 `rope_freqs.weight`) selects the `rope_f16_ff` build and binds
    /// before `y`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn rope_f16(
        &self,
        x: &dyn Buffer,
        y: &dyn Buffer,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        // The per-pair frequencies (`rope_dim/2` floats): `VulkanBackend::rope_freq_table`
        // for `theta` and `rope_dim`, the CPU reference's own table.
        freqs: &dyn Buffer,
        pos_offset: usize,
        out_base: usize,
        freq_factors: Option<&dyn Buffer>,
    ) {
        self.rope_f16_step(
            x,
            y,
            t,
            n_heads,
            hd,
            rope_dim,
            theta,
            freqs,
            pos_offset,
            1,
            out_base,
            freq_factors,
        );
    }

    /// Twin of [`Self::rope_f16`] with an explicit per-row position increment `pos_stride`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub(crate) fn rope_f16_step(
        &self,
        x: &dyn Buffer,
        y: &dyn Buffer,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        pos_offset: usize,
        pos_stride: usize,
        out_base: usize,
        freq_factors: Option<&dyn Buffer>,
    ) {
        let mut push = [0u8; 32];
        rope_pc_base(
            &mut push, t, n_heads, hd, rope_dim, theta, pos_offset, out_base, pos_stride,
        );
        match freq_factors {
            Some(ff) => {
                let k = self
                    .be
                    .kernel("rope_f16_ff", crate::kernels::rope_f16_ff_spv(), 4, 32);
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(freqs), Self::vkb(ff), Self::vkb(y)],
                    1,
                    &push,
                    (t * n_heads) as u32,
                );
            }
            None => {
                let k = self
                    .be
                    .kernel("rope_f16", crate::kernels::rope_f16_spv(), 3, 32);
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(freqs), Self::vkb(y)],
                    1,
                    &push,
                    (t * n_heads) as u32,
                );
            }
        }
    }

    /// NEOX split-half twin of [`Self::rope_f16_step`]: writes f16 with `-DNEOX`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub(crate) fn rope_f16_neox_step(
        &self,
        x: &dyn Buffer,
        y: &dyn Buffer,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        pos_offset: usize,
        pos_stride: usize,
        out_base: usize,
        freq_factors: Option<&dyn Buffer>,
    ) {
        let mut push = [0u8; 32];
        rope_pc_base(
            &mut push, t, n_heads, hd, rope_dim, theta, pos_offset, out_base, pos_stride,
        );
        match freq_factors {
            Some(ff) => {
                let k = self.be.kernel(
                    "rope_f16_ff_neox",
                    crate::kernels::rope_f16_ff_neox_spv(),
                    4,
                    32,
                );
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(freqs), Self::vkb(ff), Self::vkb(y)],
                    1,
                    &push,
                    (t * n_heads) as u32,
                );
            }
            None => {
                let k = self
                    .be
                    .kernel("rope_f16_neox", crate::kernels::rope_f16_neox_spv(), 3, 32);
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(freqs), Self::vkb(y)],
                    1,
                    &push,
                    (t * n_heads) as u32,
                );
            }
        }
    }

    /// Record-once variant of [`Self::rope_f16`]: pos from `params`; `out_base_mul` is the 0/1
    /// multiplier the shader scales by pos (1 -> write cache row pos, 0 -> row 0 of the Q scratch).
    /// `freq_factors` binds after `params` (the `rope_f16_dyn_ff` build).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn rope_f16_dyn(
        &self,
        x: &dyn Buffer,
        params: &dyn Buffer,
        y: &dyn Buffer,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        // The per-pair frequencies (`rope_dim/2` floats): `VulkanBackend::rope_freq_table`
        // for `theta` and `rope_dim`, the CPU reference's own table.
        freqs: &dyn Buffer,
        out_base_mul: usize,
        freq_factors: Option<&dyn Buffer>,
    ) {
        let mut push = [0u8; 32];
        rope_pc_base(
            &mut push,
            t,
            n_heads,
            hd,
            rope_dim,
            theta,
            0,
            out_base_mul,
            1,
        );
        match freq_factors {
            Some(ff) => {
                let k = self.be.kernel(
                    "rope_f16_dyn_ff",
                    crate::kernels::rope_f16_dyn_ff_spv(),
                    5,
                    32,
                );
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(params),
                        Self::vkb(freqs),
                        Self::vkb(ff),
                        Self::vkb(y),
                    ],
                    1,
                    &push,
                    (t * n_heads) as u32,
                );
            }
            None => {
                let k = self
                    .be
                    .kernel("rope_f16_dyn", crate::kernels::rope_f16_dyn_spv(), 4, 32);
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(params),
                        Self::vkb(freqs),
                        Self::vkb(y),
                    ],
                    1,
                    &push,
                    (t * n_heads) as u32,
                );
            }
        }
    }

    /// `-DKV_BDA` twin of [`Self::rope_f16`]: writes the f16 K cache at `y_addr`. `y` stays bound
    /// at its (last) slot (inert) for the store→read barrier.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn rope_f16_at(
        &self,
        x: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        pos_offset: usize,
        out_base: usize,
        freq_factors: Option<&dyn Buffer>,
    ) {
        self.rope_f16_at_step(
            x,
            y,
            y_addr,
            t,
            n_heads,
            hd,
            rope_dim,
            theta,
            freqs,
            pos_offset,
            1,
            out_base,
            freq_factors,
        );
    }

    /// Twin of [`Self::rope_f16_at`] with an explicit per-row position increment `pos_stride`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub(crate) fn rope_f16_at_step(
        &self,
        x: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        pos_offset: usize,
        pos_stride: usize,
        out_base: usize,
        freq_factors: Option<&dyn Buffer>,
    ) {
        let mut push = [0u8; 40];
        rope_pc_base(
            &mut push, t, n_heads, hd, rope_dim, theta, pos_offset, out_base, pos_stride,
        );
        push[32..36].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[36..40].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        match freq_factors {
            Some(ff) => {
                let k = self.be.kernel(
                    "rope_f16_ff_bda",
                    crate::kernels::rope_f16_ff_bda_spv(),
                    4,
                    40,
                );
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(freqs), Self::vkb(ff), Self::vkb(y)],
                    1,
                    &push,
                    (t * n_heads) as u32,
                );
            }
            None => {
                let k = self
                    .be
                    .kernel("rope_f16_bda", crate::kernels::rope_f16_bda_spv(), 3, 40);
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(freqs), Self::vkb(y)],
                    1,
                    &push,
                    (t * n_heads) as u32,
                );
            }
        }
    }

    /// `-DKV_BDA` twin of [`Self::rope_f16_dyn`]: writes the f16 K cache at `y_addr` (pos from
    /// `params`). `y` stays bound at its (last) slot (inert) for the store→read barrier.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn rope_f16_dyn_at(
        &self,
        x: &dyn Buffer,
        params: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        out_base_mul: usize,
        freq_factors: Option<&dyn Buffer>,
    ) {
        self.rope_f16_dyn_ring_at(
            x,
            params,
            y,
            y_addr,
            t,
            n_heads,
            hd,
            rope_dim,
            theta,
            freqs,
            out_base_mul,
            0,
            freq_factors,
        );
    }

    /// Ring-capable twin of [`Self::rope_f16_dyn_at`]: when `cap_rows > 0` and `out_base_mul != 0`,
    /// writes row `p_pos % cap_rows` in the sliding-window ring cache (riding `pc.pos_offset`,
    /// otherwise unused under `USE_PARAMS`) while keeping the absolute `p_pos` for RoPE angles.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub(crate) fn rope_f16_dyn_ring_at(
        &self,
        x: &dyn Buffer,
        params: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        out_base_mul: usize,
        cap_rows: usize,
        freq_factors: Option<&dyn Buffer>,
    ) {
        let mut push = [0u8; 40];
        rope_pc_base(
            &mut push,
            t,
            n_heads,
            hd,
            rope_dim,
            theta,
            cap_rows,
            out_base_mul,
            1,
        );
        push[32..36].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[36..40].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        match freq_factors {
            Some(ff) => {
                let k = self.be.kernel(
                    "rope_f16_dyn_ff_bda",
                    crate::kernels::rope_f16_dyn_ff_bda_spv(),
                    5,
                    40,
                );
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(params),
                        Self::vkb(freqs),
                        Self::vkb(ff),
                        Self::vkb(y),
                    ],
                    1,
                    &push,
                    (t * n_heads) as u32,
                );
            }
            None => {
                let k = self.be.kernel(
                    "rope_f16_dyn_bda",
                    crate::kernels::rope_f16_dyn_bda_spv(),
                    4,
                    40,
                );
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(params),
                        Self::vkb(freqs),
                        Self::vkb(y),
                    ],
                    1,
                    &push,
                    (t * n_heads) as u32,
                );
            }
        }
    }

    /// Static Q8_0-cache twin of [`Self::rope_f16_at`]: writes the planar Q8_0 K cache directly
    /// (`-DQ8_CACHE`), `cap_rows` the cache row capacity for the scales-region base.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn rope_f16_q8_at(
        &self,
        x: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        pos_offset: usize,
        out_base: usize,
        cap_rows: usize,
        freq_factors: Option<&dyn Buffer>,
    ) {
        self.rope_f16_q8_at_step(
            x,
            y,
            y_addr,
            t,
            n_heads,
            hd,
            rope_dim,
            theta,
            freqs,
            pos_offset,
            1,
            out_base,
            cap_rows,
            freq_factors,
        );
    }

    /// Twin of [`Self::rope_f16_q8_at`] with an explicit per-row position increment `pos_stride`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub(crate) fn rope_f16_q8_at_step(
        &self,
        x: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        pos_offset: usize,
        pos_stride: usize,
        out_base: usize,
        cap_rows: usize,
        freq_factors: Option<&dyn Buffer>,
    ) {
        assert_shared_limit("rope_f16_q8_at", "hd", hd, QK_NORM_ROPE_MAX_HD);
        let mut push = [0u8; 44];
        rope_pc_base(
            &mut push, t, n_heads, hd, rope_dim, theta, pos_offset, out_base, pos_stride,
        );
        push[32..36].copy_from_slice(&(cap_rows as u32).to_ne_bytes());
        push[36..40].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[40..44].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        match freq_factors {
            Some(ff) => {
                let k = self.be.kernel_params(
                    "rope_f16_q8_ff_bda",
                    crate::kernels::rope_f16_q8_ff_bda_spv(),
                    4,
                    44,
                    self.wg64_q8_params(),
                );
                self.rounds(om::kv_store(true, infr_core::DType::Q8_0));
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(freqs), Self::vkb(ff), Self::vkb(y)],
                    1,
                    &push,
                    (t * n_heads) as u32,
                );
            }
            None => {
                let k = self.be.kernel_params(
                    "rope_f16_q8_bda",
                    crate::kernels::rope_f16_q8_bda_spv(),
                    3,
                    44,
                    self.wg64_q8_params(),
                );
                self.rounds(om::kv_store(true, infr_core::DType::Q8_0));
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(freqs), Self::vkb(y)],
                    1,
                    &push,
                    (t * n_heads) as u32,
                );
            }
        }
    }

    /// Record-once Q8_0-cache twin of [`Self::rope_f16_dyn_at`]: pos/ring row from `params`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn rope_f16_q8_dyn_at(
        &self,
        x: &dyn Buffer,
        params: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        out_base_mul: usize,
        cap_rows: usize,
        freq_factors: Option<&dyn Buffer>,
    ) {
        assert_shared_limit("rope_f16_q8_dyn_at", "hd", hd, QK_NORM_ROPE_MAX_HD);
        let mut push = [0u8; 44];
        rope_pc_base(
            &mut push,
            t,
            n_heads,
            hd,
            rope_dim,
            theta,
            0,
            out_base_mul,
            1,
        );
        push[32..36].copy_from_slice(&(cap_rows as u32).to_ne_bytes());
        push[36..40].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[40..44].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        match freq_factors {
            Some(ff) => {
                let k = self.be.kernel_params(
                    "rope_f16_q8_dyn_ff_bda",
                    crate::kernels::rope_f16_q8_dyn_ff_bda_spv(),
                    5,
                    44,
                    self.wg64_q8_params(),
                );
                self.rounds(om::kv_store(true, infr_core::DType::Q8_0));
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(params),
                        Self::vkb(freqs),
                        Self::vkb(ff),
                        Self::vkb(y),
                    ],
                    1,
                    &push,
                    (t * n_heads) as u32,
                );
            }
            None => {
                let k = self.be.kernel_params(
                    "rope_f16_q8_dyn_bda",
                    crate::kernels::rope_f16_q8_dyn_bda_spv(),
                    4,
                    44,
                    self.wg64_q8_params(),
                );
                self.rounds(om::kv_store(true, infr_core::DType::Q8_0));
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(params),
                        Self::vkb(freqs),
                        Self::vkb(y),
                    ],
                    1,
                    &push,
                    (t * n_heads) as u32,
                );
            }
        }
    }

    /// Static post-RoPE L2-norm + f16 cache write (Llama4 `Rope → QkNorm → WriteKv`): rotates,
    /// applies the weighted per-head RMSNorm on the f16-rounded values and writes the cache.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn rope_f16_l2norm_at(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        pos_offset: usize,
        out_base: usize,
        eps: f32,
        cap_rows: usize,
        freq_factors: Option<&dyn Buffer>,
    ) {
        self.rope_f16_l2norm_at_step(
            x,
            w,
            y,
            y_addr,
            t,
            n_heads,
            hd,
            rope_dim,
            theta,
            freqs,
            pos_offset,
            1,
            out_base,
            eps,
            cap_rows,
            freq_factors,
        );
    }

    /// Twin of [`Self::rope_f16_l2norm_at`] with an explicit per-row position increment `pos_stride`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub(crate) fn rope_f16_l2norm_at_step(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        pos_offset: usize,
        pos_stride: usize,
        out_base: usize,
        eps: f32,
        cap_rows: usize,
        freq_factors: Option<&dyn Buffer>,
    ) {
        assert_shared_limit("rope_f16_l2norm_at", "hd", hd, QK_NORM_ROPE_MAX_HD);
        let mut push = [0u8; 48];
        rope_pc_base(
            &mut push, t, n_heads, hd, rope_dim, theta, pos_offset, out_base, pos_stride,
        );
        push[32..36].copy_from_slice(&eps.to_ne_bytes());
        push[36..40].copy_from_slice(&(cap_rows as u32).to_ne_bytes());
        push[40..44].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[44..48].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        match freq_factors {
            Some(ff) => {
                let k = self.be.kernel_params(
                    "rope_f16_l2norm_ff_bda",
                    crate::kernels::rope_f16_l2norm_ff_bda_spv(),
                    5,
                    48,
                    self.wg256_params(),
                );
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(w),
                        Self::vkb(freqs),
                        Self::vkb(ff),
                        Self::vkb(y),
                    ],
                    1,
                    &push,
                    (t * n_heads) as u32,
                );
            }
            None => {
                let k = self.be.kernel_params(
                    "rope_f16_l2norm_bda",
                    crate::kernels::rope_f16_l2norm_bda_spv(),
                    4,
                    48,
                    self.wg256_params(),
                );
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(w), Self::vkb(freqs), Self::vkb(y)],
                    1,
                    &push,
                    (t * n_heads) as u32,
                );
            }
        }
    }

    /// Record-once twin of [`Self::rope_f16_l2norm_at`].
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn rope_f16_l2norm_dyn_at(
        &self,
        x: &dyn Buffer,
        params: &dyn Buffer,
        w: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        out_base_mul: usize,
        eps: f32,
        cap_rows: usize,
        freq_factors: Option<&dyn Buffer>,
    ) {
        assert_shared_limit("rope_f16_l2norm_dyn_at", "hd", hd, QK_NORM_ROPE_MAX_HD);
        let mut push = [0u8; 48];
        rope_pc_base(
            &mut push,
            t,
            n_heads,
            hd,
            rope_dim,
            theta,
            0,
            out_base_mul,
            1,
        );
        push[32..36].copy_from_slice(&eps.to_ne_bytes());
        push[36..40].copy_from_slice(&(cap_rows as u32).to_ne_bytes());
        push[40..44].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[44..48].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        match freq_factors {
            Some(ff) => {
                let k = self.be.kernel_params(
                    "rope_f16_l2norm_dyn_ff_bda",
                    crate::kernels::rope_f16_l2norm_dyn_ff_bda_spv(),
                    6,
                    48,
                    self.wg256_params(),
                );
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(params),
                        Self::vkb(w),
                        Self::vkb(freqs),
                        Self::vkb(ff),
                        Self::vkb(y),
                    ],
                    1,
                    &push,
                    (t * n_heads) as u32,
                );
            }
            None => {
                let k = self.be.kernel_params(
                    "rope_f16_l2norm_dyn_bda",
                    crate::kernels::rope_f16_l2norm_dyn_bda_spv(),
                    5,
                    48,
                    self.wg256_params(),
                );
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(params),
                        Self::vkb(w),
                        Self::vkb(freqs),
                        Self::vkb(y),
                    ],
                    1,
                    &push,
                    (t * n_heads) as u32,
                );
            }
        }
    }

    /// Static post-RoPE L2-norm + Q8_0 cache write twin of [`Self::rope_f16_l2norm_at`].
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn rope_f16_l2norm_q8_at(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        pos_offset: usize,
        out_base: usize,
        eps: f32,
        cap_rows: usize,
        freq_factors: Option<&dyn Buffer>,
    ) {
        self.rope_f16_l2norm_q8_at_step(
            x,
            w,
            y,
            y_addr,
            t,
            n_heads,
            hd,
            rope_dim,
            theta,
            freqs,
            pos_offset,
            1,
            out_base,
            eps,
            cap_rows,
            freq_factors,
        );
    }

    /// Twin of [`Self::rope_f16_l2norm_q8_at`] with an explicit per-row position increment
    /// `pos_stride`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub(crate) fn rope_f16_l2norm_q8_at_step(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        pos_offset: usize,
        pos_stride: usize,
        out_base: usize,
        eps: f32,
        cap_rows: usize,
        freq_factors: Option<&dyn Buffer>,
    ) {
        assert_shared_limit("rope_f16_l2norm_q8_at", "hd", hd, QK_NORM_ROPE_MAX_HD);
        let mut push = [0u8; 48];
        rope_pc_base(
            &mut push, t, n_heads, hd, rope_dim, theta, pos_offset, out_base, pos_stride,
        );
        push[32..36].copy_from_slice(&eps.to_ne_bytes());
        push[36..40].copy_from_slice(&(cap_rows as u32).to_ne_bytes());
        push[40..44].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[44..48].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        match freq_factors {
            Some(ff) => {
                let k = self.be.kernel_params(
                    "rope_f16_l2norm_q8_ff_bda",
                    crate::kernels::rope_f16_l2norm_q8_ff_bda_spv(),
                    5,
                    48,
                    self.wg256_q8_params(),
                );
                self.rounds(om::kv_store(true, infr_core::DType::Q8_0));
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(w),
                        Self::vkb(freqs),
                        Self::vkb(ff),
                        Self::vkb(y),
                    ],
                    1,
                    &push,
                    (t * n_heads) as u32,
                );
            }
            None => {
                let k = self.be.kernel_params(
                    "rope_f16_l2norm_q8_bda",
                    crate::kernels::rope_f16_l2norm_q8_bda_spv(),
                    4,
                    48,
                    self.wg256_q8_params(),
                );
                self.rounds(om::kv_store(true, infr_core::DType::Q8_0));
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(w), Self::vkb(freqs), Self::vkb(y)],
                    1,
                    &push,
                    (t * n_heads) as u32,
                );
            }
        }
    }

    /// Record-once twin of [`Self::rope_f16_l2norm_q8_at`].
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn rope_f16_l2norm_q8_dyn_at(
        &self,
        x: &dyn Buffer,
        params: &dyn Buffer,
        w: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        out_base_mul: usize,
        eps: f32,
        cap_rows: usize,
        freq_factors: Option<&dyn Buffer>,
    ) {
        assert_shared_limit("rope_f16_l2norm_q8_dyn_at", "hd", hd, QK_NORM_ROPE_MAX_HD);
        let mut push = [0u8; 48];
        rope_pc_base(
            &mut push,
            t,
            n_heads,
            hd,
            rope_dim,
            theta,
            0,
            out_base_mul,
            1,
        );
        push[32..36].copy_from_slice(&eps.to_ne_bytes());
        push[36..40].copy_from_slice(&(cap_rows as u32).to_ne_bytes());
        push[40..44].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[44..48].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        match freq_factors {
            Some(ff) => {
                let k = self.be.kernel_params(
                    "rope_f16_l2norm_q8_dyn_ff_bda",
                    crate::kernels::rope_f16_l2norm_q8_dyn_ff_bda_spv(),
                    6,
                    48,
                    self.wg256_q8_params(),
                );
                self.rounds(om::kv_store(true, infr_core::DType::Q8_0));
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(params),
                        Self::vkb(w),
                        Self::vkb(freqs),
                        Self::vkb(ff),
                        Self::vkb(y),
                    ],
                    1,
                    &push,
                    (t * n_heads) as u32,
                );
            }
            None => {
                let k = self.be.kernel_params(
                    "rope_f16_l2norm_q8_dyn_bda",
                    crate::kernels::rope_f16_l2norm_q8_dyn_bda_spv(),
                    5,
                    48,
                    self.wg256_q8_params(),
                );
                self.rounds(om::kv_store(true, infr_core::DType::Q8_0));
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(params),
                        Self::vkb(w),
                        Self::vkb(freqs),
                        Self::vkb(y),
                    ],
                    1,
                    &push,
                    (t * n_heads) as u32,
                );
            }
        }
    }
    /// Strided (and/or bias-prologue) static f16 rope. `kernel` selects the prepared build.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn rope_f16_addressed(
        &self,
        kernel: &'static str,
        spv: fn() -> &'static [u32],
        x: &dyn Buffer,
        bias: Option<&dyn Buffer>,
        y: &dyn Buffer,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        pos_offset: usize,
        out_base: usize,
        x_off: usize,
        x_stride: usize,
    ) {
        self.rope_f16_addressed_step(
            kernel, spv, x, bias, y, t, n_heads, hd, rope_dim, theta, freqs, pos_offset, 1,
            out_base, x_off, x_stride,
        );
    }

    /// Twin of [`Self::rope_f16_addressed`] with an explicit per-row position increment
    /// `pos_stride`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub(crate) fn rope_f16_addressed_step(
        &self,
        kernel: &'static str,
        spv: fn() -> &'static [u32],
        x: &dyn Buffer,
        bias: Option<&dyn Buffer>,
        y: &dyn Buffer,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        pos_offset: usize,
        pos_stride: usize,
        out_base: usize,
        x_off: usize,
        x_stride: usize,
    ) {
        let k = self
            .be
            .kernel(kernel, spv(), 3 + usize::from(bias.is_some()), 40);
        let mut push = [0u8; 40];
        rope_pc_base(
            &mut push, t, n_heads, hd, rope_dim, theta, pos_offset, out_base, pos_stride,
        );
        push[32..36].copy_from_slice(&(x_off as u32).to_ne_bytes());
        push[36..40].copy_from_slice(&(x_stride as u32).to_ne_bytes());
        let mut bind: Vec<&dyn Buffer> = vec![x];
        if let Some(b) = bias {
            bind.push(b);
        }
        bind.push(freqs);
        bind.push(y);
        self.rounds(Rounds::F16);
        self.dispatch_wide(
            k,
            &bind.iter().map(|b| Self::vkb(*b)).collect::<Vec<_>>(),
            1,
            &push,
            (t * n_heads) as u32,
        );
    }

    /// Strided/bias f16 rope writing `y_addr` by device address (KV cache write). `cap_rows > 0`
    /// selects the planar-Q8 cache build (which takes the cache row capacity and the Q8 rounds).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn rope_f16_addressed_at(
        &self,
        kernel: &'static str,
        spv: fn() -> &'static [u32],
        x: &dyn Buffer,
        bias: Option<&dyn Buffer>,
        y: &dyn Buffer,
        y_addr: u64,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        pos_offset: usize,
        out_base: usize,
        x_off: usize,
        x_stride: usize,
        cap_rows: usize,
    ) {
        self.rope_f16_addressed_at_step(
            kernel, spv, x, bias, y, y_addr, t, n_heads, hd, rope_dim, theta, freqs, pos_offset, 1,
            out_base, x_off, x_stride, cap_rows,
        );
    }

    /// Twin of [`Self::rope_f16_addressed_at`] with an explicit per-row position increment
    /// `pos_stride`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub(crate) fn rope_f16_addressed_at_step(
        &self,
        kernel: &'static str,
        spv: fn() -> &'static [u32],
        x: &dyn Buffer,
        bias: Option<&dyn Buffer>,
        y: &dyn Buffer,
        y_addr: u64,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        pos_offset: usize,
        pos_stride: usize,
        out_base: usize,
        x_off: usize,
        x_stride: usize,
        cap_rows: usize,
    ) {
        let q8 = cap_rows != 0;
        if q8 {
            // `-DQ8_CACHE` pulls in `kv_q8_store.glsl` -> `wave64.glsl`: pin wave32 on wave64
            // GPUs and bound the shared staging, like `rope_f16_q8_at`.
            assert_shared_limit("rope_f16_addressed_at", "hd", hd, QK_NORM_ROPE_MAX_HD);
        }
        let size: usize = if q8 { 52 } else { 48 };
        let n_buf = 3 + usize::from(bias.is_some());
        let k = if q8 {
            self.be
                .kernel_params(kernel, spv(), n_buf, size as u32, self.wg64_q8_params())
        } else {
            self.be.kernel(kernel, spv(), n_buf, size as u32)
        };
        let mut push = [0u8; 52];
        rope_pc_base(
            &mut push, t, n_heads, hd, rope_dim, theta, pos_offset, out_base, pos_stride,
        );
        push[32..36].copy_from_slice(&(x_off as u32).to_ne_bytes());
        push[36..40].copy_from_slice(&(x_stride as u32).to_ne_bytes());
        if q8 {
            push[40..44].copy_from_slice(&(cap_rows as u32).to_ne_bytes());
        }
        let aoff = size - 8;
        push[aoff..aoff + 4].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[aoff + 4..aoff + 8].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        let mut bind: Vec<&dyn Buffer> = vec![x];
        if let Some(b) = bias {
            bind.push(b);
        }
        bind.push(freqs);
        bind.push(y);
        self.rounds(if q8 {
            om::kv_store(true, infr_core::DType::Q8_0)
        } else {
            Rounds::F16
        });
        self.dispatch_wide(
            k,
            &bind.iter().map(|b| Self::vkb(*b)).collect::<Vec<_>>(),
            1,
            &push[..size],
            (t * n_heads) as u32,
        );
    }

    /// Record-once strided/bias f16 rope (bound output or KV address). Same build selection as
    /// [`Self::rope_f16_addressed_at`] with `out_base_mul` and the params SSBO.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn rope_f16_addressed_dyn(
        &self,
        kernel: &'static str,
        spv: fn() -> &'static [u32],
        x: &dyn Buffer,
        params: &dyn Buffer,
        bias: Option<&dyn Buffer>,
        y: &dyn Buffer,
        y_addr: Option<u64>,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        out_base_mul: usize,
        x_off: usize,
        x_stride: usize,
        cap_rows: usize,
    ) {
        self.rope_f16_addressed_dyn_ring(
            kernel,
            spv,
            x,
            params,
            bias,
            y,
            y_addr,
            t,
            n_heads,
            hd,
            rope_dim,
            theta,
            freqs,
            out_base_mul,
            x_off,
            x_stride,
            cap_rows,
            0,
        );
    }

    /// Ring-capable twin of [`Self::rope_f16_addressed_dyn`]: `ring_cap_rows > 0` wraps f16
    /// ring-cache writes via `p_pos % ring_cap_rows` (riding `pc.pos_offset`) without enabling
    /// the Q8 path (`cap_rows != 0`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub(crate) fn rope_f16_addressed_dyn_ring(
        &self,
        kernel: &'static str,
        spv: fn() -> &'static [u32],
        x: &dyn Buffer,
        params: &dyn Buffer,
        bias: Option<&dyn Buffer>,
        y: &dyn Buffer,
        y_addr: Option<u64>,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        out_base_mul: usize,
        x_off: usize,
        x_stride: usize,
        cap_rows: usize,
        ring_cap_rows: usize,
    ) {
        let q8 = cap_rows != 0;
        if q8 {
            // `-DQ8_CACHE` pulls in `kv_q8_store.glsl` -> `wave64.glsl`: pin wave32 on wave64
            // GPUs and bound the shared staging, like `rope_f16_q8_dyn_at`.
            assert_shared_limit("rope_f16_addressed_dyn", "hd", hd, QK_NORM_ROPE_MAX_HD);
        }
        let size: usize = if q8 {
            52
        } else if y_addr.is_some() {
            48
        } else {
            40
        };
        let n_buf = 4 + usize::from(bias.is_some());
        let k = if q8 {
            self.be
                .kernel_params(kernel, spv(), n_buf, size as u32, self.wg64_q8_params())
        } else {
            self.be.kernel(kernel, spv(), n_buf, size as u32)
        };
        let mut push = [0u8; 52];
        rope_pc_base(
            &mut push,
            t,
            n_heads,
            hd,
            rope_dim,
            theta,
            if q8 { 0 } else { ring_cap_rows },
            out_base_mul,
            1,
        );
        push[32..36].copy_from_slice(&(x_off as u32).to_ne_bytes());
        push[36..40].copy_from_slice(&(x_stride as u32).to_ne_bytes());
        if q8 {
            push[40..44].copy_from_slice(&(cap_rows as u32).to_ne_bytes());
        }
        if let Some(a) = y_addr {
            let aoff = size - 8;
            push[aoff..aoff + 4].copy_from_slice(&(a as u32).to_ne_bytes());
            push[aoff + 4..aoff + 8].copy_from_slice(&((a >> 32) as u32).to_ne_bytes());
        }
        let mut bind: Vec<&dyn Buffer> = vec![x, params];
        if let Some(b) = bias {
            bind.push(b);
        }
        bind.push(freqs);
        bind.push(y);
        self.rounds(if q8 {
            om::kv_store(true, infr_core::DType::Q8_0)
        } else {
            Rounds::F16
        });
        self.dispatch_wide(
            k,
            &bind.iter().map(|b| Self::vkb(*b)).collect::<Vec<_>>(),
            1,
            &push[..size],
            (t * n_heads) as u32,
        );
    }
}
