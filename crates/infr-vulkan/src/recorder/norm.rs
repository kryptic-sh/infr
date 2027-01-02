//! The `Recorder`'s norms: RMS and layer norms, and softmax.

use super::*;

/// Workgroups for a fused Q8 norm launch: the WIDE decode build splits pass 2 into one workgroup
/// per 1024-element shard (`rmsnorm.comp`/`add_rmsnorm.comp` derive `ceil(dim / 1024)` from
/// `pc.dim`), so each subgroup runs `exact_div` once for any `dim`; the 256-thread multi-row
/// build keeps one workgroup per row. Saturating on the product so an oversized launch cannot
/// wrap to a smaller grid.
fn q8_grid(rows: usize, dim: usize, wide: bool) -> u32 {
    if wide {
        (rows as u32).saturating_mul(dim.div_ceil(1024) as u32)
    } else {
        rows as u32
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// Per-token 8-bit absmax activation rounding (`act_quant.comp`, `Op::ActQuant`):
    /// `amax = max(max_i |x[r, i]|, 1e-5)`, `scale = 127.0 / amax`,
    /// `y[r, i] = clamp(roundEven(x[r, i] * scale), -128.0, 127.0) / scale`.
    /// Safe in place (`y == x`). Single-row wide inputs (`rows == 1 && dim >= 2048 && dim % 4 == 0`)
    /// take the 1024-thread vec4 `-DWIDE` twin when device limits admit it.
    pub fn act_quant(&self, x: &dyn Buffer, y: &dyn Buffer, rows: usize, dim: usize) {
        let wide_params = self.wg1024_params();
        let wide = rows == 1
            && self.be.tuning().rmsnorm_wide
            && dim >= self.be.tuning().rmsnorm_wide_min_dim
            && dim.is_multiple_of(4)
            && self.be.admits(
                crate::kernels::act_quant_wide_spv(),
                crate::spec::Shape::Params(wide_params),
            );
        let k = if wide {
            self.be.kernel_params(
                "act_quant_wide",
                crate::kernels::act_quant_wide_spv(),
                2,
                8,
                wide_params,
            )
        } else {
            self.be.kernel_params(
                "act_quant",
                crate::kernels::act_quant_spv(),
                2,
                8,
                self.wg256_params(),
            )
        };
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        self.neutral();
        self.dispatch_wide(k, &[Self::vkb(x), Self::vkb(y)], 1, &push, rows as u32);
    }

    /// Fused RMSNorm + in-place add: `dst[r*..] = (dst[r*..] + rmsnorm(x)[r*..] * w) * scale`.
    /// One workgroup per row. Replaces the RmsNorm + Add dispatch pair (E2B per-layer
    /// projection tail) and absorbs an end-of-layer scalar `scale` into the same dispatch.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn rmsnorm_add(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        dst: &dyn Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
        scale: f32,
    ) {
        let k = self.be.kernel_params(
            "rmsnorm_add",
            crate::kernels::rmsnorm_add_spv(),
            3,
            16,
            self.wg256_params(),
        );
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        push[12..16].copy_from_slice(&scale.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(w), Self::vkb(dst)],
            1,
            &push,
            rows as u32,
        );
    }

    /// Fused pre-norm residual add + RMSNorm: `res = a + b`, `y = rmsnorm(a + b) * w` (the fused
    /// `Op::Add` + `Op::RmsNorm` pair). One workgroup per row. `res` may alias `a` or `b`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn add_rmsnorm(
        &self,
        a: &dyn Buffer,
        b: &dyn Buffer,
        w: &dyn Buffer,
        residual: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        let wide_params = self.wg1024_params();
        let wide = rows == 1
            && self.be.tuning().rmsnorm_wide
            && dim >= self.be.tuning().rmsnorm_wide_min_dim
            && dim.is_multiple_of(4)
            && self.be.admits(
                crate::kernels::add_rmsnorm_wide_spv(),
                crate::spec::Shape::Params(wide_params),
            );
        let k = if wide {
            self.be.kernel_params(
                "add_rmsnorm_wide",
                crate::kernels::add_rmsnorm_wide_spv(),
                5,
                12,
                wide_params,
            )
        } else {
            self.be.kernel_params(
                "add_rmsnorm",
                crate::kernels::add_rmsnorm_spv(),
                5,
                12,
                self.wg256_params(),
            )
        };
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[
                Self::vkb(a),
                Self::vkb(b),
                Self::vkb(w),
                Self::vkb(residual),
                Self::vkb(y),
            ],
            2,
            &push,
            rows as u32,
        );
    }

    /// Fused pre-norm residual add + RMSNorm + `quant_q8`: writes the residual `a + b`, f32 `y`
    /// and the int8 activation blocks `(qa, dact, sact)` in one dispatch (`add_rmsnorm.comp`'s
    /// `-DQ8` and `-DWIDE -DQ8` builds), bit-identical to `add` + the matching-width `rmsnorm` /
    /// `rmsnorm_wide` + `quant_q8`. The WIDE decode build shards pass 2 across workgroups past
    /// 1024 elements via `q8_grid`, but only when `residual` and `y` are disjoint from `a`/`b`; an
    /// aliased launch past `dim = 1024` uses the non-wide single-workgroup build instead (at
    /// `dim <= 1024`, `split == 1`, so the wide build stays safe). Caller guarantees
    /// `dim > 0 && dim % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn add_rmsnorm_q8(
        &self,
        a: &dyn Buffer,
        b: &dyn Buffer,
        w: &dyn Buffer,
        residual: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        let wide_params = self.wg1024_params();
        // Sharded pass 2 (dim > 1024) reads the full row in every shard while other shards write
        // `residual`/`y`, so aliasing any of them against `a`/`b` races; fall back to the non-wide
        // single-workgroup build there. At dim <= 1024 `split == 1`, so the wide build is safe.
        let non_aliased = !(crate::buffer::buffers_overlap(a, residual)
            || crate::buffer::buffers_overlap(b, residual)
            || crate::buffer::buffers_overlap(a, y)
            || crate::buffer::buffers_overlap(b, y));
        let wide = rows == 1
            && self.be.tuning().rmsnorm_wide
            && dim >= self.be.tuning().rmsnorm_wide_min_dim
            && dim.is_multiple_of(4)
            && (dim <= 1024 || non_aliased)
            && self.be.admits(
                crate::kernels::add_rmsnorm_wide_q8_spv(),
                crate::spec::Shape::Params(wide_params),
            );
        let k = if wide {
            self.be.kernel_params(
                "add_rmsnorm_wide_q8",
                crate::kernels::add_rmsnorm_wide_q8_spv(),
                8,
                12,
                wide_params,
            )
        } else {
            self.be.kernel_params(
                "add_rmsnorm_q8",
                crate::kernels::add_rmsnorm_q8_spv(),
                8,
                12,
                self.wg256_params(),
            )
        };
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        self.rounds_tail(
            Rounds::ActInt8(Q8_PLAIN),
            Outputs {
                full: 2,
                rounded: 3,
            },
        );
        self.dispatch_wide(
            k,
            &[
                Self::vkb(a),
                Self::vkb(b),
                Self::vkb(w),
                Self::vkb(residual),
                Self::vkb(y),
                Self::vkb(qa),
                Self::vkb(dact),
                Self::vkb(sact),
            ],
            5,
            &push,
            q8_grid(rows, dim, wide),
        );
    }

    /// Fused prefill Add + RMSNorm + two-code `quant_q8_lo` (`add_rmsnorm.comp`'s
    /// `-DQ8 -DACT_LO` build): writes `residual = a + b`, `y = rmsnorm(residual) * w`, and
    /// `(qa, dact, sact, qlo, slo)` bit-identical to [`Self::add_rmsnorm`] followed by
    /// [`Self::quant_q8_lo`]. Caller guarantees `dim > 0 && dim % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn add_rmsnorm_q8_lo(
        &self,
        a: &dyn Buffer,
        b: &dyn Buffer,
        w: &dyn Buffer,
        residual: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        qlo: &dyn Buffer,
        slo: &dyn Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        let k = self.be.kernel_params(
            "add_rmsnorm_q8_lo",
            crate::kernels::add_rmsnorm_q8_lo_spv(),
            10,
            12,
            self.wg256_q8_params(),
        );
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        self.rounds_tail(
            Rounds::ActInt8(Q8_TWO_CODE),
            Outputs {
                full: 2,
                rounded: 5,
            },
        );
        self.dispatch_wide(
            k,
            &[
                Self::vkb(a),
                Self::vkb(b),
                Self::vkb(w),
                Self::vkb(residual),
                Self::vkb(y),
                Self::vkb(qa),
                Self::vkb(dact),
                Self::vkb(sact),
                Self::vkb(qlo),
                Self::vkb(slo),
            ],
            7,
            &push,
            rows as u32,
        );
    }

    pub fn rmsnorm(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        // 256-thread subgroup kernel (requiredSubgroupSize=32): more load/store parallelism and a
        // single barrier vs the 64-thread WGSL shared-tree. ~2.6× faster as a kernel.
        //
        // DECODE (rows==1) takes the -DWIDE twin instead. The kernel is one-workgroup-per-row, so
        // rows==1 is a SINGLE workgroup: at 256 threads that is 8 wave32s on one WGP with a ~21 KB
        // row, i.e. memory-LATENCY bound with barely any requests in flight. Profiled on
        // gemma-4-31B (dim 5376) it cost 10.5 us/dispatch — vs ~1.2 us for `add` over the SAME
        // vector, which fans out to dim/64 workgroups — and 301 dispatches/token made it 8.9% of
        // ALL decode GPU time. WIDE keeps the one workgroup (the reduction can't be split without a
        // second dispatch) but runs it 1024-wide with vec4 loads: 4x the waves x 4x the bytes per
        // request. Gate is exactly the decode hidden-norm shape — prefill (rows>1) already fills
        // the GPU with row-workgroups, and the per-head Q/K/V norms (rows=n_head, small dim) would
        // just idle 3/4 of the lanes, so both keep the 256-thread build. A device whose compute
        // limits cannot hold the 1024-wide workgroup decodes on the 256-thread build too: same
        // bindings, same push block, same result.
        // The width both builds ask for; the check below is told it, as the build is.
        let wide_params = self.wg1024_params();
        let wide = rows == 1
            && self.be.tuning().rmsnorm_wide
            && dim >= self.be.tuning().rmsnorm_wide_min_dim
            && dim.is_multiple_of(4)
            && self.be.admits(
                crate::kernels::rmsnorm_wide_spv(),
                crate::spec::Shape::Params(wide_params),
            );
        let k = if wide {
            self.be.kernel_params(
                "rmsnorm_wide",
                crate::kernels::rmsnorm_wide_spv(),
                3,
                12,
                wide_params,
            )
        } else {
            self.be.kernel_params(
                "rmsnorm",
                crate::kernels::rmsnorm_spv(),
                3,
                12,
                self.wg256_params(),
            )
        };
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(w), Self::vkb(y)],
            1,
            &push,
            rows as u32, // one workgroup per row (cooperative reduction)
        );
    }

    /// Fused RMSNorm + in-place `ActQuant`: writes `y = x * scale * w` into `dst` and then the
    /// per-row 8-bit absmax rounding `exact_div(clamp(roundEven(y * qscale), -128, 127), qscale)`
    /// in the same dispatch (`rmsnorm.comp`'s -DACT_QUANT and -DWIDE -DACT_QUANT builds),
    /// bit-identical to [`Self::rmsnorm`] followed by [`Self::act_quant`]. `x` may alias `dst`.
    pub fn rmsnorm_act_quant(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        dst: &dyn Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        let wide_params = self.wg1024_params();
        let wide = rows == 1
            && self.be.tuning().rmsnorm_wide
            && dim >= self.be.tuning().rmsnorm_wide_min_dim
            && dim.is_multiple_of(4)
            && self.be.admits(
                crate::kernels::rmsnorm_act_quant_wide_spv(),
                crate::spec::Shape::Params(wide_params),
            );
        let k = if wide {
            self.be.kernel_params(
                "rmsnorm_act_quant_wide",
                crate::kernels::rmsnorm_act_quant_wide_spv(),
                3,
                12,
                wide_params,
            )
        } else {
            self.be.kernel_params(
                "rmsnorm_act_quant",
                crate::kernels::rmsnorm_act_quant_spv(),
                3,
                12,
                self.wg256_params(),
            )
        };
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(w), Self::vkb(dst)],
            1,
            &push,
            rows as u32,
        );
    }

    /// Fused decode RMSNorm + `quant_q8`: writes both `y` (f32) and the int8 activation blocks
    /// `(qa, dact, sact)` in one dispatch (`rmsnorm.comp`'s `-DQ8` and `-DWIDE -DQ8` builds).
    /// Bit-identical to the matching-width `rmsnorm` / `rmsnorm_wide` followed by
    /// [`Self::quant_q8`], and `(qa, dact, sact)` is always bit-identical to `quant_q8(y)`. The
    /// WIDE decode build shards pass 2 across workgroups past 1024 elements via `q8_grid`, but
    /// only when `y` does not overlap `x`; an aliased launch past `dim = 1024` uses the non-wide
    /// single-workgroup build instead (at `dim <= 1024`, `split == 1`, so the wide build stays
    /// safe). Caller guarantees `dim > 0 && dim % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn rmsnorm_q8(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        let wide_params = self.wg1024_params();
        // Gate the 1024-thread wide build on the same `rmsnorm_wide_min_dim` threshold as
        // `rmsnorm` so pass-1 sums execute in the same order and `y` stays bit-identical when
        // toggling `rmsnorm.fuse_q8`. Sharded pass 2 (dim > 1024) reads the full row in every
        // shard while other shards write `y`, so an aliased `y`/`x` falls back to the non-wide
        // single-workgroup build. At dim <= 1024 `split == 1`, so the wide build is safe.
        let wide = rows == 1
            && self.be.tuning().rmsnorm_wide
            && dim >= self.be.tuning().rmsnorm_wide_min_dim
            && dim.is_multiple_of(4)
            && (dim <= 1024 || !crate::buffer::buffers_overlap(x, y))
            && self.be.admits(
                crate::kernels::rmsnorm_wide_q8_spv(),
                crate::spec::Shape::Params(wide_params),
            );
        let k = if wide {
            self.be.kernel_params(
                "rmsnorm_wide_q8",
                crate::kernels::rmsnorm_wide_q8_spv(),
                6,
                12,
                wide_params,
            )
        } else {
            self.be.kernel_params(
                "rmsnorm_q8",
                crate::kernels::rmsnorm_q8_spv(),
                6,
                12,
                self.wg256_params(),
            )
        };
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        self.rounds_tail(Rounds::ActInt8(Q8_PLAIN), Outputs::RESULT_THEN_Q8);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(x),
                Self::vkb(w),
                Self::vkb(y),
                Self::vkb(qa),
                Self::vkb(dact),
                Self::vkb(sact),
            ],
            4,
            &push,
            q8_grid(rows, dim, wide),
        );
    }

    /// Fused prefill RMSNorm + two-code `quant_q8_lo` (`rmsnorm.comp`'s `-DQ8 -DACT_LO` build):
    /// writes `y` and `(qa, dact, sact, qlo, slo)` bit-identical to [`Self::rmsnorm`] followed by
    /// [`Self::quant_q8_lo`]. Caller guarantees `dim > 0 && dim % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn rmsnorm_q8_lo(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        qlo: &dyn Buffer,
        slo: &dyn Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        let k = self.be.kernel_params(
            "rmsnorm_q8_lo",
            crate::kernels::rmsnorm_q8_lo_spv(),
            8,
            12,
            self.wg256_q8_params(),
        );
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        self.rounds_tail(Rounds::ActInt8(Q8_TWO_CODE), Outputs::RESULT_THEN_Q8_LO);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(x),
                Self::vkb(w),
                Self::vkb(y),
                Self::vkb(qa),
                Self::vkb(dact),
                Self::vkb(sact),
                Self::vkb(qlo),
                Self::vkb(slo),
            ],
            6,
            &push,
            rows as u32,
        );
    }

    /// WEIGHTLESS RMSNorm: `y[i] = x[i] * inversesqrt(mean(x²) + eps)`, one workgroup per row
    /// (`rmsnorm.comp`'s -DNO_WEIGHT build) — `Op::QkNorm { weight: None }`, deepseek4's bare
    /// per-head `ggml_rms_norm` on Q. Same reduction as [`Self::rmsnorm`], one binding fewer.
    pub fn rmsnorm_nw(&self, x: &dyn Buffer, y: &dyn Buffer, rows: usize, dim: usize, eps: f32) {
        let k = self.be.kernel_params(
            "rmsnorm_nw",
            crate::kernels::rmsnorm_nw_spv(),
            2,
            12,
            self.wg256_params(),
        );
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            rows as u32, // one workgroup per row (cooperative reduction)
        );
    }

    /// Fused per-head RMSNorm + KV cache write (`rmsnorm.comp`'s -DKV_WRITE f16 build): writes the
    /// f16 cache by device address at the row this (batch, head) owns. `rows` is `batch * nheads`;
    /// `out_base` is the starting cache row (ring-modded by the adapter) and `cap_rows` the cache
    /// row capacity.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn rmsnorm_kv_f16_at(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        rows: usize,
        nheads: usize,
        dim: usize,
        eps: f32,
        out_base: usize,
        cap_rows: usize,
    ) {
        let k = self.be.kernel_params(
            "rmsnorm_kv_f16_bda",
            crate::kernels::rmsnorm_kv_f16_bda_spv(),
            3,
            32,
            self.wg256_params(),
        );
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        push[12..16].copy_from_slice(&(nheads as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(out_base as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(cap_rows as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        self.rounds(om::kv_store(false, infr_core::DType::F16));
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(w), Self::vkb(y)],
            1,
            &push,
            rows as u32,
        );
    }

    /// Record-once twin of [`Self::rmsnorm_kv_f16_at`]: `params` carries the position and the write
    /// row wraps by `cap_rows`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn rmsnorm_kv_f16_dyn_at(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        params: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        rows: usize,
        nheads: usize,
        dim: usize,
        eps: f32,
        cap_rows: usize,
    ) {
        let k = self.be.kernel_params(
            "rmsnorm_kv_f16_dyn_bda",
            crate::kernels::rmsnorm_kv_f16_dyn_bda_spv(),
            4,
            32,
            self.wg256_params(),
        );
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        push[12..16].copy_from_slice(&(nheads as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(cap_rows as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        self.rounds(om::kv_store(false, infr_core::DType::F16));
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(w), Self::vkb(params), Self::vkb(y)],
            1,
            &push,
            rows as u32,
        );
    }

    /// Q8_0-cache twin of [`Self::rmsnorm_kv_f16_at`]: writes the planar Q8_0 cache blocks directly.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn rmsnorm_kv_q8_at(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        rows: usize,
        nheads: usize,
        dim: usize,
        eps: f32,
        out_base: usize,
        cap_rows: usize,
    ) {
        let k = self.be.kernel_params(
            "rmsnorm_kv_q8_bda",
            crate::kernels::rmsnorm_kv_q8_bda_spv(),
            3,
            32,
            self.wg256_params(),
        );
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        push[12..16].copy_from_slice(&(nheads as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(out_base as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(cap_rows as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        self.rounds(om::kv_store(false, infr_core::DType::Q8_0));
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(w), Self::vkb(y)],
            1,
            &push,
            rows as u32,
        );
    }

    /// Record-once twin of [`Self::rmsnorm_kv_q8_at`].
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn rmsnorm_kv_q8_dyn_at(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        params: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        rows: usize,
        nheads: usize,
        dim: usize,
        eps: f32,
        cap_rows: usize,
    ) {
        let k = self.be.kernel_params(
            "rmsnorm_kv_q8_dyn_bda",
            crate::kernels::rmsnorm_kv_q8_dyn_bda_spv(),
            4,
            32,
            self.wg256_params(),
        );
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        push[12..16].copy_from_slice(&(nheads as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(cap_rows as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        self.rounds(om::kv_store(false, infr_core::DType::Q8_0));
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(w), Self::vkb(params), Self::vkb(y)],
            1,
            &push,
            rows as u32,
        );
    }

    /// Mean-centred LayerNorm: `y[i] = (x[i] - mean) * inversesqrt(var + eps) * w[i] + b[i]` per
    /// row (`layernorm.comp`, `Op::LayerNorm`) — deepseek32's `indexer_k_norm`, the only non-RMS
    /// norm in the family. One workgroup per row, like [`Self::rmsnorm`], but two cooperative
    /// reductions instead of one (the mean has to land before the variance sum can start).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn layernorm(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        b: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        let k = self.be.kernel_params(
            "layernorm",
            crate::kernels::layernorm_spv(),
            4,
            12,
            self.wg256_params(),
        );
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        self.neutral();
        self.dispatch(
            k,
            &[Self::vkb(x), Self::vkb(w), Self::vkb(b), Self::vkb(y)],
            1,
            &push,
            rows as u32, // one workgroup per row (cooperative reduction)
        );
    }

    /// Like [`Self::rmsnorm`], but `x`/`y` are f16 instead of f32 (`rmsnorm.comp`'s -DF16IO build)
    /// — llama4's post-rope weightless Q/K L2-norm (`Op::QkNorm` in-place on the f16 rope scratch,
    /// `x == dst`). `w` stays f32 either way.
    pub fn rmsnorm_f16(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        let k = self.be.kernel_params(
            "rmsnorm_f16",
            crate::kernels::rmsnorm_f16_spv(),
            3,
            12,
            self.wg256_params(),
        );
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        self.rounds(Rounds::F16);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(w), Self::vkb(y)],
            1,
            &push,
            rows as u32,
        );
    }

    /// Fused per-head RMSNorm + SiLU gate multiply: `y[i] = rmsnorm(x)[i] * silu(z[i])`, one
    /// workgroup per (row, head) — `rmsnorm.comp`'s -DGATE build (`Op::GatedRmsNorm`, qwen35
    /// DeltaNet z-gate). Same reduction as `rmsnorm`; `z` must be the SAME shape/layout as `x`
    /// (`rows*dim` flat, indexed identically — see `Op::GatedRmsNorm`'s doc). Removes the
    /// read-after-write barrier a separate `rmsnorm`→`silu_mul` pair would need (GatedAct reading
    /// QkNorm's freshly-written output).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn rmsnorm_gate(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        z: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        let k = self.be.kernel_params(
            "rmsnorm_gate",
            crate::kernels::rmsnorm_gate_spv(),
            4,
            12,
            self.wg256_params(),
        );
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        // Binding order MUST be x, w, z, y (matches the shader's -DGATE layout) — `y` last so the
        // hazard tracker's `n_out=1` marks only the true output as written (see the shader's doc).
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(w), Self::vkb(z), Self::vkb(y)],
            1,
            &push,
            rows as u32, // one workgroup per row (cooperative reduction)
        );
    }

    /// Fused per-head decode RMSNorm + SiLU gate multiply + `quant_q8`: writes both `y` (f32) and
    /// the int8 activation blocks `(qa, dact, sact)` in one dispatch (`rmsnorm.comp`'s
    /// `-DGATE -DQ8` build). Bit-identical to [`Self::rmsnorm_gate`] followed by
    /// [`Self::quant_q8`] on the flattened `[1, rows * dim]` buffer.
    /// Caller guarantees `dim > 0 && dim % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn rmsnorm_gate_q8(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        z: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        let k = self.be.kernel_params(
            "rmsnorm_gate_q8",
            crate::kernels::rmsnorm_gate_q8_spv(),
            7,
            12,
            self.wg256_params(),
        );
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        // Binding order MUST be x, w, z, y, qa, dact, sact (matches the shader's -DGATE -DQ8
        // layout) so the hazard tracker's `n_out=4` marks the four outputs as written.
        self.rounds_tail(Rounds::ActInt8(Q8_PLAIN), Outputs::RESULT_THEN_Q8);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(x),
                Self::vkb(w),
                Self::vkb(z),
                Self::vkb(y),
                Self::vkb(qa),
                Self::vkb(dact),
                Self::vkb(sact),
            ],
            4,
            &push,
            rows as u32,
        );
    }

    /// Fused prefill per-head RMSNorm + SiLU z-gate + two-code `quant_q8_lo` (`rmsnorm.comp`'s
    /// `-DGATE -DQ8 -DACT_LO` build): bit-identical to [`Self::rmsnorm_gate`] followed by
    /// [`Self::quant_q8_lo`]. Caller guarantees `dim > 0 && dim % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn rmsnorm_gate_q8_lo(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        z: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        qlo: &dyn Buffer,
        slo: &dyn Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        let k = self.be.kernel_params(
            "rmsnorm_gate_q8_lo",
            crate::kernels::rmsnorm_gate_q8_lo_spv(),
            9,
            12,
            self.wg256_q8_params(),
        );
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        self.rounds_tail(Rounds::ActInt8(Q8_TWO_CODE), Outputs::RESULT_THEN_Q8_LO);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(x),
                Self::vkb(w),
                Self::vkb(z),
                Self::vkb(y),
                Self::vkb(qa),
                Self::vkb(dact),
                Self::vkb(sact),
                Self::vkb(qlo),
                Self::vkb(slo),
            ],
            6,
            &push,
            rows as u32,
        );
    }

    /// Row-wise softmax: `y[r,:] = softmax(x[r,:] * scale)` over `dim` columns, one workgroup per
    /// row (diffusion-gemma's in-graph self-conditioning — see docs/models/diffusion-gemma.md's Phase-B
    /// and the reference's `dg_canvas_embed`). Same 256-thread subgroup-reduction shape as
    /// `rmsnorm` — `dim` here is the vocab, so the cooperative reduction matters just as much.
    pub fn softmax(&self, x: &dyn Buffer, y: &dyn Buffer, rows: usize, dim: usize, scale: f32) {
        let k = self.be.kernel_params(
            "softmax",
            crate::kernels::softmax_spv(),
            2,
            12,
            self.wg256_params(),
        );
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&scale.to_ne_bytes());
        self.neutral();
        self.dispatch(k, &[Self::vkb(x), Self::vkb(y)], 1, &push, rows as u32);
    }

    /// Like [`Self::softmax`], but the scale comes from `scale_buf[0]` (a 1-element device buffer,
    /// host-updated via a tiny 4-byte `upload` between calls) instead of a push constant — the
    /// DiffusionGemma denoise self-conditioning path uses this to vary the softmax temperature
    /// every step on a plan compiled/cached ONCE (see `Op::Softmax::scale_buf`'s doc and
    /// docs/models/diffusion-gemma.md's Phase-B). `USE_SCALE_BUF`-compiled variant of the same shader.
    pub fn softmax_dyn(
        &self,
        x: &dyn Buffer,
        scale_buf: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        dim: usize,
    ) {
        let k = self.be.kernel_params(
            "softmax_dyn",
            crate::kernels::softmax_dyn_spv(),
            3,
            8,
            self.wg256_params(),
        );
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        self.neutral();
        self.dispatch(
            k,
            &[Self::vkb(x), Self::vkb(scale_buf), Self::vkb(y)],
            1,
            &push,
            rows as u32,
        );
    }
}
