//! The `Recorder`'s K-quant linear layers: the fp32 fma and 1-warp GEMVs, the experimental
//! int8-activation warp GEMVs, and their multi-row forms.

use super::*;

/// A resident weight's address, for the buffer forms of the K-quant GEMVs.
fn kq_weight_addr(w: &dyn Buffer) -> u64 {
    w.device_addr()
        .expect("resident-BDA weight: a K-quant GEMV requires a u64 BDA device address")
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// Decode (m=1) K-quant GEMV on f32 activations (`native_gemv_kq_fma.comp`): `y = x·Wᵀ`, or
    /// `y = residual + x·Wᵀ` with `residual`. Q4_K/Q6_K, `in_f % 256 == 0`, `w_base % 256 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn linear_kq_fma(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        w_base: usize,
        x: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
    ) {
        let addr = kq_weight_addr(w);
        self.linear_kq_fma_at(dtype, addr, w_base, x, residual, y, in_f, out_f);
    }

    /// [`Self::linear_kq_fma`] on a weight at the 64-bit address `arena_addr`: a resident
    /// weight's BDA, or a streamed slot's.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn linear_kq_fma_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        x: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
    ) {
        let nr = self.kq_fma_gemv_rows(in_f, out_f);
        self.linear_kq_fma_nr_at(dtype, arena_addr, w_base, x, residual, y, in_f, out_f, nr);
    }

    /// Rows per workgroup for [`Self::linear_kq_fma`] on this device: the rule in `choose`'s
    /// `kq_fma_gemv_rows` applied to this backend's tuning and compute units.
    pub fn kq_fma_gemv_rows(&self, in_f: usize, out_f: usize) -> usize {
        kq_fma_gemv_rows(
            self.tuning(),
            self.be.caps().compute_units as usize,
            in_f,
            out_f,
        )
    }

    /// [`Self::linear_kq_fma`] at an explicit `nr` (4 or 8) rows per workgroup.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn linear_kq_fma_nr(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        w_base: usize,
        x: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        nr: usize,
    ) {
        let addr = kq_weight_addr(w);
        self.linear_kq_fma_nr_at(dtype, addr, w_base, x, residual, y, in_f, out_f, nr);
    }

    /// [`Self::linear_kq_fma_nr`] on a weight at the 64-bit address `arena_addr`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    fn linear_kq_fma_nr_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        x: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        nr: usize,
    ) {
        let (name, spv) = crate::kernels::native_gemv_kq_fma_spv(dtype, residual.is_some(), nr)
            .expect("linear_kq_fma: dtype/nr gated by native_gemv_kq_fma_spv");
        if !self.block_align_fits(name, in_f, w_base, 256) {
            return;
        }
        self.label_gemv(name, 1, in_f, out_f);
        // Pin `sg_pref` via `params.glsl` (64 native on wave64, 16 on Intel, 32 elsewhere) so the
        // decode kernel and its multi-row verify twin always compile at the same subgroup width
        // and execute the exact same reduction tree (bit-identical row for row).
        let kern = self.be.kernel_params(name, spv, 3, 20, self.wg64_params());
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let r = residual.unwrap_or(x);
        self.math(om::F32_LINEAR);
        self.dispatch_wide(
            kern,
            &[Self::vkb(x), Self::vkb(r), Self::vkb(y)],
            1,
            &push,
            out_f.div_ceil(nr) as u32,
        );
    }

    /// Multi-row K-quant GEMV on f32 activations (`native_gemv_kq_fma_mrow.comp`): `y = x·Wᵀ`
    /// for `rows` input rows, MR=4 rows per workgroup sharing each superblock's weight-word
    /// load — the MTP-verify shape on the emulated-dot tier, where decode runs
    /// [`Self::linear_kq_fma`]. Per-row float op order matches the m=1 kernel exactly
    /// (bit-identical row-for-row — see the shader header). No fused-residual build: nothing
    /// fuses above m=1. Q4_K/Q6_K, `in_f % 256 == 0`, `w_base % 256 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn linear_kq_fma_mrow(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        w_base: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let addr = kq_weight_addr(w);
        self.linear_kq_fma_mrow_at(dtype, addr, w_base, x, y, rows, in_f, out_f);
    }

    /// [`Self::linear_kq_fma_mrow`] on a weight at the 64-bit address `arena_addr`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn linear_kq_fma_mrow_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let nr = self.kq_fma_gemv_rows(in_f, out_f);
        self.linear_kq_fma_mrow_nr_at(dtype, arena_addr, w_base, x, y, rows, in_f, out_f, nr);
    }

    /// [`Self::linear_kq_fma_mrow`] at an explicit `nr` (4 or 8) output columns per workgroup.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn linear_kq_fma_mrow_nr(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        w_base: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
        nr: usize,
    ) {
        let addr = kq_weight_addr(w);
        self.linear_kq_fma_mrow_nr_at(dtype, addr, w_base, x, y, rows, in_f, out_f, nr);
    }

    /// [`Self::linear_kq_fma_mrow_nr`] on a weight at the 64-bit address `arena_addr`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    fn linear_kq_fma_mrow_nr_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
        nr: usize,
    ) {
        let (name, spv) = crate::kernels::native_gemv_kq_fma_mrow_spv(dtype, nr)
            .expect("linear_kq_fma_mrow: dtype/nr gated by native_gemv_kq_fma_mrow_spv");
        if !self.block_align_fits(name, in_f, w_base, 256) {
            return;
        }
        self.label_gemv(name, rows, in_f, out_f);
        // Match `linear_kq_fma_nr`'s subgroup params so verify and decode always share the same
        // subgroup width and reduction tree.
        let kern = self.be.kernel_params(name, spv, 2, 24, self.wg64_params());
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let tiles = out_f.div_ceil(nr) as u32;
        let groups = rows.div_ceil(4) as u32;
        // The work bound: a GEMV over several rows, its flat index recovered the
        // `dispatch_wide` way.
        if rows > 1 {
            self.work_next(
                crate::work::Family::Gemv,
                crate::work::gemm_flops(rows, in_f, out_f),
                crate::work::Split::WideGrid,
            );
        }
        self.math(om::F32_LINEAR);
        self.dispatch_wide(
            kern,
            &[Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            tiles * groups,
        );
    }

    /// 1-warp (32-lane) decode (m=1) K-quant GEMV on f32 activations (`native_gemv_kq_warp.comp`):
    /// `y = x·Wᵀ`, or `y = residual + x·Wᵀ` with `residual`. Q4_K/Q6_K, `in_f % 256 == 0`,
    /// `w_base % 256 == 0`. Uses `gemv.kq_warp_rows` (2 or 4) output rows per workgroup.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn linear_kq_warp(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        w_base: usize,
        x: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
    ) {
        let addr = kq_weight_addr(w);
        self.linear_kq_warp_at(dtype, addr, w_base, x, residual, y, in_f, out_f);
    }

    /// [`Self::linear_kq_warp`] on a weight at the 64-bit address `arena_addr`: a resident
    /// weight's BDA, or a streamed slot's.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn linear_kq_warp_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        x: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
    ) {
        self.kq_warp_decode(
            dtype,
            crate::kernels::KqWarpAct::F32,
            arena_addr,
            w_base,
            &[x],
            residual,
            y,
            in_f,
            out_f,
            self.tuning().gemv_kq_warp_rows,
        );
    }

    /// [`Self::linear_kq_warp`] at an explicit `nr` (2 or 4) rows per workgroup.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn linear_kq_warp_nr(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        w_base: usize,
        x: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        nr: usize,
    ) {
        self.kq_warp_decode(
            dtype,
            crate::kernels::KqWarpAct::F32,
            kq_weight_addr(w),
            w_base,
            &[x],
            residual,
            y,
            in_f,
            out_f,
            nr,
        );
    }

    /// [`Self::linear_kq_warp`] on quant_q8's int8 activations (`qa`, `dact`; `sact` is not read):
    /// the same lane geometry with dp4a, `gemv.kq_warp_act = exp_int8`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn linear_exp_kq_warp_i8(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        w_base: usize,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
    ) {
        let addr = kq_weight_addr(w);
        self.linear_exp_kq_warp_i8_at(dtype, addr, w_base, qa, dact, residual, y, in_f, out_f);
    }

    /// [`Self::linear_exp_kq_warp_i8`] on a weight at the 64-bit address `arena_addr`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn linear_exp_kq_warp_i8_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
    ) {
        self.kq_warp_decode(
            dtype,
            crate::kernels::KqWarpAct::ExpInt8,
            arena_addr,
            w_base,
            &[qa, dact],
            residual,
            y,
            in_f,
            out_f,
            self.tuning().gemv_kq_warp_rows,
        );
    }

    /// [`Self::linear_exp_kq_warp_i8`] at an explicit `nr` (2 or 4) rows per workgroup.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn linear_exp_kq_warp_i8_nr(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        w_base: usize,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        nr: usize,
    ) {
        self.kq_warp_decode(
            dtype,
            crate::kernels::KqWarpAct::ExpInt8,
            kq_weight_addr(w),
            w_base,
            &[qa, dact],
            residual,
            y,
            in_f,
            out_f,
            nr,
        );
    }

    /// The one-row 1-warp K-quant GEMV on `act` activations; `acts` is `[x]` for f32 and
    /// `[qa, dact]` for int8.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    fn kq_warp_decode(
        &self,
        dtype: infr_core::DType,
        act: crate::kernels::KqWarpAct,
        arena_addr: u64,
        w_base: usize,
        acts: &[&dyn Buffer],
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        nr: usize,
    ) {
        let (name, spv) =
            crate::kernels::native_gemv_kq_warp_spv(dtype, act, residual.is_some(), nr)
                .expect("linear_kq_warp: dtype/act/nr gated by native_gemv_kq_warp_spv");
        if !self.block_align_fits(name, in_f, w_base, 256) {
            return;
        }
        self.label_gemv(name, 1, in_f, out_f);
        // Pin `sg_pref` (16 on Intel, 32 elsewhere; wave64 overrides to 64/VW_WHOLE) so the
        // decode kernel and its multi-row verify twin always compile at the same subgroup width
        // and execute the exact same reduction tree (bit-identical row for row).
        let mut bufs: Vec<_> = acts.iter().map(|b| Self::vkb(*b)).collect();
        bufs.push(Self::vkb(residual.unwrap_or(acts[0])));
        bufs.push(Self::vkb(y));
        let kern = self
            .be
            .kernel_params(name, spv, bufs.len(), 20, self.wg32_params());
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        self.math(kq_warp_math(act));
        self.dispatch_wide(kern, &bufs, 1, &push, out_f.div_ceil(nr) as u32);
    }

    /// Multi-row MTP-verify twin of [`Self::linear_kq_warp`] (`native_gemv_kq_warp_mrow.comp`):
    /// `y = x·Wᵀ` for `rows` input rows, MR=4 rows per workgroup sharing each superblock's
    /// weight-word load, over the weight at the 64-bit address `arena_addr`. Bit-identical
    /// row-for-row to [`Self::linear_kq_warp`] at the same `nr`. Q4_K/Q6_K, `in_f % 256 == 0`,
    /// `w_base % 256 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn linear_kq_warp_mrow_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        self.kq_warp_mrow(
            dtype,
            crate::kernels::KqWarpAct::F32,
            arena_addr,
            w_base,
            &[x],
            y,
            rows,
            in_f,
            out_f,
            self.tuning().gemv_kq_warp_rows,
        );
    }

    /// [`Self::linear_kq_warp_mrow_at`] at an explicit `nr` (2 or 4) output columns per workgroup.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn linear_kq_warp_mrow_nr(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        w_base: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
        nr: usize,
    ) {
        self.kq_warp_mrow(
            dtype,
            crate::kernels::KqWarpAct::F32,
            kq_weight_addr(w),
            w_base,
            &[x],
            y,
            rows,
            in_f,
            out_f,
            nr,
        );
    }

    /// [`Self::linear_kq_warp_mrow_at`] on quant_q8's int8 activations of `rows` rows (`qa`,
    /// `dact`), bit-identical row for row to [`Self::linear_exp_kq_warp_i8`] at the same `nr`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn linear_exp_kq_warp_mrow_i8_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        self.kq_warp_mrow(
            dtype,
            crate::kernels::KqWarpAct::ExpInt8,
            arena_addr,
            w_base,
            &[qa, dact],
            y,
            rows,
            in_f,
            out_f,
            self.tuning().gemv_kq_warp_rows,
        );
    }

    /// [`Self::linear_exp_kq_warp_mrow_i8_at`] at an explicit `nr` (2 or 4) output columns per
    /// workgroup.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn linear_exp_kq_warp_mrow_i8_nr(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        w_base: usize,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
        nr: usize,
    ) {
        self.kq_warp_mrow(
            dtype,
            crate::kernels::KqWarpAct::ExpInt8,
            kq_weight_addr(w),
            w_base,
            &[qa, dact],
            y,
            rows,
            in_f,
            out_f,
            nr,
        );
    }

    /// The multi-row 1-warp K-quant GEMV on `act` activations; `acts` is `[x]` for f32 and
    /// `[qa, dact]` for int8.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    fn kq_warp_mrow(
        &self,
        dtype: infr_core::DType,
        act: crate::kernels::KqWarpAct,
        arena_addr: u64,
        w_base: usize,
        acts: &[&dyn Buffer],
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
        nr: usize,
    ) {
        let (name, spv) = crate::kernels::native_gemv_kq_warp_mrow_spv(dtype, act, nr)
            .expect("linear_kq_warp_mrow: dtype/act/nr gated by native_gemv_kq_warp_mrow_spv");
        if !self.block_align_fits(name, in_f, w_base, 256) {
            return;
        }
        self.label_gemv(name, rows, in_f, out_f);
        // Match `kq_warp_decode`'s subgroup pin so verify and decode always share the same
        // subgroup width and reduction tree.
        let mut bufs: Vec<_> = acts.iter().map(|b| Self::vkb(*b)).collect();
        bufs.push(Self::vkb(y));
        let kern = self
            .be
            .kernel_params(name, spv, bufs.len(), 24, self.wg32_params());
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let tiles = out_f.div_ceil(nr) as u32;
        let groups = rows.div_ceil(4) as u32;
        if rows > 1 {
            self.work_next(
                crate::work::Family::Gemv,
                crate::work::gemm_flops(rows, in_f, out_f),
                crate::work::Split::WideGrid,
            );
        }
        self.math(kq_warp_math(act));
        self.dispatch_wide(kern, &bufs, 1, &push, tiles * groups);
    }
}
