//! The `Recorder`'s fp32 fma GEMMs, for the float weights and the K-quants, and their split-K
//! form.

use super::checks::KqFmaAlign;
use super::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// One dispatch of the fp32 K-quant tile over all `splits` k slices: row tiles × column tiles
    /// × slices workgroups, the slice in the top of the workgroup id. Slice `s` writes its
    /// `ceil(m/64)*64 x n` plane at offset `s * ceil(m/64)*64 * n` of `dst`; with `splits == 1`
    /// that is the direct tile, written straight into `dst`. Bindings: `a` at 0, `a` again at 1
    /// as a filler (the weight is read by its 64-bit address from the push constants), `dst` at 2.
    /// Returns whether the dispatch was recorded: `false` once the grid is past the device's x
    /// limit, which fails the recording by name.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    fn kq_fma_slices_at(
        &self,
        dtype: infr_core::DType,
        bn: usize,
        a: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        dst: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
        splits: usize,
    ) -> bool {
        let (name, spv) = crate::kernels::native_gemm_kq_fma_spv(dtype, bn)
            .expect("kq_fma_slices_at: dtype/tile gated by native_gemm_kq_fma_spv");
        let block = crate::kernels::native_gemm_kq_fma_block(dtype)
            .expect("kq_fma_slices_at: dtype gated by native_gemm_kq_fma_block");
        if !self.kq_fma_gemm_align_fits(
            name,
            KqFmaAlign {
                k,
                n,
                bn,
                w_base,
                splits,
                block,
            },
        ) {
            return false;
        }
        let max_x = self.be.kernel_limits().workgroup_count[0];
        let groups = match kq_fma_grid_x(m, n, bn, splits, max_x) {
            Ok(gx) => gx,
            Err(gx) => {
                self.fail(be(format!(
                    "vulkan recorder: fp32 K-quant prefill GEMM {name} (m={m}, k={k}, n={n}, \
                     t{bn}, {splits} k-slice(s)) needs {gx} workgroups in one grid dimension, past \
                     this device's maxComputeWorkGroupCount[0] of {max_x} — run prefill in smaller \
                     batches (a smaller INFR_UBATCH)"
                )));
                return false;
            }
        };
        self.label_gemm(name, m, k, n);
        self.tag_gemm(crate::work::Family::FloatTile, m, k, n);
        let kern = self.be.kernel(name, spv, 3, 32);
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&(splits as u32).to_ne_bytes());
        self.math(om::F32_LINEAR);
        self.dispatch(
            kern,
            &[Self::vkb(a), Self::vkb(a), Self::vkb(dst)],
            1,
            &push,
            groups,
        );
        true
    }

    /// Arena-addressed body of [`Self::matmul_kq_fma`]: the direct tile, one dispatch, no
    /// partials. The streamed twin has no separate entry because the adapter always has the
    /// weight's 64-bit address here (resident BDA or pool arena slot).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_kq_fma_at(
        &self,
        dtype: infr_core::DType,
        bn: usize,
        a: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.kq_fma_slices_at(dtype, bn, a, arena_addr, w_base, c, m, k, n, 1);
    }

    /// Split-K twin of [`Self::matmul_kq_fma_at`]: `kq_fma_slices_at` over `splits` k
    /// slices into `partials`, then one `splitk_reduce` pass summing the planes in order. All
    /// slices ride one dispatch (the slice index is the top of the workgroup id), so they stay
    /// co-resident and overlap; a grid that underfills the device therefore still fills it.
    /// Requires `k` to be a multiple of `splits` times the format's weight block
    /// (`kernels::native_gemm_kq_fma_block`) so every slice stays block aligned, and `splits > 1`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_kq_fma_splitk_at(
        &self,
        dtype: infr_core::DType,
        bn: usize,
        a: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        partials: &dyn Buffer,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
        splits: usize,
    ) {
        debug_assert!(splits > 1);
        if !self.kq_fma_slices_at(dtype, bn, a, arena_addr, w_base, partials, m, k, n, splits) {
            return;
        }
        let mpad = m.div_ceil(64) * 64;
        self.label_gemm("splitk_reduce", m, k, n);
        let rk = self
            .be
            .kernel("splitk_reduce", crate::kernels::splitk_reduce_spv(), 2, 12);
        let n_elems = mpad * n;
        let mut rp = [0u8; 12];
        rp[0..4].copy_from_slice(&(n_elems as u32).to_ne_bytes());
        rp[4..8].copy_from_slice(&(splits as u32).to_ne_bytes());
        rp[8..12].copy_from_slice(&(n_elems as u32).to_ne_bytes());
        // One thread per output element: a tall chunk of a wide output passes the guaranteed
        // `maxComputeWorkGroupCount[0]` even where the GEMM's own tile grid stays inside it.
        self.neutral();
        self.dispatch_wide(
            rk,
            &[Self::vkb(partials), Self::vkb(c)],
            1,
            &rp,
            (n_elems as u32).div_ceil(SPLITK_REDUCE_WG as u32),
        );
    }

    /// Arena-addressed body of [`Self::matmul_fma`] (see `crate::kernels::native_gemm_fma_spv`):
    /// the weight read by 64-bit address `arena_addr` (a resident weight's BDA or a streamed pool
    /// slot's arena base). The vacated binding-1 slot takes a FILLER (`a`). The production entry:
    /// the adapter's `nc_prefill_gemm` calls it for the non-coopmat tier's `NcGemm::Fma` arm,
    /// resident and streamed alike.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_fma_at(
        &self,
        dtype: infr_core::DType,
        a: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let (name, spv) = crate::kernels::native_gemm_fma_spv(dtype, residual.is_some())
            .expect("matmul_fma_at: dtype gated by native_gemm_fma_spv");
        self.label_gemm(name, m, k, n);
        let kern = self.be.kernel(name, spv, 3, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let groups = nc_gemm_groups(m, n) as u32;
        self.tag_gemm_wide(crate::work::Family::FloatTile, m, k, n);
        self.math(if dtype == infr_core::DType::F32 {
            om::F32_WEIGHT_LINEAR
        } else {
            om::F32_LINEAR
        });
        self.dispatch_wide(
            kern,
            &[Self::vkb(a), Self::vkb(residual.unwrap_or(a)), Self::vkb(c)],
            1,
            &push,
            groups,
        );
    }

    /// Non-coopmat float-weight prefill GEMM (the "fma-warp" tier): `c = a·W[w_base]ᵀ`, `a` f32
    /// activations, `w` raw f16/bf16/f32 words read NATIVELY (bf16 keeps its full exponent
    /// range — bits shifted `<<16` into f32 registers, never narrowed to f16, and no upconverted
    /// weight copy). Shared-memory fma warptile (BM=64×BN=64×BK=32, 256 threads, TM=TN=4 register
    /// block — see `native_gemm_fma.comp` for the Intel Arc design constraints: no subgroup
    /// ops, no f16 extensions, 16.5 KB LDS, modest registers). Beats the per-row scalar GEMVs by
    /// amortizing each weight element across the 64-row tile, does NOT need to beat coopmat.
    /// `c` is `ceil(m/64)*64` rows (the usual padded-GEMM convention). Requires `n%64`, `k%32`.
    ///
    /// This wrapper reads a bound weight buffer `w` at its own BDA address and has no production
    /// caller: the adapter's non-coopmat tier (`NcGemm::Fma`, `!caps.f16_coopmat`) calls
    /// [`Self::matmul_fma_at`] with the address itself. Kept for the parity tests that hold a
    /// weight buffer rather than an address.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_fma(
        &self,
        dtype: infr_core::DType,
        a: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: matmul_fma requires a u64 BDA device address");
        self.matmul_fma_at(dtype, a, arena_addr, w_base, c, None, m, k, n);
    }

    /// fp32 K-quant prefill GEMM for GPUs without fast int8 dot (`native_gemm_kq_fma.comp`):
    /// `c = a·W[w_base]ᵀ`, the weights dequantized in-shader, `c` padded to `ceil(m/64)*64`
    /// rows. Requires `n % bn == 0`, and `k` and `w_base` multiples of the format's
    /// `kernels::native_gemm_kq_fma_block`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_kq_fma(
        &self,
        dtype: infr_core::DType,
        bn: usize,
        a: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: matmul_kq_fma requires a u64 BDA device address");
        self.kq_fma_slices_at(dtype, bn, a, arena_addr, w_base, c, m, k, n, 1);
    }

    /// [`Self::matmul_kq_fma`] over `splits` k slices with a reduce pass — see
    /// [`Self::matmul_kq_fma_splitk_at`] for the shape requirements and the reason it exists.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_kq_fma_splitk(
        &self,
        dtype: infr_core::DType,
        bn: usize,
        a: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        partials: &dyn Buffer,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
        splits: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: matmul_kq_fma_splitk requires a u64 BDA device address");
        self.matmul_kq_fma_splitk_at(
            dtype, bn, a, arena_addr, w_base, partials, c, m, k, n, splits,
        );
    }

    /// One dispatch of the wide float FMA tile (`native_gemm_fma.comp` `-DWIDE`) over all
    /// `splits` k slices: row tiles × column tiles × slices workgroups, the slice in the top of
    /// the workgroup id. Slice `s` writes its `ceil(m/64)*64 x n` plane at offset
    /// `s * ceil(m/64)*64 * n` of `dst`; with `splits == 1` that is the direct tile, written
    /// straight into `dst`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    fn fma_wide_slices_at(
        &self,
        dtype: infr_core::DType,
        bn: usize,
        a: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        dst: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        m: usize,
        k: usize,
        n: usize,
        splits: usize,
    ) -> bool {
        let (name, spv) = crate::kernels::native_gemm_fma_wide_spv(dtype, bn, residual.is_some())
            .expect("fma_wide_slices_at: dtype/tile gated by native_gemm_fma_wide_spv");
        if !self.fma_wide_gemm_align_fits(name, k, n, bn, w_base, splits) {
            return false;
        }
        let max_x = self.be.kernel_limits().workgroup_count[0];
        let groups = match fma_wide_grid_x(m, n, bn, splits, max_x) {
            Ok(gx) => gx,
            Err(gx) => {
                self.fail(be(format!(
                    "vulkan recorder: wide float FMA prefill GEMM {name} (m={m}, k={k}, n={n}, \
                     t{bn}, {splits} k-slice(s)) needs {gx} workgroups in one grid dimension, past \
                     this device's maxComputeWorkGroupCount[0] of {max_x} — run prefill in smaller \
                     batches (a smaller INFR_UBATCH)"
                )));
                return false;
            }
        };
        self.label_gemm(name, m, k, n);
        self.tag_gemm(crate::work::Family::FloatTile, m, k, n);
        let kern = self.be.kernel(name, spv, 3, 32);
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&(splits as u32).to_ne_bytes());
        self.math(if dtype == infr_core::DType::F32 {
            om::F32_WEIGHT_LINEAR
        } else {
            om::F32_LINEAR
        });
        self.dispatch(
            kern,
            &[
                Self::vkb(a),
                Self::vkb(residual.unwrap_or(a)),
                Self::vkb(dst),
            ],
            1,
            &push,
            groups,
        );
        true
    }

    /// Arena-addressed direct wide float FMA prefill GEMM (`native_gemm_fma.comp` `-DWIDE`),
    /// one dispatch, no partials. Requires `n % bn == 0`, `k % 32 == 0`, `w_base % 8 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_fma_wide_at(
        &self,
        dtype: infr_core::DType,
        bn: usize,
        a: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.fma_wide_slices_at(dtype, bn, a, arena_addr, w_base, c, residual, m, k, n, 1);
    }

    /// Split-K twin of [`Self::matmul_fma_wide_at`]: `fma_wide_slices_at` over `splits` k slices
    /// into `partials`, then one `splitk_reduce` pass summing the planes in order. Requires
    /// `k % (32 * splits) == 0`, `n % bn == 0`, `w_base % 8 == 0`, and `splits > 1`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_fma_wide_splitk_at(
        &self,
        dtype: infr_core::DType,
        bn: usize,
        a: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        partials: &dyn Buffer,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
        splits: usize,
    ) {
        debug_assert!(splits > 1);
        if !self.fma_wide_slices_at(
            dtype, bn, a, arena_addr, w_base, partials, None, m, k, n, splits,
        ) {
            return;
        }
        let mpad = m.div_ceil(64) * 64;
        self.label_gemm("splitk_reduce", m, k, n);
        let rk = self
            .be
            .kernel("splitk_reduce", crate::kernels::splitk_reduce_spv(), 2, 12);
        let n_elems = mpad * n;
        let mut rp = [0u8; 12];
        rp[0..4].copy_from_slice(&(n_elems as u32).to_ne_bytes());
        rp[4..8].copy_from_slice(&(splits as u32).to_ne_bytes());
        rp[8..12].copy_from_slice(&(n_elems as u32).to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            rk,
            &[Self::vkb(partials), Self::vkb(c)],
            1,
            &rp,
            (n_elems as u32).div_ceil(SPLITK_REDUCE_WG as u32),
        );
    }

    /// One dispatch of the fused self-conditioning softmax GEMM (`Op::SoftmaxLinear`,
    /// `native_gemm_fma.comp` `-DWIDE -DFMT_F16 -DSC_SOFT`) over all `splits` k slices: the wide
    /// float FMA tile on an f16 weight, with the row softmax `exp(x·scale − max) / z` applied to
    /// each activation as it is loaded. Bindings, the destination LAST (the recorder reads the
    /// last `n_out` bindings as the dispatch's outputs): `a` (the raw `[m, k]` logits) at 0, `a`
    /// again at 1 as a filler (the weight is read by its 64-bit address from the push constants),
    /// the row `max` at 2, the row `z` at 3, the 1-element temperature divisor buffer at 4 and
    /// `dst` at 5.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    fn fma_wide_sc_slices_at(
        &self,
        bn: usize,
        a: &dyn Buffer,
        max: &dyn Buffer,
        z: &dyn Buffer,
        scale_buf: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        dst: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
        splits: usize,
    ) -> bool {
        let (name, spv) = crate::kernels::native_gemm_fma_wide_sc_spv(bn)
            .expect("fma_wide_sc_slices_at: tile width gated by native_gemm_fma_wide_sc_spv");
        if !self.fma_wide_gemm_align_fits(name, k, n, bn, w_base, splits) {
            return false;
        }
        let max_x = self.be.kernel_limits().workgroup_count[0];
        let groups = match fma_wide_grid_x(m, n, bn, splits, max_x) {
            Ok(gx) => gx,
            Err(gx) => {
                self.fail(be(format!(
                    "vulkan recorder: fused self-conditioning softmax GEMM {name} (m={m}, k={k}, \
                     n={n}, t{bn}, {splits} k-slice(s)) needs {gx} workgroups in one grid \
                     dimension, past this device's maxComputeWorkGroupCount[0] of {max_x} — run \
                     the canvas in smaller batches"
                )));
                return false;
            }
        };
        self.label_gemm(name, m, k, n);
        self.tag_gemm(crate::work::Family::FloatTile, m, k, n);
        let kern = self.be.kernel(name, spv, 6, 32);
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&(splits as u32).to_ne_bytes());
        self.math(om::F32_LINEAR);
        self.dispatch(
            kern,
            &[
                Self::vkb(a),
                Self::vkb(a),
                Self::vkb(max),
                Self::vkb(z),
                Self::vkb(scale_buf),
                Self::vkb(dst),
            ],
            1,
            &push,
            groups,
        );
        true
    }

    /// Arena-addressed fused self-conditioning softmax GEMM (`Op::SoftmaxLinear`), one dispatch:
    /// `fma_wide_sc_slices_at` with `splits == 1`, written straight into `c`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_fma_wide_sc_at(
        &self,
        bn: usize,
        a: &dyn Buffer,
        max: &dyn Buffer,
        z: &dyn Buffer,
        scale_buf: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.fma_wide_sc_slices_at(bn, a, max, z, scale_buf, arena_addr, w_base, c, m, k, n, 1);
    }

    /// Split-K twin of [`Self::matmul_fma_wide_sc_at`]: `fma_wide_sc_slices_at` over `splits` k
    /// slices into `partials`, then one `splitk_reduce` pass summing the planes in order.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_fma_wide_sc_splitk_at(
        &self,
        bn: usize,
        a: &dyn Buffer,
        max: &dyn Buffer,
        z: &dyn Buffer,
        scale_buf: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        partials: &dyn Buffer,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
        splits: usize,
    ) {
        debug_assert!(splits > 1);
        if !self.fma_wide_sc_slices_at(
            bn, a, max, z, scale_buf, arena_addr, w_base, partials, m, k, n, splits,
        ) {
            return;
        }
        let mpad = m.div_ceil(64) * 64;
        self.label_gemm("splitk_reduce", m, k, n);
        let rk = self
            .be
            .kernel("splitk_reduce", crate::kernels::splitk_reduce_spv(), 2, 12);
        let n_elems = mpad * n;
        let mut rp = [0u8; 12];
        rp[0..4].copy_from_slice(&(n_elems as u32).to_ne_bytes());
        rp[4..8].copy_from_slice(&(splits as u32).to_ne_bytes());
        rp[8..12].copy_from_slice(&(n_elems as u32).to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            rk,
            &[Self::vkb(partials), Self::vkb(c)],
            1,
            &rp,
            (n_elems as u32).div_ceil(SPLITK_REDUCE_WG as u32),
        );
    }

    /// Bound-buffer wrapper around [`Self::matmul_fma_wide_at`] for parity tests.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_fma_wide(
        &self,
        dtype: infr_core::DType,
        bn: usize,
        a: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: matmul_fma_wide requires a u64 BDA device address");
        self.fma_wide_slices_at(dtype, bn, a, arena_addr, w_base, c, None, m, k, n, 1);
    }

    /// Bound-buffer wrapper around [`Self::matmul_fma_wide_splitk_at`] for parity tests.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_fma_wide_splitk(
        &self,
        dtype: infr_core::DType,
        bn: usize,
        a: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        partials: &dyn Buffer,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
        splits: usize,
    ) {
        let arena_addr = w.device_addr().expect(
            "resident-BDA weight: matmul_fma_wide_splitk requires a u64 BDA device address",
        );
        self.matmul_fma_wide_splitk_at(
            dtype, bn, a, arena_addr, w_base, partials, c, m, k, n, splits,
        );
    }
}
