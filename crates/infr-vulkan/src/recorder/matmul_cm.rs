//! The `Recorder`'s K-quant dp4a and int8, fp8 and bf16 coopmat GEMMs, and the f8 repack
//! and quantize helpers they read.

use super::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// Packed-int8-dot prefill GEMM for a K-quant weight (`native_gemm_dp4a_kq.comp`), the
    /// non-coopmat tier's K-quant arm: `c[m, n] = qa·Wᵀ` with `qa`/`dact`/`sact` from
    /// [`Self::quant_q8`] and the weight read by its 64-bit device address `w_addr` from element
    /// `w_base`. Writes only the `m` real rows of `c`; the shape contract is asserted here.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub(crate) fn matmul_dp4a_kq(
        &self,
        dtype: infr_core::DType,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.matmul_dp4a_kq_codes(dtype, [qa, dact, sact], None, w_addr, w_base, c, m, k, n);
    }

    /// [`Self::matmul_dp4a_kq`] on the two-code activations (`quant_q8_lo`): `lo` is the second
    /// code and its sum (`[qlo, slo]`), dotted in the same dispatch against the same staged weight
    /// blocks (`-DACT_LO`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub(crate) fn matmul_dp4a_kq_lo(
        &self,
        dtype: infr_core::DType,
        codes: [&dyn Buffer; 3],
        lo: [&dyn Buffer; 2],
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.matmul_dp4a_kq_codes(dtype, codes, Some(lo), w_addr, w_base, c, m, k, n);
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    fn matmul_dp4a_kq_codes(
        &self,
        dtype: infr_core::DType,
        codes: [&dyn Buffer; 3],
        lo: Option<[&dyn Buffer; 2]>,
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let (name, spv) = match lo {
            None => crate::kernels::native_gemm_dp4a_kq_spv(dtype),
            Some(_) => crate::kernels::native_gemm_dp4a_kq_lo_spv(dtype),
        }
        .unwrap_or_else(|| panic!("matmul_dp4a_kq: no dp4a K-quant build for {dtype:?}"));
        let tile = crate::kernels::DP4A_KQ_TILE;
        assert!(
            k.is_multiple_of(256) && w_base.is_multiple_of(256),
            "{name}: k ({k}) and w_base ({w_base}) must be whole K-quant superblocks"
        );
        assert!(
            n.is_multiple_of(tile.rows) && (k / 32).is_multiple_of(tile.k_blocks),
            "{name}: n ({n}) or k ({k}) is off the tile"
        );
        self.label_gemm(name, m, k, n);
        self.be.note_linear_tier(crate::LinearTierEvent::Dp4aKq);
        let mut bufs: Vec<vk::DescriptorBufferInfo> = codes.iter().map(|b| Self::vkb(*b)).collect();
        if let Some(lo) = lo {
            bufs.extend(lo.iter().map(|b| Self::vkb(*b)));
        }
        bufs.push(Self::vkb(c));
        let kern = self.be.kernel(name, spv, bufs.len(), 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(w_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((w_addr >> 32) as u32).to_ne_bytes());
        let groups = (m.div_ceil(tile.tokens) * (n / tile.rows)) as u32;
        self.tag_gemm(crate::work::Family::Int8, m, k, n);
        self.math(om::int8(if lo.is_some() { Q8_TWO_CODE } else { Q8_PLAIN }));
        self.dispatch(kern, &bufs, 1, &push, groups);
    }

    /// int8 cooperative-matrix prefill GEMM for a K-quant (`Q2_K`–`Q6_K`), `Q2_0`, `PQ2_0`,
    /// `Q1_0`, `PQ1_0`, `TQ1_0`, `PTQ1_0`, `IQ4_NL`, `IQ4_XS`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0` or
    /// `Q5_1` weight (`native_gemm_i8cm_kq.comp`): `c[m, n] = qa·Wᵀ` with `qa`/`dact`/`sact` from
    /// [`Self::quant_q8`] and the weight read by its 64-bit device address `w_addr` from element
    /// `w_base`. Writes only the `m` real rows of `c`. The adapter dispatches it only once the
    /// accumulator-layout probe has recognised this device's layout
    /// (`VulkanBackend::i8cm_kq_ready`), which picks the build; the shape contract is asserted
    /// here.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub(crate) fn matmul_i8cm_kq(
        &self,
        dtype: infr_core::DType,
        tile: crate::kernels::I8cmTile,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.matmul_i8cm_kq_impl(
            dtype, tile, qa, dact, sact, w_addr, w_base, c, None, m, k, n,
        );
    }

    /// [`Self::matmul_i8cm_kq`] with the fused `Linear+Add` residual epilogue (`-DUSE_RES`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub(crate) fn matmul_i8cm_kq_res(
        &self,
        dtype: infr_core::DType,
        tile: crate::kernels::I8cmTile,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        w_addr: u64,
        w_base: usize,
        residual: &dyn Buffer,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.matmul_i8cm_kq_impl(
            dtype,
            tile,
            qa,
            dact,
            sact,
            w_addr,
            w_base,
            c,
            Some(residual),
            m,
            k,
            n,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    fn matmul_i8cm_kq_impl(
        &self,
        dtype: infr_core::DType,
        tile: crate::kernels::I8cmTile,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let (name, spv) = if tile == crate::kernels::I8cmTile::M
            && crate::kernels::i8cm_kq_coopmat2_ok(self.be.caps(), self.tuning(), dtype)
        {
            crate::kernels::native_gemm_i8cm_cm2_kq_spv(dtype, residual.is_some())
        } else {
            match (residual.is_some(), self.be.i8cm_build_layout()) {
                (false, layout) => crate::kernels::native_gemm_i8cm_kq_spv(dtype, tile, layout),
                (true, layout) => crate::kernels::native_gemm_i8cm_kq_res_spv(dtype, tile, layout),
            }
        }
        .unwrap_or_else(|| panic!("matmul_i8cm_kq: no int8 coopmat build for {dtype:?}"));
        let block_align = match dtype {
            infr_core::DType::Q8_0
            | infr_core::DType::Q4_0
            | infr_core::DType::Q4_1
            | infr_core::DType::Q5_0
            | infr_core::DType::Q5_1
            | infr_core::DType::Iq4Nl
            | infr_core::DType::Mxfp4 => 32,
            infr_core::DType::Q2_0 | infr_core::DType::Pq1_0 | infr_core::DType::Nvfp4 => 64,
            infr_core::DType::Pq2_0 | infr_core::DType::Q1_0 | infr_core::DType::Ptq1_0 => 128,
            _ => 256,
        };
        assert!(
            k.is_multiple_of(block_align) && w_base.is_multiple_of(block_align),
            "{name}: k ({k}) and w_base ({w_base}) must be whole weight blocks ({block_align})"
        );
        assert!(
            n.is_multiple_of(tile.rows()) && (k / 32).is_multiple_of(tile.k_blocks()),
            "{name}: n ({n}) or k ({k}) is off the {tile:?} tile"
        );
        self.label_gemm(name, m, k, n);
        self.be.note_i8cm_kq(match tile {
            crate::kernels::I8cmTile::L => crate::I8cmKqEvent::LargeTile,
            crate::kernels::I8cmTile::M => crate::I8cmKqEvent::MediumTile,
        });
        let nbufs = if residual.is_some() { 5 } else { 4 };
        let kern = self.be.kernel_sg(name, spv, nbufs, 24, 32);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(w_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((w_addr >> 32) as u32).to_ne_bytes());
        let groups = (m.div_ceil(tile.tokens()) * (n / tile.rows())) as u32;
        self.tag_gemm(crate::work::Family::Matrix, m, k, n);
        self.math(om::int8(Q8_PLAIN));
        let mut bufs = vec![Self::vkb(qa), Self::vkb(dact), Self::vkb(sact)];
        if let Some(r) = residual {
            bufs.push(Self::vkb(r));
        }
        bufs.push(Self::vkb(c));
        self.dispatch(kern, &bufs, 1, &push, groups);
    }

    /// int8 cooperative-matrix (WMMA) prefill GEMM for Q8_0 weights — MEASUREMENT kernel, gated by
    /// the adapter behind `VulkanBackend::i8_coopmat_ready` (`gemm.i8_coopmat_q8` +
    /// `caps.i8_coopmat` + the accumulator-layout probe having RECOGNISED this driver's layout; see
    /// `native_gemm_i8cm_q8_0.comp` for the design doc: 16x16 tile per workgroup, per-Q8_0-block
    /// int32 WMMA dot + in-fragment scale epilogue). The layout gate is the ADAPTER's, not this
    /// method's — a direct caller (the `parity`-feature resident-vs-streamed test) dispatches the
    /// kernel deliberately and compares two spellings of it against each other, which stays
    /// meaningful whatever the fragment layout is. `qa`/`dact` from `quant_q8`. `c` is
    /// `ceil(m/64)*64` rows (same padding convention as `matmul_native_off`). Requires `n%16==0`,
    /// `k%32==0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn matmul_i8cm_q8_0(
        &self,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        if !self.native_k_fits("matmul_i8cm_q8_0", k) {
            return;
        }
        let (name, spv) = crate::kernels::native_gemm_i8cm_q8_0_spv(self.be.i8cm_build_layout());
        self.label_gemm(name, m, k, n);
        let kern = self.be.kernel_sg(name, spv, 4, 16, 32);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        // BM=128 (see the shader header): one workgroup covers 128 rows x 16 cols.
        let groups = (m.div_ceil(128) * (n / 16)) as u32;
        self.math(om::int8(Q8_PLAIN));
        self.dispatch(
            kern,
            &[Self::vkb(qa), Self::vkb(dact), Self::vkb(w), Self::vkb(c)],
            1,
            &push,
            groups,
        );
    }

    /// `-DSTREAMED` twin of [`Self::matmul_i8cm_q8_0`]: the raw Q8_0 weight bytes read through an
    /// inline 64-bit buffer_reference into the resident arena (`native_gemm_i8cm_q8_0.comp`'s
    /// STREAMED doc) instead of the bound binding-2 SSBO. The resident build's weight-SSBO slot
    /// takes a harmless FILLER (`qa`) since the arena is never bound as a descriptor — same
    /// convention as [`Self::matmul_proj_at`]. Not wired into any production dispatch (verified: no
    /// non-test caller) — it exists ONLY so a parity test can exercise the `_streamed` SPV
    /// directly, so it is compiled out of a normal build (`parity` feature / `test`). Kept `pub`
    /// (not `pub(crate)`) because its sole caller is the `weight_addr_parity` INTEGRATION test,
    /// which links the crate externally.
    #[cfg(any(test, feature = "parity"))]
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn matmul_i8cm_q8_0_at(
        &self,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        if !self.native_k_fits("matmul_i8cm_q8_0_at", k) {
            return;
        }
        let (name, spv) =
            crate::kernels::native_gemm_i8cm_q8_0_streamed_spv(self.be.i8cm_build_layout());
        self.label_gemm(name, m, k, n);
        let kern = self.be.kernel_sg(name, spv, 4, 24, 32);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        // BM=128 (see the shader header): one workgroup covers 128 rows x 16 cols.
        let groups = (m.div_ceil(128) * (n / 16)) as u32;
        self.math(om::int8(Q8_PLAIN));
        self.dispatch(
            kern,
            &[Self::vkb(qa), Self::vkb(dact), Self::vkb(qa), Self::vkb(c)],
            1,
            &push,
            groups,
        );
    }

    /// "Idea 2" measurement variant of `matmul_i8cm_q8_0`: `dact_row` is ONE f16 scale per row
    /// (whole-K, from `quant_q8_row`) instead of per-32-block — coarser precision, but lets the
    /// shader pull the activation scale out of its per-block sum. Gated by `INFR_I8_ROW_SCALE=1`
    /// (see `native_gemm_i8cm_q8_0.comp` #ifdef ROW_SCALE).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn matmul_i8cm_q8_0_rowscale(
        &self,
        qa: &dyn Buffer,
        dact_row: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        if !self.native_k_fits("matmul_i8cm_q8_0_rowscale", k) {
            return;
        }
        let (name, spv) =
            crate::kernels::native_gemm_i8cm_q8_0_rowscale_spv(self.be.i8cm_build_layout());
        self.label_gemm(name, m, k, n);
        let kern = self.be.kernel_sg(name, spv, 4, 16, 32);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        let groups = (m.div_ceil(128) * (n / 16)) as u32;
        self.math(om::int8(Q8_ROW));
        self.dispatch(
            kern,
            &[
                Self::vkb(qa),
                Self::vkb(dact_row),
                Self::vkb(w),
                Self::vkb(c),
            ],
            1,
            &push,
            groups,
        );
    }

    /// fp8 (E4M3) cooperative-matrix (WMMA) prefill GEMM for Q8_0 weights — gated by the adapter
    /// behind `gemm_f8cm.enabled=true` + `caps.f8_coopmat` (see `native_gemm_f8cm_q8_0.comp` for the
    /// design doc: this is the SAME 256-thread/8-warp warptile as `native_gemm_warp`'s f16 GEMM,
    /// fp8-typed — a DIRECT matmul, no per-block int rescale like `matmul_i8cm_q8_0` needs). `qa`
    /// is the PRE-SCALED fp8 activation buffer from `quant_f8_row` (E4M3's range is tiny — raw f32
    /// activations must be range-scaled before the cast or they overflow to inf/NaN), `srow` is
    /// its per-row f32 descale factor, applied to the output in the shader's epilogue. `c` is
    /// `ceil(m/64)*64` rows (same padding convention as `matmul_native`). Picks the WIDE (BN=256,
    /// BK=32) tile when `n%256==0`, else the NARROW_N (BN=128, BK=64) tile — mirrors
    /// `matmul_native_off`'s self-contained wide/narrow pick; the caller (the adapter's `f8cm_ok`)
    /// already checked shape eligibility for one of these before calling in. Requires `k%32==0`
    /// (wide) or `k%64==0` (narrow). Correctness UNVALIDATED on hardware without fp8 coopmat.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_f8cm_q8_0(
        &self,
        qa: &dyn Buffer,
        srow: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
        use_cm2: bool,
    ) {
        let wide = n.is_multiple_of(256);
        let (name, spv, bn) = match (use_cm2, wide) {
            (true, true) => (
                "native_gemm_f8cm_cm2_q8_0",
                crate::kernels::native_gemm_f8cm_cm2_q8_0_spv(),
                256,
            ),
            (true, false) => (
                "native_gemm_f8cm_cm2_q8_0_n128",
                crate::kernels::native_gemm_f8cm_cm2_q8_0_n128_spv(),
                128,
            ),
            (false, true) => (
                "native_gemm_f8cm_q8_0",
                crate::kernels::native_gemm_f8cm_q8_0_spv(),
                256,
            ),
            (false, false) => (
                "native_gemm_f8cm_q8_0_n128",
                crate::kernels::native_gemm_f8cm_q8_0_n128_spv(),
                128,
            ),
        };
        self.label_gemm(name, m, k, n);
        let kern = self.be.kernel_sg(name, spv, 4, 16, 32);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        // BM=64 (both tiles): one workgroup covers 64 rows x `bn` cols.
        let groups = (m.div_ceil(64) * (n / bn)) as u32;
        self.math(om::FP8);
        self.dispatch(
            kern,
            &[Self::vkb(qa), Self::vkb(w), Self::vkb(srow), Self::vkb(c)],
            1,
            &push,
            groups,
        );
    }

    /// NATIVE bf16 cooperative-matrix (WMMA) prefill GEMM: `c = a · Wᵀ`, `a` f32 activations, `w`
    /// raw bf16 weight (native_decode.glsl FMT_BF16), gated by the adapter behind
    /// `gemm_bf16cm.enabled=true` + `caps.bf16_coopmat`. This is the `-DBF16CM` build of the SAME
    /// production `native_gemm_warp.comp` kernel `native_gemm_warp_bf16` (the f16-operand path)
    /// uses — only the coopmat A/B operand type differs (bfloat16_t, so FMT_BF16 weights are not
    /// narrowed to f16); staging/tiling/epilogue are byte-for-byte the same tuned warptile, so this
    /// should match `native_gemm_warp_bf16`'s speed while keeping bf16's full exponent range (see
    /// `native_gemm_warp.comp`'s BF16CM doc). `c` is `ceil(m/64)*64` rows (same padding convention
    /// as `matmul_native`). Picks the WIDE (BN=256, BK=32) tile when `n%256==0`, else the NARROW_N
    /// (BN=128, BK=64) tile — mirrors `matmul_f8cm_q8_0`'s wide/narrow pick; the caller
    /// (the adapter's `bf16cm_ok`) already checked shape eligibility for one of these before
    /// calling in. Requires `k%32==0` (wide) or `k%64==0` (narrow). No A_GLOBAL variant (mirrors
    /// `native_gemm_warp_bf16`, which also has none). Correctness UNVALIDATED on hardware without
    /// bf16 coopmat.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn matmul_bf16cm(
        &self,
        a: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let wide = n.is_multiple_of(256);
        let (name, spv, bn) = if wide {
            (
                "native_gemm_warp_bf16cm",
                crate::kernels::native_gemm_warp_bf16cm_spv(),
                256,
            )
        } else {
            (
                "native_gemm_warp_bf16cm_n128",
                crate::kernels::native_gemm_warp_bf16cm_n128_spv(),
                128,
            )
        };
        self.label_gemm(name, m, k, n);
        let kern = self.be.kernel_sg(name, spv, 3, 16, 32);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        // BM=64 (both tiles): one workgroup covers 64 rows x `bn` cols.
        let groups = (m.div_ceil(64) * (n / bn)) as u32;
        self.math(om::bf16_operand(infr_core::DType::Bf16));
        self.dispatch(
            kern,
            &[Self::vkb(a), Self::vkb(w), Self::vkb(c)],
            1,
            &push,
            groups,
        );
    }

    /// `-DPREPACK` measurement variant of `matmul_f8cm_q8_0`: `w8` is a PRE-PACKED E4M3 weight
    /// buffer (from `repack_q8_to_f8`, block scale already baked in) instead of raw Q8_0 blocks —
    /// the Bs staging in `native_gemm_f8cm_q8_0.comp` reads it DIRECTLY, no in-shader dqblk. Tests
    /// whether removing that dequant-ALU cost (the SAME cost f16 pays, which is why fp8-dqblk
    /// measured 0.73x f16 on RDNA4) lets fp8's 2x WMMA rate actually win. `qa`/`srow` are the
    /// SAME pre-scaled fp8 activations / per-row descale `matmul_f8cm_q8_0` uses (from
    /// `quant_f8_row`) — only the weight path differs. `w8` is always its own base (element 0):
    /// the adapter repacks into a per-shape pooled scratch buffer every call (see the
    /// INFR_F8_PREPACK arm of the adapter's `f8cm_ok`), so no `w_base` parameter is needed (the
    /// push constant's `w_base` field is unused under `-DPREPACK`, kept at 0 only to share the
    /// push-const layout). `c` is `ceil(m/64)*64` rows, same convention as `matmul_f8cm_q8_0`.
    /// Gated by `gemm_f8cm.enabled=true` + `INFR_F8_PREPACK=1`. Correctness UNVALIDATED on hardware
    /// without fp8 coopmat.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn matmul_f8cm_q8_0_prepacked(
        &self,
        qa: &dyn Buffer,
        srow: &dyn Buffer,
        w8: &dyn Buffer,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let wide = n.is_multiple_of(256);
        let (name, spv, bn) = if wide {
            (
                "native_gemm_f8cm_q8_0_prepack",
                crate::kernels::native_gemm_f8cm_q8_0_prepack_spv(),
                256,
            )
        } else {
            (
                "native_gemm_f8cm_q8_0_prepack_n128",
                crate::kernels::native_gemm_f8cm_q8_0_prepack_n128_spv(),
                128,
            )
        };
        self.label_gemm(name, m, k, n);
        let kern = self.be.kernel_sg(name, spv, 4, 16, 32);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&0u32.to_ne_bytes()); // w_base: unused under -DPREPACK
        // BM=64 (both tiles): one workgroup covers 64 rows x `bn` cols.
        let groups = (m.div_ceil(64) * (n / bn)) as u32;
        self.math(om::FP8);
        self.dispatch(
            kern,
            &[Self::vkb(qa), Self::vkb(w8), Self::vkb(srow), Self::vkb(c)],
            1,
            &push,
            groups,
        );
    }

    /// Prepack a Q8_0 weight tensor into E4M3 (`w8`), block scale BAKED IN — decode-once via
    /// `dqblk` (see `repack_q8_to_f8.comp`), producing the weight buffer
    /// `matmul_f8cm_q8_0_prepacked` reads directly. `w` is the Q8_0 SOURCE weight buffer, `w_base`
    /// the usual element-offset convention into it (fused-QKV slices / stacked-MoE expert offset);
    /// `w8` is written starting at element 0 (the caller's pooled per-shape scratch — see
    /// the INFR_F8_PREPACK arm of the adapter's `f8cm_ok`). `w8` is `[n, k]` E4M3, 1 byte/elem.
    /// Gated by `gemm_f8cm.enabled=true` + `INFR_F8_PREPACK=1`. Repacks EVERY call (no cross-call
    /// weight cache) — a real deployment would cache the repack at load time; this is a per-op
    /// profiling isolation path.
    pub fn repack_q8_to_f8(
        &self,
        w: &dyn Buffer,
        w_base: usize,
        w8: &dyn Buffer,
        n: usize,
        k: usize,
    ) {
        let kern = self.be.kernel(
            "repack_q8_to_f8",
            crate::kernels::repack_q8_to_f8_spv(),
            2,
            12,
        );
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(k as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(w_base as u32).to_ne_bytes());
        let total_blocks = ((n * k) / 32) as u32;
        let groups = total_blocks.div_ceil(256);
        self.rounds(Rounds::WeightFp8);
        self.dispatch_wide(kern, &[Self::vkb(w), Self::vkb(w8)], 1, &push, groups);
    }

    /// `-DSTREAMED` twin of [`Self::repack_q8_to_f8`]: the Q8_0 source is read through
    /// `native_weight_addr.glsl`'s `NW()` chokepoint into the resident arena instead of the bound
    /// binding-0 SSBO (`repack_q8_to_f8.comp`'s STREAMED doc). The vacated binding-0 slot takes a
    /// harmless FILLER (`w8`, the only other buffer this dispatch touches) since the arena is never
    /// bound as a descriptor. Not wired into any production dispatch (verified: no non-test caller)
    /// — it exists ONLY so a parity test can exercise the `_streamed` SPV directly, so it is
    /// compiled out of a normal build (`parity` feature / `test`). Kept `pub` (not `pub(crate)`)
    /// because its sole caller is the `weight_addr_parity` INTEGRATION test, which links the crate
    /// externally.
    #[cfg(any(test, feature = "parity"))]
    pub fn repack_q8_to_f8_at(
        &self,
        arena_addr: u64,
        w_base: usize,
        w8: &dyn Buffer,
        n: usize,
        k: usize,
    ) {
        let kern = self.be.kernel(
            "repack_q8_to_f8_streamed",
            crate::kernels::repack_q8_to_f8_streamed_spv(),
            2,
            20,
        );
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(k as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let total_blocks = ((n * k) / 32) as u32;
        let groups = total_blocks.div_ceil(256);
        self.rounds(Rounds::WeightFp8);
        self.dispatch_wide(kern, &[Self::vkb(w8), Self::vkb(w8)], 1, &push, groups);
    }

    /// Row-wise (whole-K) fp8 (E4M3) activation quantize pass — the activation-scaling step for
    /// `matmul_f8cm_q8_0` (see `quant_f8_row.comp`): ONE f32 scale per row (`srow[m]`), computed
    /// from the row's amax and applied so activations land inside E4M3's +-448 range before the
    /// f32->fp8 cast. Structurally mirrors `quant_q8_row` (one workgroup per row, 256 threads),
    /// but the scale is a pure range rescale (`amax/448`), not a fixed-point quant step.
    pub fn quant_f8_row(
        &self,
        a: &dyn Buffer,
        qa: &dyn Buffer,
        srow: &dyn Buffer,
        m: usize,
        k: usize,
    ) {
        let kq = self.be.kernel_params(
            "quant_f8_row",
            crate::kernels::quant_f8_row_spv(),
            3,
            8,
            self.wg256_params(),
        );
        let mut p = [0u8; 8];
        p[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        p[4..8].copy_from_slice(&(k as u32).to_ne_bytes());
        self.rounds_tail(
            Rounds::ActFp8,
            Outputs {
                full: 0,
                rounded: 2,
            },
        );
        self.dispatch(
            kq,
            &[Self::vkb(a), Self::vkb(qa), Self::vkb(srow)],
            2,
            &p,
            m as u32,
        );
    }

    /// Row-wise (whole-K) int8 activation quantize pass — int8-coopmat GEMM "Idea 2" measurement
    /// variant (see `quant_q8_row.comp` / `native_gemm_i8cm_q8_0.comp`): ONE f16 scale per row
    /// (`dact_row[m]`) instead of `quant_q8`'s per-32-block scale, coarser but block-invariant so
    /// the i8cm kernel can pull it out of its per-block sum. Gated by `INFR_I8_ROW_SCALE=1`; used
    /// only by the int8-coopmat GEMM path, `quant_q8` (every other int8 kernel) is untouched.
    pub fn quant_q8_row(
        &self,
        a: &dyn Buffer,
        qa: &dyn Buffer,
        dact_row: &dyn Buffer,
        m: usize,
        k: usize,
    ) {
        let sg = self.sgp();
        let params = crate::spec::KernelParams::multi(sg, self.capped_warps(sg, 256));
        let kq = self.be.kernel_params(
            "quant_q8_row",
            crate::kernels::quant_q8_row_spv(),
            3,
            8,
            params,
        );
        let mut p = [0u8; 8];
        p[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        p[4..8].copy_from_slice(&(k as u32).to_ne_bytes());
        self.rounds_tail(
            Rounds::ActInt8(Q8_ROW),
            Outputs {
                full: 0,
                rounded: 2,
            },
        );
        self.dispatch(
            kq,
            &[Self::vkb(a), Self::vkb(qa), Self::vkb(dact_row)],
            2,
            &p,
            m as u32,
        );
    }
}
