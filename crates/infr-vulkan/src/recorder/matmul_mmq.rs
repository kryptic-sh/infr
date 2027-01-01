//! The `Recorder`'s dense mmq (int8 dp4a) GEMMs: the narrow and wide tiles.

use super::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// Tiled Q4_K dp4a (mmq) GEMM for a stacked expert: `c = qa·W[w_base]ᵀ` using hardware int8
    /// dot-product (activations pre-quantized via `quant_q8`). `c` is `ceil(m/64)*64` rows. Faster
    /// than the coopmat-f16 `matmul_native` for u4 weights (the dense path's default for u4).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn matmul_mmq_q4k(
        &self,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        if !self.native_k_fits("matmul_mmq_q4k", k) {
            return;
        }
        self.label_gemm("native_gemm_mmq_q4k", m, k, n);
        let kern = self.be.kernel(
            "native_gemm_mmq_q4k",
            crate::kernels::native_gemm_mmq_q4k_spv(),
            5,
            16,
        );
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        let groups = nc_gemm_groups(m, n) as u32;
        self.tag_gemm_wide(crate::work::Family::Int8, m, k, n);
        self.math(om::int8(Q8_PLAIN));
        self.dispatch_wide(
            kern,
            &[
                Self::vkb(qa),
                Self::vkb(dact),
                Self::vkb(sact),
                Self::vkb(w),
                Self::vkb(c),
            ],
            1,
            &push,
            groups,
        );
    }

    /// Tiled Q6_K dp4a (mmq) GEMM for a stacked expert (the MoE down projection): `c = qa·W[w_base]ᵀ`
    /// using hardware int8 dot-product (activations pre-quantized via `quant_q8`; the per-block sum is
    /// unused — Q6_K is symmetric, no min). `c` is `ceil(m/64)*64` rows. Faster than the coopmat-f16
    /// `matmul_native` for u6 weights. Requires `n%64`, and `k%256` so every weight row starts on a
    /// Q6_K superblock (the shader addresses rows by whole 210-byte blocks); `native_k_fits`
    /// enforces only `k%32`, which every Q6_K tensor's `k%256` satisfies.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn matmul_mmq_q6k(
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
        if !self.native_k_fits("matmul_mmq_q6k", k) {
            return;
        }
        self.label_gemm("native_gemm_mmq_q6k", m, k, n);
        let kern = self.be.kernel(
            "native_gemm_mmq_q6k",
            crate::kernels::native_gemm_mmq_q6k_spv(),
            4,
            16,
        );
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        let groups = nc_gemm_groups(m, n) as u32;
        self.tag_gemm_wide(crate::work::Family::Int8, m, k, n);
        self.math(om::int8(Q8_PLAIN));
        self.dispatch_wide(
            kern,
            &[Self::vkb(qa), Self::vkb(dact), Self::vkb(w), Self::vkb(c)],
            1,
            &push,
            groups,
        );
    }

    /// [`Self::matmul_mmq_at`] on the two-code activations (`quant_q8_lo`): one dispatch of the
    /// dtype's `-DACT_LO` tile (`crate::kernels::native_gemm_mmq_lo_spv`), which dots both codes
    /// against each staged weight tile, their terms taken as `form` says (`Q4_0` and `IQ4_XS`
    /// join them before the running sum). `lo` is `[qa, dact, sact, qlo, slo]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub(crate) fn matmul_mmq_lo_at(
        &self,
        dtype: infr_core::DType,
        form: crate::kernels::LoForm,
        lo: [&dyn Buffer; 5],
        arena_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        if !self.native_k_fits("matmul_mmq_lo_at", k) {
            return;
        }
        let (name, spv) = crate::kernels::native_gemm_mmq_lo_spv(dtype, form)
            .expect("matmul_mmq_lo_at: dtype gated by native_gemm_mmq_lo_spv");
        let [qa, dact, sact, qlo, slo] = lo;
        let needs_sact = infr_core::tensor::moe_mmq_needs_sact(dtype);
        self.label_gemm(name, m, k, n);
        // The weight slot takes a filler (`qa`), as in `matmul_mmq_at`.
        let bufs: Vec<vk::DescriptorBufferInfo> = if needs_sact {
            [qa, dact, sact, qa, qlo, slo, c].map(Self::vkb).to_vec()
        } else {
            [qa, dact, qa, qlo, c].map(Self::vkb).to_vec()
        };
        let kern = self.be.kernel(name, spv, bufs.len(), 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let groups = nc_gemm_groups(m, n) as u32;
        self.tag_gemm_wide(crate::work::Family::Int8, m, k, n);
        self.math(om::int8(Q8_TWO_CODE));
        self.dispatch_wide(kern, &bufs, 1, &push, groups);
    }

    /// [`Self::matmul_mmq_at`] reading a bound weight buffer `w` at its own BDA address. No
    /// production caller: the adapter's `nc_prefill_gemm` (the resident non-coopmat tier and the
    /// streamed route alike) calls `matmul_mmq_at` with the address itself. Kept for the parity
    /// tests that hold a weight buffer rather than an address.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_mmq(
        &self,
        dtype: infr_core::DType,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: matmul_mmq requires a u64 BDA device address");
        self.matmul_mmq_at(dtype, qa, dact, sact, arena_addr, w_base, c, m, k, n);
    }

    /// Dtype-generic DENSE dp4a (mmq) tiled GEMM: `c = qa·W[w_base]ᵀ` for ANY
    /// `infr_core::tensor::MOE_MMQ_DTYPES` member and the Bonsai 1-bit/ternary formats (`Q1_0`,
    /// `PQ1_0`, `TQ1_0`, `PTQ1_0`), the weight read by 64-bit address `arena_addr`
    /// (a resident weight's BDA or a streamed pool slot's arena base). The adapter's
    /// `nc_prefill_gemm` dispatches it for the non-coopmat prefill tier (`NcGemm::Mmq`: no usable
    /// f16 coopmat, packed int8 dot present — Intel Arc/ANV, integrated GPUs) and for a streamed
    /// Q4_K Linear on a coopmat device that no warp tile covers. Builds come from
    /// `crate::kernels::native_gemm_mmq_dense_spv`: activations pre-quantized via `quant_q8`, `c`
    /// is `ceil(m/64)*64` rows, requires `n%64`, `k%32`. `sact` (the per-32-block code sum) is
    /// always passed but bound ONLY for the min-carrying dtypes
    /// (`infr_core::tensor::moe_mmq_needs_sact` — the same SSOT the `_xp` expert dispatch uses;
    /// Q2_K self-computes its narrower Σx in-shader). Same arena-by-address convention as
    /// [`Self::linear_native_at`]: the weight SSBO slot takes a small FILLER (`qa`), since the
    /// arena is never bound as a descriptor.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_mmq_at(
        &self,
        dtype: infr_core::DType,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.matmul_mmq_quant_at(
            dtype, Q8_PLAIN, qa, dact, sact, arena_addr, w_base, c, None, m, k, n,
        );
    }

    /// [`Self::matmul_mmq_at`] on codes the quantizer `quant` wrote, which its tag declares: the
    /// plain quantizer's, or one code of the two-code activations, which `gemm.mmq_lo`'s two-pass
    /// arm reads one pass at a time. `residual`: fused `c = residual + qa·Wᵀ` through the dense
    /// `-DUSE_RES` build, one residual row per output row (`[m, n]`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, what picks the kernel, and the \
                  quantizer its precision tag declares"
    )]
    pub(crate) fn matmul_mmq_quant_at(
        &self,
        dtype: infr_core::DType,
        quant: infr_core::precision::Int8Quant,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        m: usize,
        k: usize,
        n: usize,
    ) {
        if !self.native_k_fits("matmul_mmq_at", k) {
            return;
        }
        let (name, spv) = crate::kernels::native_gemm_mmq_dense_spv(dtype, residual.is_some())
            .expect("matmul_mmq_at: dtype gated by native_gemm_mmq_dense_spv");
        let needs_sact = infr_core::tensor::moe_mmq_needs_sact(dtype);
        self.label_gemm(name, m, k, n);
        let mut bufs = vec![Self::vkb(qa), Self::vkb(dact)];
        if needs_sact {
            bufs.push(Self::vkb(sact));
        }
        // Weight slot takes a `qa` filler (the arena is read by address, never bound).
        bufs.push(Self::vkb(qa));
        if let Some(r) = residual {
            bufs.push(Self::vkb(r));
        }
        bufs.push(Self::vkb(c));
        let kern = self.be.kernel(name, spv, bufs.len(), 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let groups = nc_gemm_groups(m, n) as u32;
        self.tag_gemm_wide(crate::work::Family::Int8, m, k, n);
        self.math(om::int8(quant));
        self.dispatch_wide(kern, &bufs, 1, &push, groups);
    }

    /// Wide, low-register non-coopmat dp4a prefill MMQ GEMM (`native_gemm_mmq_wide.comp`):
    /// `c[m, n] = qa·W[w_base]ᵀ` with `tile` in `{Tile128x64, Tile128x128}` and weights read by
    /// 64-bit BDA address `arena_addr`. Writes only the `m` real rows of `c`; activation reads
    /// clamp to `m - 1` so 64-row-padded `mmq_*` scratch stays in bounds.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub(crate) fn matmul_mmq_wide_at(
        &self,
        dtype: infr_core::DType,
        tile: crate::kernels::MmqWideTile,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.matmul_mmq_wide_codes(
            dtype,
            tile,
            [qa, dact, sact],
            None,
            arena_addr,
            w_base,
            c,
            m,
            k,
            n,
        );
    }

    /// [`Self::matmul_mmq_wide_at`] on two-code activations (`quant_q8_lo`, `-DACT_LO`): `lo` is
    /// `[qa, dact, sact, qlo, slo]`, dotted in one dispatch against each staged weight tile.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub(crate) fn matmul_mmq_wide_lo_at(
        &self,
        dtype: infr_core::DType,
        tile: crate::kernels::MmqWideTile,
        form: crate::kernels::LoForm,
        lo: [&dyn Buffer; 5],
        arena_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let [qa, dact, sact, qlo, slo] = lo;
        self.matmul_mmq_wide_codes(
            dtype,
            tile,
            [qa, dact, sact],
            Some((form, [qlo, slo])),
            arena_addr,
            w_base,
            c,
            m,
            k,
            n,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    fn matmul_mmq_wide_codes(
        &self,
        dtype: infr_core::DType,
        tile: crate::kernels::MmqWideTile,
        codes: [&dyn Buffer; 3],
        lo: Option<(crate::kernels::LoForm, [&dyn Buffer; 2])>,
        arena_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let form = lo.map(|(form, _)| form);
        let (name, spv) = crate::kernels::native_gemm_mmq_wide_spv(dtype, tile, form)
            .unwrap_or_else(|| {
                panic!("matmul_mmq_wide: no build for ({dtype:?}, {tile:?}, lo={form:?})")
            });
        let bm = tile.bm().expect("enabled tile has bm");
        let bn = tile.bn().expect("enabled tile has bn");
        let w_align = match dtype {
            infr_core::DType::Q4K
            | infr_core::DType::Q5K
            | infr_core::DType::Q6K
            | infr_core::DType::Tq1_0
            | infr_core::DType::Iq4Xs
            | infr_core::DType::Iq2S
            | infr_core::DType::Iq3S => 256,
            infr_core::DType::Pq2_0 | infr_core::DType::Q1_0 | infr_core::DType::Ptq1_0 => 128,
            infr_core::DType::Q2_0 | infr_core::DType::Pq1_0 => 64,
            _ => 32,
        };
        let k_align = match dtype {
            infr_core::DType::Pq2_0 | infr_core::DType::Q1_0 | infr_core::DType::Ptq1_0 => 128,
            infr_core::DType::Tq1_0 | infr_core::DType::Iq4Xs => 256,
            _ => 64,
        };
        assert!(
            m > 0 && k != 0 && k.is_multiple_of(k_align) && n != 0 && n.is_multiple_of(bn),
            "{name}: invalid shape (m={m}, k={k}, n={n}, bn={bn}, k_align={k_align})"
        );
        assert!(
            w_base.is_multiple_of(w_align),
            "{name}: w_base ({w_base}) must be a multiple of {w_align}"
        );
        let [qa, dact, sact] = codes;
        let has_sact = matches!(
            dtype,
            infr_core::DType::Q4K
                | infr_core::DType::Q5K
                | infr_core::DType::Q5_1
                | infr_core::DType::Q4_1
        );
        let mut bufs = Vec::with_capacity(6);
        bufs.push(Self::vkb(qa));
        bufs.push(Self::vkb(dact));
        if has_sact {
            bufs.push(Self::vkb(sact));
        }
        if let Some((_, [qlo, slo])) = lo {
            bufs.push(Self::vkb(qlo));
            if has_sact {
                bufs.push(Self::vkb(slo));
            }
        }
        bufs.push(Self::vkb(c));
        self.label_gemm(name, m, k, n);
        let kern = self.be.kernel(name, spv, bufs.len(), 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let groups = (m.div_ceil(bm) * (n / bn)) as u32;
        self.tag_gemm_wide(crate::work::Family::Int8, m, k, n);
        self.math(om::int8(if lo.is_some() { Q8_TWO_CODE } else { Q8_PLAIN }));
        self.dispatch_wide(kern, &bufs, 1, &push, groups);
    }
}
