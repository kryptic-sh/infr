//! The `Recorder`'s coopmat matrix multiplies: the projection and native-block GEMMs and their
//! split-K form.

use super::*;

/// The dense-GEMM dispatch name for `base`: its `_res` residual-epilogue twin when the fused
/// `Linear+Add` epilogue is in use.
fn gemm_res_name<'a>(base: &'a str, residual: Option<&dyn Buffer>) -> std::borrow::Cow<'a, str> {
    match residual {
        Some(_) => std::borrow::Cow::Owned(format!("{base}_res")),
        None => std::borrow::Cow::Borrowed(base),
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// Prefill projection GEMM: `c[m,n] = a[m,k] · Wᵀ` on the matrix cores (coopmat). `a` is f32;
    /// `wq` is the f16 weight, packed 2/u32. `c` MUST be allocated `ceil(m/64)*64` rows (the kernel
    /// writes padded rows as 0). `n%64==0`, `k%32==0`.
    pub fn matmul_proj(
        &self,
        a: &dyn Buffer,
        wq: &dyn Buffer,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let arena_addr = wq
            .device_addr()
            .expect("resident-BDA weight: matmul_proj requires a u64 BDA device address");
        self.matmul_proj_at(a, arena_addr, c, m, k, n);
    }

    /// `-DSTREAMED` twin of [`Self::matmul_proj`] (the coopmat f16 projection GEMM: see
    /// `native_gemm_f16.comp`'s STREAMED doc). Same arena-by-address convention as
    /// [`Self::matmul_mmq_at`] — the resident build's weight-SSBO slot (binding 1) takes a
    /// harmless FILLER (`a`) since the arena is never bound as a descriptor. The adapter's
    /// `float_linear` dispatches it for resident and streamed f16 weights alike.
    pub fn matmul_proj_at(
        &self,
        a: &dyn Buffer,
        arena_addr: u64,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.matmul_proj_at_impl(a, None, arena_addr, c, m, k, n);
    }

    /// [`Self::matmul_proj_at`] with per-row power-of-two activation scaling (`-DACT_SCALE`,
    /// `gemm.act_scale = row`): reads `srow[0..m]` written by [`Self::row_scale_f16`], scales
    /// activations by `2^-e` in the staging loop, and multiplies scaled output rows by `srow[row]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn matmul_proj_at_scaled(
        &self,
        a: &dyn Buffer,
        srow: &dyn Buffer,
        arena_addr: u64,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.matmul_proj_at_impl(a, Some(srow), arena_addr, c, m, k, n);
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    fn matmul_proj_at_impl(
        &self,
        a: &dyn Buffer,
        srow: Option<&dyn Buffer>,
        arena_addr: u64,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let base = gemm_proj_kernel(self.tuning(), m, n);
        let (name, spv, tiles_n) =
            if crate::kernels::f16_coopmat2_gemm_ok(self.be.caps(), self.tuning()) {
                let (name, spv) = crate::kernels::native_gemm_f16_cm2_spv(srow.is_some());
                (name, spv, n / 64)
            } else {
                match (base, srow.is_some()) {
                    ("native_gemm_warp_f16", false) => (
                        "native_gemm_warp_f16",
                        crate::kernels::native_gemm_warp_f16_spv(),
                        n / 256,
                    ),
                    ("native_gemm_warp_f16", true) => (
                        "native_gemm_warp_f16_srow",
                        crate::kernels::native_gemm_warp_f16_srow_spv(),
                        n / 256,
                    ),
                    ("native_gemm_warp_f16_fa", false) => (
                        "native_gemm_warp_f16_fa",
                        crate::kernels::native_gemm_warp_f16_fa_spv(),
                        n / 256,
                    ),
                    ("native_gemm_warp_f16_fa", true) => (
                        "native_gemm_warp_f16_fa_srow",
                        crate::kernels::native_gemm_warp_f16_fa_srow_spv(),
                        n / 256,
                    ),
                    ("native_gemm_f16", false) => (
                        "native_gemm_f16",
                        crate::kernels::native_gemm_f16_spv(),
                        n / 64,
                    ),
                    ("native_gemm_f16", true) => (
                        "native_gemm_f16_srow",
                        crate::kernels::native_gemm_f16_srow_spv(),
                        n / 64,
                    ),
                    ("native_gemm_f16_fa", false) => (
                        "native_gemm_f16_fa",
                        crate::kernels::native_gemm_f16_fa_spv(),
                        n / 64,
                    ),
                    ("native_gemm_f16_fa", true) => (
                        "native_gemm_f16_fa_srow",
                        crate::kernels::native_gemm_f16_fa_srow_spv(),
                        n / 64,
                    ),
                    (other, _) => unreachable!("gemm_proj_kernel named `{other}`"),
                }
            };
        self.label_gemm(name, m, k, n);
        let nbufs = if srow.is_some() { 4 } else { 3 };
        let kern = self.be.kernel_sg(name, spv, nbufs, 20, 32);
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let groups = (m.div_ceil(64) * tiles_n) as u32; // both kernels use BM=64
        self.math(if srow.is_some() {
            om::f16_row_scaled_operand(infr_core::DType::F16)
        } else {
            om::f16_operand(infr_core::DType::F16)
        });
        let mut bufs = vec![Self::vkb(a), Self::vkb(a)];
        if let Some(s) = srow {
            bufs.push(Self::vkb(s));
        }
        bufs.push(Self::vkb(c));
        self.dispatch(kern, &bufs, 1, &push, groups);
    }

    /// Native-block projection GEMM `c = a · Wᵀ` for prefill: raw GGUF blocks dequantized in-shader
    /// during coopmat tiled staging (decode-once per weight element, reused across the 64-row tile).
    /// `c` is allocated `ceil(m/64)*64` rows. Requires `n%64==0`, `k%32==0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_native(
        &self,
        dtype: infr_core::DType,
        a: &dyn Buffer,
        w: &dyn Buffer,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let w_addr = w
            .device_addr()
            .expect("resident-BDA weight: matmul_native requires a u64 BDA device address");
        self.matmul_native_off(dtype, a, w_addr, 0, c, m, k, n);
    }

    /// Native-block tiled coopmat GEMM reading the weight from element offset `w_base` — lets one
    /// stacked MoE expert tensor serve all experts (`w_base = expert_id * out_f * in_f`), so each
    /// expert weight is decoded ONCE and reused across the 64-row tile (vs the per-row GEMV re-read).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_native_off(
        &self,
        dtype: infr_core::DType,
        a: &dyn Buffer,
        // The weight's 64-bit base address: a resident weight's own BDA address
        // (`w.device_addr()`), or a dense-pager streamed block's slot base in the pager arena (see
        // the adapter's `quant_linear`). The picked tile reads the weight by this address
        // (native_weight_addr.glsl); it is never bound as a descriptor.
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.matmul_native_off_impl(dtype, a, None, w_addr, w_base, c, None, m, k, n);
    }

    /// [`Self::matmul_native_off`] with per-row power-of-two activation scaling (`-DACT_SCALE`,
    /// `gemm.act_scale = row`): reads `srow[0..m]` written by [`Self::row_scale_f16`], scales
    /// activations by `2^-e` in the staging loop, and multiplies scaled output rows by `srow[row]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_native_off_scaled(
        &self,
        dtype: infr_core::DType,
        a: &dyn Buffer,
        srow: &dyn Buffer,
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.matmul_native_off_impl(dtype, a, Some(srow), w_addr, w_base, c, None, m, k, n);
    }

    /// [`Self::matmul_native_off`] with the fused `Linear+Add` residual epilogue (`-DUSE_RES`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_native_off_res(
        &self,
        dtype: infr_core::DType,
        a: &dyn Buffer,
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        residual: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.matmul_native_off_impl(dtype, a, None, w_addr, w_base, c, Some(residual), m, k, n);
    }

    /// [`Self::matmul_native_off_res`] with per-row power-of-two activation scaling
    /// (`-DUSE_RES -DACT_SCALE`, `gemm.act_scale = row`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_native_off_res_scaled(
        &self,
        dtype: infr_core::DType,
        a: &dyn Buffer,
        srow: &dyn Buffer,
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        residual: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.matmul_native_off_impl(
            dtype,
            a,
            Some(srow),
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
    fn matmul_native_off_impl(
        &self,
        dtype: infr_core::DType,
        a: &dyn Buffer,
        srow: Option<&dyn Buffer>,
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        m: usize,
        k: usize,
        n: usize,
    ) {
        // Large-warptile variant (8-warp BM=64×BN=256): 4× the math per staged A-row / decoded
        // W-column vs the 64×64 tile, and the extra warps hide the dequant latency. Needs k%32;
        // only the hot formats are compiled — everything else stays on the 64×64 kernel.
        // Tile pick: the wide BN=256 tile when its grid fills the device, else the NARROW BN=128
        // tile (same per-thread math, 2× the workgroups) — n=1024/2048 GEMMs underfilled a 96-wg
        // part at 5-9 TFLOPS with the wide tile. `gemm_warp.enabled=false` forces the 64×64 tile (A/B).
        // Empirically the wide tile only wins once its own grid saturates (~2× device capacity).
        let use_wide = gemm_warp_use_wide_off(self.tuning(), m, n);
        // `Some(bn)` selects a warptile (BN=256 wide or BN=128 narrow) for `dtype`; `None` falls
        // back to the 64×64 kernel. The getters report tile availability only — weights are read by
        // 64-bit address via the `_streamed` twin below, so no resident SPV is loaded here.
        let warp = if k.is_multiple_of(32) && self.tuning().gemm_warp_enabled {
            if use_wide {
                crate::kernels::native_gemm_warp_kernel_name(dtype).map(|_| 256usize)
            } else if n.is_multiple_of(128) && k.is_multiple_of(64) {
                // The narrow tile's k-stage is 64 wide with no tail guard.
                crate::kernels::native_gemm_warp_n128_kernel_name(dtype).map(|_| 128usize)
            } else if n.is_multiple_of(64) && k.is_multiple_of(64) {
                crate::kernels::native_gemm_warp_n64_kernel_name(dtype).map(|_| 64usize)
            } else {
                None
            }
        } else {
            None
        };
        // Resident tile NAME the arena-addressed `_streamed` twin keys off (`native_gemm_spv`
        // below) — the pick stays 1:1 with the resident tables, but nothing binds a resident SSBO.
        let name = match (warp, dtype) {
            (Some(256), infr_core::DType::Bf16) => "native_gemm_warp_bf16",
            (Some(256), infr_core::DType::Q3K) => "native_gemm_warp_q3k",
            (Some(256), infr_core::DType::Q5_0) => "native_gemm_warp_q5_0",
            (Some(256), infr_core::DType::Q5_1) => "native_gemm_warp_q5_1",
            (Some(256), infr_core::DType::Iq4Nl) => "native_gemm_warp_iq4nl",
            (Some(256), infr_core::DType::Iq4Xs) => "native_gemm_warp_iq4xs",
            (Some(256), infr_core::DType::Q2K) => "native_gemm_warp_q2k",
            (Some(256), infr_core::DType::Q4_0) => "native_gemm_warp_q4_0",
            (Some(256), infr_core::DType::Q4_1) => "native_gemm_warp_q4_1",
            (Some(256), infr_core::DType::Mxfp4) => "native_gemm_warp_mxfp4",
            (Some(256), infr_core::DType::Nvfp4) => "native_gemm_warp_nvfp4",
            (Some(256), infr_core::DType::Iq2S) => "native_gemm_warp_iq2s",
            (Some(256), infr_core::DType::Iq3S) => "native_gemm_warp_iq3s",
            (Some(256), infr_core::DType::Q4K) => "native_gemm_warp_q4k",
            (Some(256), infr_core::DType::Q5K) => "native_gemm_warp_q5k",
            (Some(256), infr_core::DType::Q6K) => "native_gemm_warp_q6k",
            (Some(256), infr_core::DType::Q8_0) => "native_gemm_warp_q8_0",
            (Some(64), infr_core::DType::Q8_0) => "native_gemm_warp_q8_0_n64",
            (Some(_), infr_core::DType::Bf16) => "native_gemm_warp_bf16_n128",
            (Some(_), infr_core::DType::Q3K) => "native_gemm_warp_q3k_n128",
            (Some(_), infr_core::DType::Q5_0) => "native_gemm_warp_q5_0_n128",
            (Some(_), infr_core::DType::Q5_1) => "native_gemm_warp_q5_1_n128",
            (Some(_), infr_core::DType::Iq4Nl) => "native_gemm_warp_iq4nl_n128",
            (Some(_), infr_core::DType::Iq4Xs) => "native_gemm_warp_iq4xs_n128",
            (Some(_), infr_core::DType::Q2K) => "native_gemm_warp_q2k_n128",
            (Some(_), infr_core::DType::Q4_0) => "native_gemm_warp_q4_0_n128",
            (Some(_), infr_core::DType::Q4_1) => "native_gemm_warp_q4_1_n128",
            (Some(_), infr_core::DType::Mxfp4) => "native_gemm_warp_mxfp4_n128",
            (Some(_), infr_core::DType::Nvfp4) => "native_gemm_warp_nvfp4_n128",
            (Some(_), infr_core::DType::Iq2S) => "native_gemm_warp_iq2s_n128",
            (Some(_), infr_core::DType::Iq3S) => "native_gemm_warp_iq3s_n128",
            (Some(_), infr_core::DType::Q4K) => "native_gemm_warp_q4k_n128",
            (Some(_), infr_core::DType::Q5K) => "native_gemm_warp_q5k_n128",
            (Some(_), infr_core::DType::Q6K) => "native_gemm_warp_q6k_n128",
            (Some(_), infr_core::DType::Q8_0) => "native_gemm_warp_q8_0_n128",
            _ => crate::linear::native_gemm_kernel_name(dtype),
        };
        let base_name =
            crate::kernels::native_gemm_routed_name(name, self.tuning().gemm_coopmat_fresh_acc);
        let name = gemm_res_name(base_name, residual);
        let name = match srow {
            Some(_) => std::borrow::Cow::Owned(format!("{name}_srow")),
            None => name,
        };
        self.label_gemm(&name, m, k, n);
        // The weight is read by its 64-bit address (`w_addr`): the SAME tile the name pick chose,
        // arena base appended to the push, `a` bound as the binding-1 filler (the kernel reads the
        // weight by address, never an SSBO — the arena is NEVER bound as a descriptor).
        let (kname, kspv) = crate::kernels::native_gemm_spv(&name);
        let push_size: u32 = 24;
        let nbufs = 3 + usize::from(residual.is_some()) + usize::from(srow.is_some());
        let kern = self.be.kernel_sg(kname, kspv, nbufs, push_size, 32);
        let groups_n = match warp {
            Some(bn) => n / bn,
            None => n / 64,
        };
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(w_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((w_addr >> 32) as u32).to_ne_bytes());
        let groups = (m.div_ceil(64) * groups_n) as u32;
        self.tag_gemm(crate::work::Family::Matrix, m, k, n);
        self.math(if srow.is_some() {
            om::f16_row_scaled_operand(dtype)
        } else {
            om::f16_operand(dtype)
        });
        let mut bufs = vec![Self::vkb(a), Self::vkb(a)];
        if let Some(r) = residual {
            bufs.push(Self::vkb(r));
        }
        if let Some(s) = srow {
            bufs.push(Self::vkb(s));
        }
        bufs.push(Self::vkb(c));
        self.dispatch(kern, &bufs, 1, &push[..push_size as usize], groups);
    }

    /// 8x8x16-fragment coopmat warptile GEMM (`_cm8` builds — Intel Arc/ANV XMX). One fixed tile:
    /// NARROW_N+BM32 (BM=32, BN=128, BK=64) with CM_M=CM_N=8 fragments, 128 threads pinned at
    /// subgroup size 16 (8 subgroups keep the kernel's 8-warp index math; DG2's `dpas` itself is
    /// SIMD8-native, the width [`Self::matmul_float_cm8_at`] pins). Caller (the adapter's `cm8_ok`
    /// gate) guarantees: `gemm.cm8` is on, the device's selected f16 coopmat
    /// shape is 8x8x16 (`caps.f16_coopmat_8x8()` — never true on RADV), n%128==0, k%64==0, and
    /// the `_cm8` SPIR-V exists for `dtype`. No wide/split-K/A_GLOBAL variants yet — this is the
    /// minimal plumbing-proof tier; widen after the first A770/B580 A/B reports.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_native_cm8(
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
        self.matmul_native_cm8_impl(dtype, a, w, w_base, c, None, m, k, n);
    }

    /// [`Self::matmul_native_cm8`] with the fused `Linear+Add` residual epilogue (`-DUSE_RES`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_native_cm8_res(
        &self,
        dtype: infr_core::DType,
        a: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        c: &dyn Buffer,
        residual: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.matmul_native_cm8_impl(dtype, a, w, w_base, c, Some(residual), m, k, n);
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    fn matmul_native_cm8_impl(
        &self,
        dtype: infr_core::DType,
        a: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        c: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let (name, spv) = match residual.is_some() {
            false => crate::kernels::native_gemm_warp_cm8_build_spv(dtype),
            true => crate::kernels::native_gemm_warp_cm8_res_build_spv(dtype),
        }
        .expect("cm8 GEMM spv");
        self.label_gemm(name, m, k, n);
        let nbufs = if residual.is_some() { 4 } else { 3 };
        let kern = self.be.kernel_sg(name, spv, nbufs, 16, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        // BM=32 row tiles × BN=128 column tiles (the kernel zero-pads A rows past `m`; C pad rows
        // land in the adapter's ceil(m/64)*64-row padded dst, same convention as the 16x16x16
        // warptiles).
        let groups = (m.div_ceil(32) * (n / 128)) as u32;
        self.tag_gemm(crate::work::Family::Matrix, m, k, n);
        self.math(om::f16_operand(dtype));
        let mut bufs = vec![Self::vkb(a), Self::vkb(w)];
        if let Some(r) = residual {
            bufs.push(Self::vkb(r));
        }
        bufs.push(Self::vkb(c));
        self.dispatch(kern, &bufs, 1, &push, groups);
    }

    /// The 8x8x16 float prefill GEMM (`native_gemm_warp_f16.comp`'s `-DCM8` builds, Intel
    /// DG2/Alchemist XMX): `c[m,n] = a[m,k] · Wᵀ`, `a` f32 and `W` the F16 or BF16 weight starting
    /// at element `w_base` of the address `w_addr`. One fixed 64x64 tile at a pinned subgroup of 8,
    /// the width DG2's `dpas` runs at. Takes any `m`, `n` and `k`, and an odd `w_base`, and writes
    /// nothing outside `[m, n]`. The caller (the adapter's `float_cm8_ok`) guarantees that the
    /// device's tile for `dtype` is 8x8x16 and that it can pin 8.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_float_cm8_at(
        &self,
        dtype: infr_core::DType,
        a: &dyn Buffer,
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        // The build with wide staging reads wherever its reads are aligned.
        let wide_reads = k.is_multiple_of(8) && w_base.is_multiple_of(2);
        let (name, spv) = crate::kernels::native_gemm_float_cm8_spv(dtype, wide_reads)
            .expect("matmul_float_cm8_at: dtype gated by float_cm8_ok");
        self.label_gemm(name, m, k, n);
        let kern = self.be.kernel_sg(name, spv, 3, 24, 8);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(w_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((w_addr >> 32) as u32).to_ne_bytes());
        let groups = (m.div_ceil(64) * n.div_ceil(64)) as u32;
        // The shader reads `gl_NumWorkGroups`, so the work bound must know the grid is a wide one.
        self.tag_gemm_wide(crate::work::Family::Matrix, m, k, n);
        self.math(if dtype == infr_core::DType::Bf16 {
            om::bf16_operand(infr_core::DType::Bf16)
        } else {
            om::f16_operand(infr_core::DType::F16)
        });
        self.dispatch_wide(
            kern,
            &[Self::vkb(a), Self::vkb(a), Self::vkb(c)],
            1,
            &push,
            groups,
        );
    }

    /// [`matmul_native_off`](Self::matmul_native_off) with A already converted to f16 (padded to
    /// ceil(m/64)·64 rows) — the A_GLOBAL warptiles coopMatLoad A straight from global, dropping
    /// the As stage/LDS (occupancy 2→3 wgs/WGP: ~1.5x on the 8B shapes). Same tile pick as the
    /// f32 path; caller guarantees k%64==0 for the narrow tile (k%32==0 for the wide one),
    /// n%128==0 and that the _ag SPIR-V exists for `dtype`
    /// (`native_gemm_warp_ag_kernel_name(dtype).is_some()`). Numerics are bit-identical to the f32
    /// path: the staging loop rounded A to f16 anyway, and the MMA order is unchanged.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_native_f16a(
        &self,
        dtype: infr_core::DType,
        a16: &dyn Buffer,
        // The weight's 64-bit base address — see `matmul_native_off`'s `w_addr` doc.
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.matmul_native_f16a_impl(dtype, a16, None, w_addr, w_base, c, None, None, m, k, n);
    }

    /// [`Self::matmul_native_f16a`] with the fused in-place final-logit softcap epilogue
    /// (`-DSOFTCAP`): `c` is softcapped in place (`y = cap · tanh(y / cap)`) in the same dispatch,
    /// absorbing the standalone `Op::Softcap` of a `Linear(dst) → Softcap(x = dst, dst = dst)`
    /// pair. The `-DSOFTCAP` builds exist only for the plain BM=64 A_GLOBAL n128 warp tile.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_native_f16a_softcap(
        &self,
        dtype: infr_core::DType,
        a16: &dyn Buffer,
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
        cap: f32,
    ) {
        self.matmul_native_f16a_impl(
            dtype,
            a16,
            None,
            w_addr,
            w_base,
            c,
            None,
            Some(cap),
            m,
            k,
            n,
        );
    }

    /// [`Self::matmul_native_f16a`] with per-row power-of-two activation scaling (`-DACT_SCALE`,
    /// `gemm.act_scale = row`): reads `srow[0..m]` written by [`Self::store_f16_row`] and
    /// multiplies scaled output rows by `srow[row]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_native_f16a_scaled(
        &self,
        dtype: infr_core::DType,
        a16: &dyn Buffer,
        srow: &dyn Buffer,
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.matmul_native_f16a_impl(
            dtype,
            a16,
            Some(srow),
            w_addr,
            w_base,
            c,
            None,
            None,
            m,
            k,
            n,
        );
    }

    /// [`Self::matmul_native_f16a_softcap`] with per-row power-of-two activation scaling
    /// (`-DSOFTCAP -DACT_SCALE`, `gemm.act_scale = row`): the scaled row is softcapped after the
    /// `srow` multiply and before the tanh, as the split pair does.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_native_f16a_softcap_scaled(
        &self,
        dtype: infr_core::DType,
        a16: &dyn Buffer,
        srow: &dyn Buffer,
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
        cap: f32,
    ) {
        self.matmul_native_f16a_impl(
            dtype,
            a16,
            Some(srow),
            w_addr,
            w_base,
            c,
            None,
            Some(cap),
            m,
            k,
            n,
        );
    }

    /// [`Self::matmul_native_f16a`] with the fused `Linear+Add` residual epilogue (`-DUSE_RES`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_native_f16a_res(
        &self,
        dtype: infr_core::DType,
        a16: &dyn Buffer,
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        residual: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.matmul_native_f16a_impl(
            dtype,
            a16,
            None,
            w_addr,
            w_base,
            c,
            Some(residual),
            None,
            m,
            k,
            n,
        );
    }

    /// [`Self::matmul_native_f16a_res`] with per-row power-of-two activation scaling
    /// (`-DUSE_RES -DACT_SCALE`, `gemm.act_scale = row`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_native_f16a_res_scaled(
        &self,
        dtype: infr_core::DType,
        a16: &dyn Buffer,
        srow: &dyn Buffer,
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        residual: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.matmul_native_f16a_impl(
            dtype,
            a16,
            Some(srow),
            w_addr,
            w_base,
            c,
            Some(residual),
            None,
            m,
            k,
            n,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    fn matmul_native_f16a_impl(
        &self,
        dtype: infr_core::DType,
        a16: &dyn Buffer,
        srow: Option<&dyn Buffer>,
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        softcap: Option<f32>,
        m: usize,
        k: usize,
        n: usize,
    ) {
        // The BN=128 (n128) ag tile beats the BN=256 (wide) ag tile on EVERY shape this decision
        // can reach, measured on RDNA3 (7900 XTX): the wide tile's WN=64 → 2×4 = 8 accumulator
        // coopmat frags per warp cost enough VGPRs to drop occupancy, and the wide-square n=4096
        // shapes (o-proj, down) land at exactly ceil(m/64)·(n/256) = 128 workgroups — one
        // under-filled wave on the 48-WGP part. Halving the N tile doubles the workgroups AND
        // halves the accumulator footprint.
        //
        // The old gate `use_wide = wide_grid >= 128` had the crossover BACKWARDS: the
        // `wide_n128_crossover_sweep` bench shows n128 wins across the whole wide_grid >= 128
        // regime (the ONLY regime the old gate picked wide) — 8B o 40→70 TF, gate+up 53→77 TF,
        // down 42→73 TF, and the shallow-k small-model shapes too (1152×13824 43→68 TF,
        // 1024×6144 53→69 TF). The wide tile only edges n128 on wide_grid < 128 (small-N) shapes,
        // which the old code ALREADY routed to n128 and which production sends to split-K anyway —
        // so no shape reachable here prefers wide. In-model pp512: 8B +27%, qwen35-4B +10%,
        // gemma-4-E2B +10%; gemma-3-1b/qwen3-0.6b flat (their hot GEMMs are Q5_0 off this path /
        // split-K). Bit-identical to the wide tile (both BK=64, same k-accumulation order).
        // `gemm_warp.wide_tile` restores the old BN=256 tile for A/B.
        let (use_wide, small_bm, bm16) = gemm_warp_tile_choice(self.tuning(), m, n);
        let n128 = n.is_multiple_of(128);
        let bm16 = (bm16 && n128)
            .then(|| crate::kernels::native_gemm_warp_n128_ag_bm16_kernel_name(dtype))
            .flatten();
        let bm32 = small_bm
            .then(|| {
                if n128 {
                    crate::kernels::native_gemm_warp_n128_ag_bm32_kernel_name(dtype)
                } else {
                    crate::kernels::native_gemm_warp_n64_ag_bm32_kernel_name(dtype)
                }
            })
            .flatten();
        // Resident A_GLOBAL tile NAME the `_streamed` twin keys off — the weight is read by 64-bit
        // address, so nothing binds a resident SSBO; the getters report the tile name/availability.
        assert!(
            use_wide || k.is_multiple_of(64),
            "matmul_native_f16a: the narrow tile stages k 64 at a time (got k={k})"
        );
        let (name, bn, bm): (&str, usize, usize) = if use_wide {
            (
                crate::kernels::native_gemm_warp_ag_kernel_name(dtype).expect("ag name"),
                256,
                64,
            )
        } else if let Some(name) = bm16 {
            (name, 128, 16)
        } else if let Some(name) = bm32 {
            (name, if n128 { 128 } else { 64 }, 32)
        } else if n128 {
            (
                crate::kernels::native_gemm_warp_n128_ag_kernel_name(dtype).expect("ag n128 name"),
                128,
                64,
            )
        } else {
            (
                crate::kernels::native_gemm_warp_n64_ag_kernel_name(dtype).expect("ag n64 name"),
                64,
                64,
            )
        };
        let base_name =
            crate::kernels::native_gemm_routed_name(name, self.tuning().gemm_coopmat_fresh_acc);
        let is_softcap_tile = gemm_warp_softcap_tile(self.tuning(), dtype, m, n);
        assert!(
            softcap.is_none() || (residual.is_none() && is_softcap_tile),
            "matmul_native_f16a: the softcap epilogue builds exist only for the BM=64 n128 A_GLOBAL tile \
             (got wide={use_wide}, bm16={}, bm32={}, n128={n128}, residual={})",
            bm16.is_some(),
            bm32.is_some(),
            residual.is_some(),
        );
        let name = match (residual, softcap) {
            (Some(_), _) => std::borrow::Cow::Owned(format!("{base_name}_res")),
            (None, Some(_)) => std::borrow::Cow::Owned(format!("{base_name}_softcap")),
            (None, None) => std::borrow::Cow::Borrowed(base_name),
        };
        let name = match srow {
            Some(_) => std::borrow::Cow::Owned(format!("{name}_srow")),
            None => name,
        };
        self.label_gemm(&name, m, k, n);
        // Weight read by its 64-bit address (`w_addr`): the picked A_GLOBAL tile, arena base
        // appended to the push, `a16` doubles as the binding-1 filler.
        let (kname, kspv) = crate::kernels::native_gemm_spv(&name);
        // `pc.cap` rides after the arena address, only on the `-DSOFTCAP` builds.
        let push_size: u32 = if softcap.is_some() { 28 } else { 24 };
        let nbufs = 3 + usize::from(residual.is_some()) + usize::from(srow.is_some());
        let kern = self.be.kernel_sg(kname, kspv, nbufs, push_size, 32);
        let mut push = [0u8; 28];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(w_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((w_addr >> 32) as u32).to_ne_bytes());
        if let Some(cap) = softcap {
            push[24..28].copy_from_slice(&cap.to_ne_bytes());
        }
        let groups = (m.div_ceil(bm) * (n / bn)) as u32;
        self.tag_gemm(crate::work::Family::Matrix, m, k, n);
        self.math(if srow.is_some() {
            om::f16_row_scaled_operand(dtype)
        } else {
            om::f16_operand(dtype)
        });
        let mut bufs = vec![Self::vkb(a16), Self::vkb(a16)];
        if let Some(r) = residual {
            bufs.push(Self::vkb(r));
        }
        if let Some(s) = srow {
            bufs.push(Self::vkb(s));
        }
        bufs.push(Self::vkb(c));
        self.dispatch(kern, &bufs, 1, &push[..push_size as usize], groups);
    }

    /// [`matmul_native_f16a`](Self::matmul_native_f16a) with f32 activations read directly — no
    /// separate `store_f16` pass. The `_direct` kernel variants stage f32→f16 to As shared memory
    /// and coopMatLoad from there. Same tile shapes as the n128_ag family (BM=64/32/16, BN=128,
    /// BK=64). Requires `n%128==0`, `k%64==0`, and that the `_direct` SPIR-V exists for `dtype`
    /// (`native_gemm_warp_n128_direct_kernel_name(dtype).is_some()`). Numerics: the f32→f16 cast
    /// is the same rounding the old `store_f16` pass did, so the GEMM is bit-identical to the
    /// store_f16 + n128_ag path.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_native_f32a(
        &self,
        dtype: infr_core::DType,
        a: &dyn Buffer, // [M, K] f32 activations (NOT pre-converted)
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.matmul_native_f32a_impl(dtype, a, w_addr, w_base, c, None, m, k, n);
    }

    /// [`Self::matmul_native_f32a`] with the fused `Linear+Add` residual epilogue (`-DUSE_RES`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_native_f32a_res(
        &self,
        dtype: infr_core::DType,
        a: &dyn Buffer,
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        residual: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.matmul_native_f32a_impl(dtype, a, w_addr, w_base, c, Some(residual), m, k, n);
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    fn matmul_native_f32a_impl(
        &self,
        dtype: infr_core::DType,
        a: &dyn Buffer,
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        m: usize,
        k: usize,
        n: usize,
    ) {
        // Same tile-selection as the A_GLOBAL path: n128 always (wide_grid gate irrelevant here —
        // the _direct variants are only n128, and wide_grid≥128 never fires at the m these hit).
        let (_use_wide, small_bm, bm16) = gemm_warp_tile_choice(self.tuning(), m, n);
        let bm16 = bm16
            .then(|| crate::kernels::native_gemm_warp_n128_direct_bm16_kernel_name(dtype))
            .flatten();
        let bm32 = small_bm
            .then(|| crate::kernels::native_gemm_warp_n128_direct_bm32_kernel_name(dtype))
            .flatten();
        assert!(
            k.is_multiple_of(64),
            "matmul_native_f32a: the narrow tile stages k 64 at a time (got k={k})"
        );
        let (name, bm): (&str, usize) = if let Some(name) = bm16 {
            (name, 16)
        } else if let Some(name) = bm32 {
            (name, 32)
        } else {
            (
                crate::kernels::native_gemm_warp_n128_direct_kernel_name(dtype)
                    .expect("_direct kernel name"),
                64,
            )
        };
        let base_name =
            crate::kernels::native_gemm_routed_name(name, self.tuning().gemm_coopmat_fresh_acc);
        let name = gemm_res_name(base_name, residual);
        self.label_gemm(&name, m, k, n);
        let (kname, kspv) = crate::kernels::native_gemm_spv(&name);
        let push_size: u32 = 24;
        let nbufs = if residual.is_some() { 4 } else { 3 };
        let kern = self.be.kernel_sg(kname, kspv, nbufs, push_size, 32);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(w_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((w_addr >> 32) as u32).to_ne_bytes());
        let groups = (m.div_ceil(bm) * (n / 128)) as u32;
        self.tag_gemm(crate::work::Family::Matrix, m, k, n);
        self.math(om::f16_operand(dtype));
        let mut bufs = vec![Self::vkb(a), Self::vkb(a)];
        if let Some(r) = residual {
            bufs.push(Self::vkb(r));
        }
        bufs.push(Self::vkb(c));
        self.dispatch(kern, &bufs, 1, &push[..push_size as usize], groups);
    }

    /// SPLIT-K narrow-warptile GEMM: `splits` k-partials into `partials` ([splits, mpad, n] f32),
    /// then the deterministic fixed-order reduce into `c`. The occupancy fix for narrow-n GEMMs
    /// with deep k (o/down projections: n = n_embd, k = 2-3·n_embd — 64 workgroups on a 96-wg
    /// part with the plain tile). Requires n%128==0, k%64==0; caller sizes `partials` to
    /// `splits · ceil(m/64)·64 · n · 4` bytes. `a_is_f16`: A is the caller's f16 cast-copy
    /// (padded rows) and the A_GLOBAL tile is used — see [`matmul_native_f16a`](Self::matmul_native_f16a).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_native_splitk(
        &self,
        dtype: infr_core::DType,
        a: &dyn Buffer,
        // The weight's 64-bit base address — see `matmul_native_off`'s `w_addr` doc. Only the
        // k-partial GEMM reads the weight; the reduce pass (partials→c) is unchanged.
        w_addr: u64,
        w_base: usize,
        partials: &dyn Buffer,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
        splits: usize,
        a_is_f16: bool,
    ) {
        self.matmul_native_splitk_impl(
            dtype, a, None, w_addr, w_base, partials, c, m, k, n, splits, a_is_f16,
        );
    }

    /// [`Self::matmul_native_splitk`] with per-row power-of-two activation scaling
    /// (`gemm.act_scale = row`): `a` was written by [`Self::store_f16_row`], and
    /// `splitk_reduce_srow` multiplies each real row's reduced output by `srow[row]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn matmul_native_splitk_scaled(
        &self,
        dtype: infr_core::DType,
        a: &dyn Buffer,
        srow: &dyn Buffer,
        w_addr: u64,
        w_base: usize,
        partials: &dyn Buffer,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
        splits: usize,
        a_is_f16: bool,
    ) {
        self.matmul_native_splitk_impl(
            dtype,
            a,
            Some(srow),
            w_addr,
            w_base,
            partials,
            c,
            m,
            k,
            n,
            splits,
            a_is_f16,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    fn matmul_native_splitk_impl(
        &self,
        dtype: infr_core::DType,
        a: &dyn Buffer,
        srow: Option<&dyn Buffer>,
        w_addr: u64,
        w_base: usize,
        partials: &dyn Buffer,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
        splits: usize,
        a_is_f16: bool,
    ) {
        // NB: `dense_small_m_row_tile_bench` also probed a BM=32 tile here (mirroring
        // `matmul_native_f16a`'s small-m gate) and found a NET LOSS across the whole m≈4-64
        // sweep on every sk_ag shape tested (down/attn_out/kv/q_proj/o_small) — split-K's own
        // `splits` dimension already fans this GEMM out across enough extra workgroups to fill
        // the device, so a smaller row tile only adds fixed per-workgroup cost (barrier/staging)
        // without an occupancy win to pay for it. BM=64 stays unconditional here; the win lives
        // in `matmul_native_f16a` (the non-split-K n128_ag family), which had no such fill floor.
        // Resident split-K tile NAME the `_streamed` twin keys off — the weight is read by 64-bit
        // address, so nothing binds a resident SSBO; the getters report the tile name/availability.
        assert!(
            k.is_multiple_of(64),
            "matmul_native_splitk: the narrow tile stages k 64 at a time (got k={k})"
        );
        let name = if a_is_f16 {
            crate::kernels::native_gemm_warp_sk_ag_kernel_name(dtype).expect("split-k ag name")
        } else {
            crate::kernels::native_gemm_warp_sk_kernel_name(dtype).expect("split-k name")
        };
        let base_name =
            crate::kernels::native_gemm_routed_name(name, self.tuning().gemm_coopmat_fresh_acc);
        // Staged split-K (`!a_is_f16`) with `srow` scales A in its staging loop (`_srow` twin),
        // then `splitk_reduce_srow` multiplies the reduced output by `srow[row]`. Pre-cast
        // `a_is_f16` already scaled `a` in `store_f16_row` so the partial GEMM is unchanged.
        let staged_scaled = !a_is_f16 && srow.is_some();
        let name = if staged_scaled {
            std::borrow::Cow::Owned(format!("{base_name}_srow"))
        } else {
            std::borrow::Cow::Borrowed(base_name)
        };
        self.label_gemm(&name, m, k, n);
        // Weight read by its 64-bit address (`w_addr`): the picked split-K tile, arena base
        // appended AFTER the splits/mpad fields, `a` doubles as the binding-1 filler.
        let (kname, kspv) = crate::kernels::native_gemm_spv(&name);
        let push_size: u32 = 32;
        let mpad = m.div_ceil(64) * 64;
        let nbufs = if staged_scaled { 4 } else { 3 };
        let kern = self.be.kernel_sg(kname, kspv, nbufs, push_size, 32);
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(splits as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(mpad as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(w_addr as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&((w_addr >> 32) as u32).to_ne_bytes());
        let groups = ((mpad / 64) * (n / 128) * splits) as u32;
        self.tag_gemm(crate::work::Family::Matrix, m, k, n);
        self.math(if srow.is_some() {
            om::f16_row_scaled_operand(dtype)
        } else {
            om::f16_operand(dtype)
        });
        let mut bufs = vec![Self::vkb(a), Self::vkb(a)];
        if staged_scaled && let Some(s) = srow {
            bufs.push(Self::vkb(s));
        }
        bufs.push(Self::vkb(partials));
        self.dispatch(kern, &bufs, 1, &push[..push_size as usize], groups);
        // reduce: out[i] = Σ_s partials[s·plane + i] (multiplied by srow[row] when scaled)
        let n_elems = mpad * n;
        if let Some(srow) = srow {
            self.label_gemm("splitk_reduce_srow", m, k, n);
            let rk = self.be.kernel(
                "splitk_reduce_srow",
                crate::kernels::splitk_reduce_srow_spv(),
                3,
                20,
            );
            let mut rp = [0u8; 20];
            rp[0..4].copy_from_slice(&(n_elems as u32).to_ne_bytes());
            rp[4..8].copy_from_slice(&(splits as u32).to_ne_bytes());
            rp[8..12].copy_from_slice(&(n_elems as u32).to_ne_bytes());
            rp[12..16].copy_from_slice(&(m as u32).to_ne_bytes());
            rp[16..20].copy_from_slice(&(n as u32).to_ne_bytes());
            self.neutral();
            self.dispatch_wide(
                rk,
                &[Self::vkb(partials), Self::vkb(srow), Self::vkb(c)],
                1,
                &rp,
                (n_elems as u32).div_ceil(SPLITK_REDUCE_WG as u32),
            );
        } else {
            self.label_gemm("splitk_reduce", m, k, n);
            let rk = self
                .be
                .kernel("splitk_reduce", crate::kernels::splitk_reduce_spv(), 2, 12);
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
    }
}
