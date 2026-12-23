//! The `Recorder`'s float and K-quant linear layers: the `linear*` entry points over f16, bf16
//! and f32 weights, and the K-quant fma and warp GEMVs.

use super::*;

/// A resident weight's address, for the buffer forms of the K-quant GEMVs.
fn kq_weight_addr(w: &dyn Buffer) -> u64 {
    w.device_addr()
        .expect("resident-BDA weight: a K-quant GEMV requires a u64 BDA device address")
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// `y[rows,out] = x[rows,in] · Wᵀ` (W stored `[out,in]`). Resident-BDA route: `w.device_addr()`
    /// `Some` means `w` is a sub-tensor of a `bufferDeviceAddress` arena block (see
    /// `Buffer::device_addr`'s doc) — always fork to the `-DSTREAMED` twin here rather than binding
    /// it, addressing the weight by its 64-bit pointer instead. This big-matmul weight family is
    /// exactly the case a bind can't cover unconditionally (a fused/wide weight's range can exceed
    /// `maxStorageBufferRange`/4 GiB), so streamed stays the required/preferred path regardless of
    /// `Self::vkb`'s sub-range bind support for the small unforked weight consumers elsewhere.
    pub fn linear(
        &self,
        w: &dyn Buffer,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear requires a u64 BDA device address");
        self.linear_at(arena_addr, x, y, rows, in_f, out_f);
    }

    /// `y[rows,out] = x[rows,in] · Wᵀ` (W stored `[out,in]` f16) — the `!caps.f16` tier: same shape
    /// as [`Self::linear`] but the weight buffer is read as packed u32 + `unpackHalf2x16` instead
    /// of a `float16_t` SSBO element, so it needs no shaderFloat16/Float16 SPIR-V capability. See
    /// `native_gemv_f16_anyk_noext.comp`. Correctness-first — not row-tiled like the f32 mrow
    /// variants.
    pub fn linear_f16_noext(
        &self,
        w: &dyn Buffer,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_f16_noext requires a u64 BDA device address");
        self.linear_f16_noext_at(arena_addr, x, y, rows, in_f, out_f);
    }

    /// f32-weight GEMV `y = x·Wᵀ` — full-precision projection weights (gemma4 E2B's per-layer
    /// inp_gate/proj and qwen3moe's router ship as F32; reading them through the f16 kernel
    /// produced garbage). Dispatches the `native_gemv_f32` family (see
    /// [`Self::linear_f32_at`]'s mrow/vec4 tile pick) — these weights are small, so the
    /// simple kernels are fine.
    pub fn linear_f32(
        &self,
        w: &dyn Buffer,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_f32 requires a u64 BDA device address");
        self.linear_f32_at(arena_addr, x, y, rows, in_f, out_f);
    }

    /// Arena-addressed body of [`Self::linear`] (f16 weight via a typed 64-bit buffer_reference).
    /// Binding 0 takes a FILLER (`x`). Production routes here through [`Self::linear`] (the
    /// weight's own BDA address); parity tests call it directly with an explicit arena address.
    pub fn linear_at(
        &self,
        arena_addr: u64,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        if crate::kernels::f16_coopvec_gemv_ok(
            self.be.caps(),
            self.tuning(),
            rows,
            in_f,
            out_f,
            arena_addr,
        ) {
            let (name, spv) = crate::kernels::native_f16_coopvec_spv(false);
            self.label_gemv(name, rows, in_f, out_f);
            let k = self.be.kernel(name, spv, 3, 20);
            let mut push = [0u8; 20];
            push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
            push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
            push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
            push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
            push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
            self.math(om::f16_operand(infr_core::DType::F16));
            self.dispatch_wide(
                k,
                &[Self::vkb(x), Self::vkb(x), Self::vkb(y)],
                1,
                &push,
                (out_f / 16).div_ceil(64) as u32,
            );
            return;
        }
        self.label_gemv("lin_f16", rows, in_f, out_f);
        let k = self.be.kernel(
            "native_gemv_f16_anyk",
            crate::kernels::native_gemv_f16_anyk_spv(),
            3,
            20,
        );
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        self.math(om::F32_LINEAR);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            (rows * out_f) as u32,
        );
    }

    /// `-DSTREAMED` twin of [`Self::linear_f16_noext`] (slice A4). Parity-test entry.
    pub fn linear_f16_noext_at(
        &self,
        arena_addr: u64,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        self.label_gemv("lin_f16_noext_streamed", rows, in_f, out_f);
        let k = self.be.kernel(
            "native_gemv_f16_anyk_noext",
            crate::kernels::native_gemv_f16_anyk_noext_spv(),
            3,
            20,
        );
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        self.math(om::F32_LINEAR);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            (rows * out_f) as u32,
        );
    }

    /// bf16-weight GEMV `y = x·Wᵀ` (`native_gemv_bf16_anyk.comp`) — recorder-level twin of the
    /// eager `ops::linear_bf16` (which owns its host round-trip); exists so the streamed parity
    /// test can drive the resident kernel in a recorded submit. One workgroup per `(row, output)`,
    /// split into a 2-D grid past the guaranteed grid width.
    pub fn linear_bf16(
        &self,
        w: &dyn Buffer,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_bf16 requires a u64 BDA device address");
        self.linear_bf16_at(arena_addr, x, y, rows, in_f, out_f);
    }

    /// `-DSTREAMED` twin of the bf16 GEMV (`native_gemv_bf16_anyk.comp`; slice A4). Parity-test
    /// entry.
    pub fn linear_bf16_at(
        &self,
        arena_addr: u64,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        self.label_gemv("lin_bf16", rows, in_f, out_f);
        let k = self.be.kernel(
            "native_gemv_bf16_anyk",
            crate::kernels::native_gemv_bf16_anyk_spv(),
            3,
            20,
        );
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        self.math(om::F32_LINEAR);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            (rows * out_f) as u32,
        );
    }

    /// Which f32 GEMV build [`Self::linear_f32_at`] dispatches for `rows` × `in_f` when the
    /// weight's address is 16-byte aligned — public so the parity test can assert the shape it
    /// meant to cover actually reached that kernel. (`native_gemv_f32_mo` reads the weight as
    /// aligned vec4s; at an unaligned address [`Self::linear_f32_at`] takes the `native_gemv_f32`
    /// build this would name with `gemv.kq_fma` off.)
    ///
    /// One row with a vec4-wide `in_f` takes `native_gemv_f32_mo` where the tuning parameter
    /// `gemv.kq_fma` is on (devices without an accelerated int8 dot), else `native_gemv_f32_v4`.
    /// The two escapes govern different things: `INFR_NO_F32_MROW` (`f32_mrow`) turns off the
    /// ROW-TILED builds (several rows per workgroup, `rows > 1`), `INFR_NO_F32_V4` (`f32_v4`) the
    /// vec4 K stream. The one-row vec4 build has no row tiling, so only the vec4 escape reaches it.
    /// It exists because the MoE router GEMV sits on decode's critical path once per layer and
    /// launches only out_f workgroups (64 on ERNIE-4.5-21B-A3B), so it is latency-bound like the
    /// small-m prefill shapes the vec4 tiles were made for: measured 12.0 → 4.5 us per call on the
    /// RX 7900 XTX with `INFR_PROF_OPS`.
    pub fn linear_f32_kernel(&self, rows: usize, in_f: usize) -> &'static str {
        let v4 = in_f.is_multiple_of(4) && self.vk().f32_v4;
        let mrow = rows > 1 && self.vk().f32_mrow;
        if rows == 1 && v4 && self.tuning().gemv_kq_fma {
            "native_gemv_f32_mo"
        } else if rows == 1 && v4 {
            "native_gemv_f32_v4"
        } else if mrow && v4 && rows <= 4 {
            "native_gemv_f32_mrow4_v4"
        } else if mrow && v4 {
            "native_gemv_f32_mrow8_v4"
        } else if mrow {
            "native_gemv_f32_mrow8"
        } else {
            "native_gemv_f32"
        }
    }

    /// Decode (m=1) f32 GEMV over `native_gemv_f32_mo.comp` with `2^tpo_log2` threads per output
    /// (`tpo_log2` at most 8). Requires `in_f % 4 == 0` and a 16-byte-aligned `arena_addr`. The
    /// grid is one workgroup per `256 >> tpo_log2` outputs, split into two dimensions past the
    /// guaranteed grid width, which a vocabulary-sized `out_f` reaches.
    pub fn linear_f32_mo_at(
        &self,
        arena_addr: u64,
        x: &dyn Buffer,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        tpo_log2: u32,
    ) {
        // `native_gemv_f32_mo.comp`'s `red[]` holds its workgroup's threads, which bound the
        // threads one output takes.
        assert_shared_limit(
            "linear_f32_mo_at",
            "tpo_log2",
            tpo_log2 as usize,
            F32_MO_MAX_TPO_LOG2,
        );
        debug_assert!(in_f.is_multiple_of(4) && arena_addr.is_multiple_of(16));
        self.label_gemv("lin_f32_mo", 1, in_f, out_f);
        let k = self.be.kernel(
            "native_gemv_f32_mo",
            crate::kernels::native_gemv_f32_mo_spv(),
            3,
            20,
        );
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&tpo_log2.to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let per_wg = 256usize >> tpo_log2;
        self.math(om::F32_WEIGHT_LINEAR);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            out_f.div_ceil(per_wg) as u32,
        );
    }

    /// Arena-addressed body of [`Self::linear_f32`] — mirrors the eager dispatcher's mrow/vec4
    /// variant routing (same env escapes) so parity comparisons land on the same kernel.
    /// Production routes here through [`Self::linear_f32`] (the weight's own BDA address); parity
    /// tests call it directly with an explicit arena address.
    pub fn linear_f32_at(
        &self,
        arena_addr: u64,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let mut name = self.linear_f32_kernel(rows, in_f);
        if name == "native_gemv_f32_mo" {
            if arena_addr.is_multiple_of(16) {
                let tpo_log2 = f32_mo_tpo_log2(self.tuning(), in_f);
                self.linear_f32_mo_at(arena_addr, x, y, in_f, out_f, tpo_log2);
                return;
            }
            name = "native_gemv_f32_v4";
        }
        self.label_gemv("lin_f32_streamed", rows, in_f, out_f);
        let (spv, groups) = match name {
            "native_gemv_f32_v4" => (crate::kernels::native_gemv_f32_v4_spv(), out_f as u32),
            "native_gemv_f32_mrow4_v4" => (
                crate::kernels::native_gemv_f32_mrow4_v4_spv(),
                (out_f * rows.div_ceil(4)) as u32,
            ),
            "native_gemv_f32_mrow8_v4" => (
                crate::kernels::native_gemv_f32_mrow8_v4_spv(),
                (out_f * rows.div_ceil(8)) as u32,
            ),
            "native_gemv_f32_mrow8" => (
                crate::kernels::native_gemv_f32_mrow8_spv(),
                (out_f * rows.div_ceil(8)) as u32,
            ),
            _ => (crate::kernels::native_gemv_f32_spv(), (rows * out_f) as u32),
        };
        let k = self.be.kernel(name, spv, 3, 20);
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        self.math(om::F32_WEIGHT_LINEAR);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            groups,
        );
    }

    /// Arena-addressed body of [`Self::linear_add`] (fused-residual f16 GEMV,
    /// `native_gemv_f16_anyk_res.comp`). Production routes here through [`Self::linear_add`] (the
    /// weight's own BDA address); parity tests call it directly with an explicit arena address.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_add_at(
        &self,
        arena_addr: u64,
        x: &dyn Buffer,
        residual: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        if crate::kernels::f16_coopvec_gemv_ok(
            self.be.caps(),
            self.tuning(),
            rows,
            in_f,
            out_f,
            arena_addr,
        ) {
            let (name, spv) = crate::kernels::native_f16_coopvec_spv(true);
            self.label_gemv(name, rows, in_f, out_f);
            let k = self.be.kernel(name, spv, 4, 20);
            let mut push = [0u8; 20];
            push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
            push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
            push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
            push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
            push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
            self.math(om::f16_operand(infr_core::DType::F16));
            self.dispatch_wide(
                k,
                &[
                    Self::vkb(x),
                    Self::vkb(x),
                    Self::vkb(residual),
                    Self::vkb(y),
                ],
                1,
                &push,
                (out_f / 16).div_ceil(64) as u32,
            );
            return;
        }
        let k = self.be.kernel(
            "native_gemv_f16_anyk_res",
            crate::kernels::native_gemv_f16_anyk_res_spv(),
            4,
            20,
        );
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        self.math(om::F32_LINEAR);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(x),
                Self::vkb(x),
                Self::vkb(residual),
                Self::vkb(y),
            ],
            1,
            &push,
            (rows * out_f) as u32,
        );
    }

    /// Decode (m=1) K-quant GEMV on f32 activations (`native_gemv_kq_fma.comp`): `y = x·Wᵀ`, or
    /// `y = residual + x·Wᵀ` with `residual`. Q4_K/Q6_K, `in_f % 256 == 0`, `w_base % 256 == 0`.
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
        debug_assert!(in_f.is_multiple_of(256) && w_base.is_multiple_of(256));
        self.label_gemv(name, 1, in_f, out_f);
        // Pin `sg_pref` (16 on Intel, 32 elsewhere; wave64 overrides to 64/VW_HALVES) so the
        // decode kernel and its multi-row verify twin always compile at the same subgroup width
        // and execute the exact same reduction tree (bit-identical row for row).
        let kern = self.be.kernel_sg(name, spv, 3, 20, self.sgp());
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
        debug_assert!(in_f.is_multiple_of(256) && w_base.is_multiple_of(256));
        self.label_gemv(name, rows, in_f, out_f);
        // Match `linear_kq_fma_nr`'s subgroup pin so verify and decode always share the same
        // subgroup width and reduction tree.
        let kern = self.be.kernel_sg(name, spv, 2, 24, self.sgp());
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
        debug_assert!(in_f.is_multiple_of(256) && w_base.is_multiple_of(256));
        self.label_gemv(name, 1, in_f, out_f);
        // Pin `sg_pref` (16 on Intel, 32 elsewhere; wave64 overrides to 64/VW_WHOLE) so the
        // decode kernel and its multi-row verify twin always compile at the same subgroup width
        // and execute the exact same reduction tree (bit-identical row for row).
        let mut bufs: Vec<_> = acts.iter().map(|b| Self::vkb(*b)).collect();
        bufs.push(Self::vkb(residual.unwrap_or(acts[0])));
        bufs.push(Self::vkb(y));
        let kern = self.be.kernel_sg(name, spv, bufs.len(), 20, self.sgp());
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
        debug_assert!(in_f.is_multiple_of(256) && w_base.is_multiple_of(256));
        self.label_gemv(name, rows, in_f, out_f);
        // Match `kq_warp_decode`'s subgroup pin so verify and decode always share the same
        // subgroup width and reduction tree.
        let mut bufs: Vec<_> = acts.iter().map(|b| Self::vkb(*b)).collect();
        bufs.push(Self::vkb(y));
        let kern = self.be.kernel_sg(name, spv, bufs.len(), 24, self.sgp());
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

    /// `y = residual + x·Wᵀ` (fused residual add). `residual` and `y` may be the same buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_add(
        &self,
        w: &dyn Buffer,
        x: &dyn Buffer,
        residual: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_add requires a u64 BDA device address");
        self.linear_add_at(arena_addr, x, residual, y, rows, in_f, out_f);
    }
}
