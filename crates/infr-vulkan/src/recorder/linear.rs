//! The `Recorder`'s linear layers: the float and native-block weight projections, one `linear*`
//! entry point per weight format and decode shape, and the small helpers they share.

use super::*;

/// Which plain native GEMV [`Recorder::native_gemv_build`] selects. The residual and the
/// multi-row forms are separate builds, and no build is both.
#[derive(Clone, Copy, PartialEq, Eq)]
enum NativeGemv {
    Plain,
    Residual,
    MultiRow,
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
    /// `linear_f16_noext.comp`. Correctness-first — not row-tiled like the f32 mrow variants.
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
    /// produced garbage). Dispatches the `linear_f32r` family (see
    /// [`Self::linear_f32_at`]'s mrow/vec4 tile pick) — these weights are small, so the
    /// simple kernels are fine. (The old eager thread-per-output `linear_f32.comp` is deleted;
    /// see build.rs's note where its entry used to live.)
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
        if crate::gemm::f16_coopvec_gemv_ok(
            self.be.caps(),
            self.tuning(),
            rows,
            in_f,
            out_f,
            arena_addr,
        ) {
            let (name, spv) = crate::gemm::native_f16_coopvec_spv(false);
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
        let k = self
            .be
            .kernel("linear_f16", crate::gemm::linear_f16_spv(), 3, 20);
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
            "linear_f16_noext",
            crate::gemm::linear_f16_noext_spv(),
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

    /// bf16-weight GEMV `y = x·Wᵀ` (`linear_bf16.comp`) — recorder-level twin of the eager
    /// `ops::linear_bf16` (which owns its host round-trip); exists so the streamed parity test can
    /// drive the resident kernel in a recorded submit. One workgroup per `(row, output)`, split
    /// into a 2-D grid past the guaranteed grid width.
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

    /// `-DSTREAMED` twin of the bf16 GEMV (`linear_bf16.comp`; slice A4). Parity-test entry.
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
        let k = self
            .be
            .kernel("linear_bf16", crate::gemm::linear_bf16_spv(), 3, 20);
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
    /// meant to cover actually reached that kernel. (`linear_f32_mo` reads the weight as aligned
    /// vec4s; at an unaligned address [`Self::linear_f32_at`] takes the `linear_f32r` build this
    /// would name with `gemv.kq_fma` off.)
    ///
    /// One row with a vec4-wide `in_f` takes `linear_f32_mo` where the tuning parameter
    /// `gemv.kq_fma` is on (devices without an accelerated int8 dot), else `linear_f32r_v4`.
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
            "linear_f32_mo"
        } else if rows == 1 && v4 {
            "linear_f32r_v4"
        } else if mrow && v4 && rows <= 4 {
            "linear_f32r_mrow4_v4"
        } else if mrow && v4 {
            "linear_f32r_mrow8_v4"
        } else if mrow {
            "linear_f32r_mrow8"
        } else {
            "linear_f32r"
        }
    }

    /// Decode (m=1) f32 GEMV over `linear_f32_mo.comp` with `2^tpo_log2` threads per output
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
        debug_assert!(in_f.is_multiple_of(4) && arena_addr.is_multiple_of(16) && tpo_log2 <= 8);
        self.label_gemv("lin_f32_mo", 1, in_f, out_f);
        let k = self
            .be
            .kernel("linear_f32_mo", crate::gemm::linear_f32_mo_spv(), 3, 20);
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
        if name == "linear_f32_mo" {
            if arena_addr.is_multiple_of(16) {
                let tpo_log2 = f32_mo_tpo_log2(self.tuning(), in_f);
                self.linear_f32_mo_at(arena_addr, x, y, in_f, out_f, tpo_log2);
                return;
            }
            name = "linear_f32r_v4";
        }
        self.label_gemv("lin_f32_streamed", rows, in_f, out_f);
        let (spv, groups) = match name {
            "linear_f32r_v4" => (crate::gemm::linear_f32r_v4_spv(), out_f as u32),
            "linear_f32r_mrow4_v4" => (
                crate::gemm::linear_f32r_mrow4_v4_spv(),
                (out_f * rows.div_ceil(4)) as u32,
            ),
            "linear_f32r_mrow8_v4" => (
                crate::gemm::linear_f32r_mrow8_v4_spv(),
                (out_f * rows.div_ceil(8)) as u32,
            ),
            "linear_f32r_mrow8" => (
                crate::gemm::linear_f32r_mrow8_spv(),
                (out_f * rows.div_ceil(8)) as u32,
            ),
            _ => (crate::gemm::linear_f32r_spv(), (rows * out_f) as u32),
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

    /// Arena-addressed body of [`Self::linear_add`] (fused-residual f16 GEMV, `linear_res.comp`).
    /// Production routes here through [`Self::linear_add`] (the weight's own BDA address); parity
    /// tests call it directly with an explicit arena address.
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
        if crate::gemm::f16_coopvec_gemv_ok(
            self.be.caps(),
            self.tuning(),
            rows,
            in_f,
            out_f,
            arena_addr,
        ) {
            let (name, spv) = crate::gemm::native_f16_coopvec_spv(true);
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
        let k = self
            .be
            .kernel("linear_res", crate::gemm::linear_res_spv(), 4, 20);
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
        let nr = self.kq_fma_gemv_rows(in_f, out_f);
        self.linear_kq_fma_nr(dtype, w, w_base, x, residual, y, in_f, out_f, nr);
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
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_kq_fma requires a u64 BDA device address");
        let (name, spv) = crate::gemm::native_gemv_kq_fma_spv(dtype, residual.is_some(), nr)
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
        let nr = self.kq_fma_gemv_rows(in_f, out_f);
        self.linear_kq_fma_mrow_nr(dtype, w, w_base, x, y, rows, in_f, out_f, nr);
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
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_kq_fma_mrow requires a u64 BDA device address");
        let (name, spv) = crate::gemm::native_gemv_kq_fma_mrow_spv(dtype, nr)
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
        let nr = self.tuning().gemv_kq_warp_rows;
        self.linear_kq_warp_nr(dtype, w, w_base, x, residual, y, in_f, out_f, nr);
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
            crate::gemm::KqWarpAct::F32,
            w,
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
        let nr = self.tuning().gemv_kq_warp_rows;
        self.linear_exp_kq_warp_i8_nr(dtype, w, w_base, qa, dact, residual, y, in_f, out_f, nr);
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
            crate::gemm::KqWarpAct::ExpInt8,
            w,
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
        act: crate::gemm::KqWarpAct,
        w: &dyn Buffer,
        w_base: usize,
        acts: &[&dyn Buffer],
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        nr: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_kq_warp requires a u64 BDA device address");
        let (name, spv) = crate::gemm::native_gemv_kq_warp_spv(dtype, act, residual.is_some(), nr)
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
    /// weight-word load. Bit-identical row-for-row to [`Self::linear_kq_warp`] at the same `nr`.
    /// Q4_K/Q6_K, `in_f % 256 == 0`, `w_base % 256 == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_kq_warp_mrow(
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
        let nr = self.tuning().gemv_kq_warp_rows;
        self.linear_kq_warp_mrow_nr(dtype, w, w_base, x, y, rows, in_f, out_f, nr);
    }

    /// [`Self::linear_kq_warp_mrow`] at an explicit `nr` (2 or 4) output columns per workgroup.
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
            crate::gemm::KqWarpAct::F32,
            w,
            w_base,
            &[x],
            y,
            rows,
            in_f,
            out_f,
            nr,
        );
    }

    /// [`Self::linear_kq_warp_mrow`] on quant_q8's int8 activations of `rows` rows (`qa`, `dact`),
    /// bit-identical row for row to [`Self::linear_exp_kq_warp_i8`] at the same `nr`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_exp_kq_warp_mrow_i8(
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
    ) {
        let nr = self.tuning().gemv_kq_warp_rows;
        self.linear_exp_kq_warp_mrow_i8_nr(dtype, w, w_base, qa, dact, y, rows, in_f, out_f, nr);
    }

    /// [`Self::linear_exp_kq_warp_mrow_i8`] at an explicit `nr` (2 or 4) output columns per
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
            crate::gemm::KqWarpAct::ExpInt8,
            w,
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
        act: crate::gemm::KqWarpAct,
        w: &dyn Buffer,
        w_base: usize,
        acts: &[&dyn Buffer],
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
        nr: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_kq_warp_mrow requires a u64 BDA device address");
        let (name, spv) = crate::gemm::native_gemv_kq_warp_mrow_spv(dtype, act, nr)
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

    /// Native-block dequant GEMV `y = x·Wᵀ`. Raw GGUF block bytes in `w` (padded to u32); format
    /// identified by `dtype`. Dispatch `rows*out_f` workgroups. Reads the weight from element offset
    /// `w_base` (pass `0` for the whole tensor) — lets one stacked MoE expert tensor serve all
    /// experts (`w_base = expert_id * out_f * in_f`).
    ///
    /// Resident-BDA route (`w.device_addr()` is `Some`): no single `_streamed` twin mirrors this
    /// dispatcher's own SG → variant → RM → plain precedence the way [`Self::linear_add_native`]'s
    /// twin ([`Self::linear_add_native_at`]) does — each branch's kernel has its OWN
    /// `_streamed` twin instead (see [`Self::linear_native_sg_at`],
    /// [`Self::linear_native_rm_v2_at`], [`Self::linear_native_rm_at`],
    /// [`Self::linear_native_at`]), built per-kernel in slice A1. This fork replicates the
    /// SAME precedence by hand, calling each streamed twin at the exact point its resident
    /// counterpart would fire — the build tables are 1:1 mirrored (verified against `gemm.rs`), so
    /// every branch reachable here has a streamed kernel to route to.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native(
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
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_native requires a u64 BDA device address");
        self.linear_native_routed_at(dtype, arena_addr, w_base, x, y, rows, in_f, out_f);
    }

    /// [`Self::linear_native`] for a weight read by 64-bit address `arena_addr` alone (a resident
    /// weight's BDA, or a streamed slot's arena base): the same SG → RM-v2 → RM → plain precedence,
    /// so a streamed weight takes the GEMV its resident twin would.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native_routed_at(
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
        // bf16 decode where `gemv.kq_fma` is on: the dedicated reduction GEMV measured about 5x
        // the generic dequant GEMV's bandwidth on the device that parameter defaults on for.
        // Skip this shortcut when an opt-in native_gemv_bf16 variant (`gemv.bf16_dot` or
        // `gemv.subgroup_rotate`) is active so the opt-in kernel is actually dispatched.
        if rows == 1
            && self.tuning().gemv_kq_fma
            && dtype == infr_core::DType::Bf16
            && crate::gemm::bf16_gemv_variant(self.be.caps(), self.tuning())
                == crate::gemm::Bf16GemvVariant::Default
            && w_base.is_multiple_of(2)
            && out_f <= Self::MAX_GROUP_COUNT_X as usize
        {
            self.linear_bf16_at(arena_addr + 2 * w_base as u64, x, y, 1, in_f, out_f);
            return;
        }
        // Replicate the resident SG → RM-v2 → RM → plain precedence, routing each branch to its own
        // `_streamed` twin (the build tables are 1:1 mirrored — see `linear_native`'s doc). Every
        // branch reachable here has a streamed kernel to route to.
        if rows == 1 {
            if let Some(nr) = native_sg_choice(dtype, in_f, out_f, self.tuning()) {
                if crate::gemm::native_sg_streamed_build_spv(dtype, false).is_some() {
                    self.linear_native_sg_at(dtype, arena_addr, w_base, x, y, in_f, out_f, nr);
                    return;
                }
            }
            if let Some(v) = &self.tuning().gemv_variant {
                if crate::gemm::native_rm_v2_streamed_build_spv(v, dtype, false).is_some() {
                    self.linear_native_rm_v2_at(v, dtype, arena_addr, w_base, x, y, in_f, out_f);
                    return;
                }
            }
            if let Some(rm) = native_rm_choice(dtype, out_f, self.tuning()) {
                if crate::gemm::native_rm_streamed_build_spv(dtype, false, rm).is_some() {
                    self.linear_native_rm_at(dtype, arena_addr, w_base, x, y, in_f, out_f, rm);
                    return;
                }
            }
        }
        self.linear_native_at(dtype, arena_addr, w_base, x, y, rows, in_f, out_f);
    }

    /// Dense layer-streaming GEMV (`native_gemv.comp -DSTREAMED`): `y = x·Wᵀ` where the weight
    /// lives in a `bufferDeviceAddress` arena pool (see [`crate::pager::DensePagerSession`])
    /// addressed by `arena_addr` — the resident slot's base BYTE address — NOT a bound SSBO. This
    /// lifts the ~4 GiB `maxStorageBufferRange` cap the resident/SSBO GEMV binding has. `w_base` is
    /// the op's own WITHIN-slot element offset (a fused-QKV slice, usually 0), added to the
    /// per-output index exactly as the resident path does. The plain arm of
    /// [`Self::linear_native_routed_at`], and the per-row fallback (the rows loop re-streams the
    /// weight per row) a weight past the u32 addressing cap takes at m > 1, since it chunks.
    ///
    /// The arena is read purely by the `arena_addr` push constant — it is NEVER bound as a
    /// descriptor (a `WHOLE_SIZE` binding of this multi-GiB pager arena would re-impose
    /// `maxStorageBufferRange` and trip a descriptor-range VUID, exactly what pins the SSBO path at
    /// ~4 GiB — unlike the smaller resident-BDA weight arena's sub-tensors, whose tight
    /// `(sub_offset, range)` binds via `Self::vkb` stay well under the cap and are bound routinely).
    /// Binding 0 (the resident build's weight SSBO) takes a small read-only FILLER (`x`) so the
    /// descriptor set stays fully written — same convention as the MoE `-DPAGED` dispatch, which
    /// fills binding 0 with `lut`, not the giant arena (see [`Self::linear_native_id_paged`]). The
    /// ring→arena copy vs pointer-read hazard is ordered explicitly by
    /// [`Self::arena_stream_barrier`] around the copy at the staging site (the pointer read is
    /// invisible to the buffer hazard tracker).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native_at(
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
        assert_native_k("linear_native_at", in_f);
        self.label_gemv("gemv_streamed", rows, in_f, out_f);
        let (name, spv, math, per_wg) = self.native_gemv_build(dtype, NativeGemv::Plain);
        let k = self.be.kernel(name, spv, 3, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        // Arena base BYTE address (lo/hi split — a uvec2 avoids the 8-byte push alignment a
        // uint64_t member forces; see native_weight_addr.glsl). `w_base` rides on top unchanged.
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        // Chunked dispatch when the weight breaches a u32 addressing cap (a `>= 2^32`-element
        // lm_head/embed); the always-on check is `false` for every current model, taking the
        // literal single dispatch below unchanged.
        if bda_gemv_needs_chunk(dtype, in_f, out_f, w_base, self.chunk_caps()) {
            self.math(math);
            self.dispatch_gemv_chunked(
                k,
                dtype,
                arena_addr,
                w_base,
                x,
                None,
                y,
                rows,
                in_f,
                out_f,
                push,
                |n| n.div_ceil(per_wg),
            );
            return;
        }
        if rows > 1 {
            self.work_next(
                crate::work::Family::Gemv,
                crate::work::gemm_flops(rows, in_f, out_f),
                crate::work::Split::WideGrid,
            );
        }
        // Binding 0 = `x` (small filler, unread by the STREAMED shader); 1 = x; 2 = y (the sole
        // write, kept LAST so `dispatch_wide`'s tail-n_out split marks it the write).
        self.math(math);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            rows as u32 * (out_f as u32).div_ceil(per_wg),
        );
    }

    /// The plain native GEMV build of `dtype` of the given `kind`: its kernel name and SPIR-V,
    /// the precision its dispatch declares, and the output rows one of its workgroups owns (more
    /// than one only for an F16 build, `gemv.f16_rows`). Panics on a dtype without a build.
    fn native_gemv_build(
        &self,
        dtype: infr_core::DType,
        kind: NativeGemv,
    ) -> (&'static str, &'static [u32], Precision, u32) {
        let mrow = kind == NativeGemv::MultiRow;
        let res = kind == NativeGemv::Residual;
        if dtype == infr_core::DType::F16 {
            let per_wg = self.tuning().gemv_f16_rows;
            let (name, spv) = if mrow {
                crate::gemm::native_mrow_f16_spv(per_wg)
            } else {
                crate::gemm::native_f16_build_spv(per_wg, res)
            };
            return (name, spv, om::F32_LINEAR, per_wg);
        }
        if dtype == infr_core::DType::Bf16 {
            let v = crate::gemm::bf16_gemv_variant(self.be.caps(), self.tuning());
            let (name, spv) = if mrow {
                crate::gemm::native_mrow_bf16_spv(v)
            } else {
                crate::gemm::native_bf16_build_spv(v, res)
            };
            let math = if v == crate::gemm::Bf16GemvVariant::Bf16Dot {
                om::bf16_operand(infr_core::DType::Bf16)
            } else {
                om::F32_LINEAR
            };
            return (name, spv, math, 1);
        }
        let (name, spv) = if mrow {
            crate::gemm::native_mrow_spv(dtype).expect("native mrow streamed spv")
        } else {
            crate::gemm::native_streamed_build_spv(dtype, res).expect("native streamed GEMV spv")
        };
        (name, spv, om::F32_LINEAR, 1)
    }

    /// Multi-row native GEMV (`2 <= rows <= 8`): the GEMV's out_f-wide cooperative-over-K grid,
    /// each workgroup decoding a weight sub-block ONCE and dotting it against every row — the
    /// spec-decode verify / short-suffix-prefill shape, where the single-M-tile coopmat GEMM
    /// underfills the GPU (measured 51-182 GB/s effective vs the GEMV's 292-651 on a 7900 XTX)
    /// and the plain GEMV re-streams the weight per row. Same push layout as the GEMV; `w_off`
    /// (fused-QKV slices) rides `w_base`. Caller gates on `crate::gemm::native_mrow_kernel_name`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native_mrow(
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
        debug_assert!((2..=8).contains(&rows));
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_native_mrow requires a u64 BDA device address");
        self.linear_native_mrow_at(dtype, arena_addr, w_base, x, y, rows, in_f, out_f);
    }

    /// `-DSTREAMED` twin of [`Self::linear_native_mrow`] (slice A1 build-variant: see
    /// `crate::gemm::native_mrow_spv`). Same arena-by-address convention as
    /// [`Self::linear_native_at`] — binding 0 (the resident build's weight SSBO) takes a
    /// small FILLER (`x`) since the arena is never bound as a descriptor. The adapter's
    /// `quant_linear` dispatches it for resident and streamed weights alike.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native_mrow_at(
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
        debug_assert!((2..=8).contains(&rows));
        assert_native_k("linear_native_mrow_at", in_f);
        self.label_gemv("mrow_streamed", rows, in_f, out_f);
        self.be
            .note_linear_tier(crate::LinearTierEvent::MrowDequant);
        let (name, spv, math, per_wg) = self.native_gemv_build(dtype, NativeGemv::MultiRow);
        let k = self.be.kernel(name, spv, 3, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        self.math(math);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            (out_f as u32).div_ceil(per_wg),
        );
    }

    /// `-DSTREAMED` twin of the reassociation-tolerant subgroup+NUM_ROWS decode GEMV
    /// (`native_gemv_sg.comp`, slice A1 build-variant: see `crate::gemm::native_sg_streamed_build_spv`).
    /// `m=1` decode only (matches the resident SG route's own gate); `nr` ∈ {2,4,8}. Dispatched
    /// through [`Self::linear_native_routed_at`].
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native_sg_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        nr: u32,
    ) {
        assert_native_k("linear_native_sg_at", in_f);
        self.label_gemv("gemv_sg_streamed", 1, in_f, out_f);
        let (name, spv) = crate::gemm::native_sg_streamed_build_spv(dtype, false)
            .expect("native sg streamed spv");
        let k = self
            .be
            .kernel_params(name, spv, 3, 24, self.gemv_sg_params(nr));
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&1u32.to_ne_bytes()); // rows: SG serves m=1 decode only
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        if bda_gemv_needs_chunk(dtype, in_f, out_f, w_base, self.chunk_caps()) {
            self.math(om::F32_LINEAR);
            self.dispatch_gemv_chunked(
                k,
                dtype,
                arena_addr,
                w_base,
                x,
                None,
                y,
                1,
                in_f,
                out_f,
                push,
                |n| n.div_ceil(nr),
            );
            return;
        }
        self.math(om::F32_LINEAR);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            (out_f as u32).div_ceil(nr),
        );
    }

    /// `-DSTREAMED` twin of the multi-output-row decode GEMV (`native_gemv_rm.comp`, slice A1
    /// build-variant: see `crate::gemm::native_rm_streamed_build_spv`). `m=1` decode only (matches
    /// the resident RM route's own gate); `rm` ∈ {2,4}. Dispatched through
    /// [`Self::linear_native_routed_at`].
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native_rm_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        rm: u32,
    ) {
        assert_native_k("linear_native_rm_at", in_f);
        self.label_gemv("gemv_rm_streamed", 1, in_f, out_f);
        let (name, spv) = crate::gemm::native_rm_streamed_build_spv(dtype, false, rm)
            .expect("native rm streamed spv");
        let k = self.be.kernel(name, spv, 3, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&1u32.to_ne_bytes()); // rows: RM serves m=1 decode only
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        if bda_gemv_needs_chunk(dtype, in_f, out_f, w_base, self.chunk_caps()) {
            self.math(om::F32_LINEAR);
            self.dispatch_gemv_chunked(
                k,
                dtype,
                arena_addr,
                w_base,
                x,
                None,
                y,
                1,
                in_f,
                out_f,
                push,
                |n| n.div_ceil(rm),
            );
            return;
        }
        self.math(om::F32_LINEAR);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            (out_f as u32).div_ceil(rm),
        );
    }

    /// `-DSTREAMED` twin of an experimental RM kernel variant (`native_gemv_rm_v2.comp`, slice A1
    /// build-variant: see `crate::gemm::native_rm_v2_streamed_build_spv`). `m=1` decode only, `RM=2`
    /// fixed (all current variant builds). Dispatched through [`Self::linear_native_routed_at`]
    /// when a GEMV variant is configured.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native_rm_v2_at(
        &self,
        variant: &str,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
    ) {
        assert_native_k("linear_native_rm_v2_at", in_f);
        self.label_gemv("gemv_rm_v2_streamed", 1, in_f, out_f);
        let (name, spv) = crate::gemm::native_rm_v2_streamed_build_spv(variant, dtype, false)
            .expect("native rm_v2 streamed spv");
        let k = self.be.kernel(name, spv, 3, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&1u32.to_ne_bytes()); // rows: rm_v2 serves m=1 decode only
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        if bda_gemv_needs_chunk(dtype, in_f, out_f, w_base, self.chunk_caps()) {
            self.math(om::F32_LINEAR);
            self.dispatch_gemv_chunked(
                k,
                dtype,
                arena_addr,
                w_base,
                x,
                None,
                y,
                1,
                in_f,
                out_f,
                push,
                |n| n.div_ceil(2),
            );
            return;
        }
        self.math(om::F32_LINEAR);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            (out_f as u32).div_ceil(2),
        );
    }

    /// `-DSTREAMED` twin of [`Self::linear_mmv`] (slice A2 build-variant: see
    /// `crate::gemm::native_mmv_spv`). Same arena-by-address convention as
    /// [`Self::linear_native_at`] — binding 0 (the resident build's weight SSBO) takes a
    /// small FILLER (`qa`) since the arena is never bound as a descriptor. The adapter's
    /// `quant_linear` dispatches it (the opt-in m=1 int8 decode GEMV) for resident and streamed
    /// weights alike.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
    ) {
        assert_native_k("linear_mmv_at", in_f);
        self.label_gemv("mmv_streamed", 1, in_f, out_f);
        let (name, spv) =
            crate::gemm::native_mmv_spv(dtype, false).expect("native mmv streamed spv");
        let k = self.be.kernel(name, spv, 5, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&1u32.to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        self.math(om::int8(Q8_PLAIN));
        self.dispatch_wide(
            k,
            &[
                Self::vkb(qa),
                Self::vkb(qa),
                Self::vkb(dact),
                Self::vkb(sact),
                Self::vkb(y),
            ],
            1,
            &push,
            (out_f as u32).div_ceil(2),
        );
    }

    /// `-DSTREAMED` twin of [`Self::linear_mmv_mrow`] (slice A2 build-variant: see
    /// `crate::gemm::native_mmv_mrow_variant_spv`). Mirrors the resident dispatcher's
    /// o4/m4/m16 routing EXACTLY (same env escapes) so a parity test comparing the two at the same
    /// shape lands on the same layout variant. `residual`: fused `y = residual + x·Wᵀ`, same
    /// legality rule as the resident dispatcher (`rows == 1` only — asserted; never legal at the
    /// `rows > 8` m16 tier). Binding count grows 5→6 when `Some`, same shape as
    /// [`Self::linear_mmv_mrow`]'s res arm — the arena address still rides the FILLER'd binding 0,
    /// residual inserted right before the trailing `y` write.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv_mrow_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        self.linear_mmv_mrow_rows_at(
            dtype, arena_addr, w_base, qa, dact, sact, residual, y, 0, rows, in_f, out_f,
        );
    }

    /// [`Self::linear_mmv_mrow_at`] over `m` quantized rows in chunks of `chunk` rows (the last one
    /// the remainder), for a batch longer than the m16 band's rows (`MROW_BANDS`): each chunk's
    /// result is the one a call on just its rows gives.
    ///
    /// The chunks write disjoint row ranges of `y` and read disjoint ranges of `qa`, `dact` and
    /// `sact`, so all but the first run with barriers suppressed ([`Self::suppress_sync`]); the
    /// next unsuppressed dispatch fences the batch.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv_mrow_chunked_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        y: &dyn Buffer,
        m: usize,
        chunk: usize,
        in_f: usize,
        out_f: usize,
    ) {
        debug_assert!(
            !self.suppress.get(),
            "the chunks' first dispatch must run unsuppressed to order after its producers, and \
             turning suppression off afterwards would end a caller's batch early"
        );
        for (i, (row0, rows)) in row_chunks(m, chunk).enumerate() {
            if i == 1 {
                self.suppress_sync(true);
            }
            self.linear_mmv_mrow_rows_at(
                dtype, arena_addr, w_base, qa, dact, sact, None, y, row0, rows, in_f, out_f,
            );
        }
        self.suppress_sync(false);
    }

    /// One chunk of [`Self::linear_mmv_mrow_chunked_at`]: [`Self::linear_mmv_mrow_at`] over `rows`
    /// rows starting at row `row0` of the quantized activations and of `y`. The kernel indexes both
    /// from their bound offsets.
    #[allow(clippy::too_many_arguments)]
    fn linear_mmv_mrow_rows_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        row0: usize,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        debug_assert!((1..=16).contains(&rows));
        debug_assert!(
            row0 == 0 || residual.is_none(),
            "a row range with a fused residual is not offset"
        );
        debug_assert!(
            residual.is_none() || rows == 1,
            "fused residual is decode-only (rows=1)"
        );
        assert_native_k("linear_mmv_mrow_at", in_f);
        self.label_gemv("mmvr_streamed", rows, in_f, out_f);
        if rows > 1 {
            self.be.note_linear_tier(crate::LinearTierEvent::MrowInt8);
        }
        let res = residual.is_some();
        // Callers gate on this same lookup (`mmv_mrow_variant`), so a miss is a caller bug.
        let (name, spv, outs) = mmv_mrow_variant(
            self.vk(),
            dtype,
            rows,
            in_f,
            res,
            MmvO4::of(self.be.tuning()),
        )
        .unwrap_or_else(|| {
            panic!(
                "linear_mmv_mrow_at: no int8 mrow build for {dtype:?} rows={rows} \
                     in_f={in_f} residual={res} under the mmv_o4/mmv_m4 knobs"
            )
        });
        let groups = (out_f as u32).div_ceil(outs);
        let nbind = if res { 6 } else { 5 };
        let k = self.be.kernel(name, spv, nbind, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let nblk = in_f / 32;
        let mut bufs = vec![
            Self::vkb(qa),
            Self::vkb_bytes(qa, row0 * in_f),
            Self::vkb_bytes(dact, row0 * nblk * 2),
            Self::vkb_bytes(sact, row0 * nblk * 2),
        ];
        if let Some(r) = residual {
            bufs.push(Self::vkb(r));
        }
        bufs.push(Self::vkb_bytes(y, row0 * out_f * 4));
        self.math_in(om::int8(Q8_PLAIN), |reading| {
            mmv_mrow_declared(reading, dtype, outs)
        });
        self.dispatch_wide(k, &bufs, 1, &push, groups);
    }

    /// 1-warp (32-lane) int8 dp4a `Q2_0` / `PQ2_0` decode GEMV (`native_mmv_q2_warp.comp`):
    /// `y = x·Wᵀ`, or `y = residual + x·Wᵀ` with `residual`. Uses `mmv_mw.q2_warp` (`nr2`,
    /// `k16_nr1`, or `k16_nr2`). Requires `in_f` and `w_base` aligned to the format's block size
    /// (`64` for `Q2_0`, `128` for `PQ2_0`).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv_q2_warp_at(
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
        let mode = self.tuning().mmv_q2_warp;
        self.linear_mmv_q2_warp_mode_at(
            dtype, arena_addr, w_base, qa, dact, residual, y, in_f, out_f, mode,
        );
    }

    /// [`Self::linear_mmv_q2_warp_at`] at an explicit [`crate::gemm::Q2WarpMode`].
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv_q2_warp_mode_at(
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
        mode: crate::gemm::Q2WarpMode,
    ) {
        let outs = mode
            .outputs_per_wg()
            .expect("linear_mmv_q2_warp_mode_at: Q2WarpMode::Off cannot be dispatched");
        let (name, spv) = crate::gemm::native_mmv_q2_warp_spv(dtype, mode, residual.is_some())
            .expect("linear_mmv_q2_warp_mode_at: (dtype, mode) gated by native_mmv_q2_warp_spv");
        let align = if dtype == infr_core::DType::Pq2_0 {
            128
        } else {
            64
        };
        debug_assert!(in_f.is_multiple_of(align) && w_base.is_multiple_of(align));
        self.label_gemv(name, 1, in_f, out_f);
        // Pin `sg_pref` so decode and its multi-row MTP-verify twin always compile at the same
        // subgroup width and execute the exact same reduction tree (bit-identical row for row).
        let kern = self.be.kernel_sg(name, spv, 4, 20, self.sgp());
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let r = residual.unwrap_or(qa);
        self.math(om::int8(Q8_PLAIN));
        self.dispatch_wide(
            kern,
            &[Self::vkb(qa), Self::vkb(dact), Self::vkb(r), Self::vkb(y)],
            1,
            &push,
            out_f.div_ceil(outs) as u32,
        );
    }

    /// Multi-row MTP-verify twin of [`Self::linear_mmv_q2_warp_at`]
    /// (`native_mmv_q2_warp_mrow.comp`): `y = x·Wᵀ` for `rows` input rows, MR=4 input rows per
    /// workgroup sharing each 32-element sub-block's load and unpack. Bit-identical row-for-row to
    /// [`Self::linear_mmv_q2_warp_at`] at the same `(dtype, Q2WarpMode)`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv_q2_warp_mrow_at(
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
        let mode = self.tuning().mmv_q2_warp;
        self.linear_mmv_q2_warp_mrow_mode_at(
            dtype, arena_addr, w_base, qa, dact, y, rows, in_f, out_f, mode,
        );
    }

    /// [`Self::linear_mmv_q2_warp_mrow_at`] at an explicit [`crate::gemm::Q2WarpMode`].
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv_q2_warp_mrow_mode_at(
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
        mode: crate::gemm::Q2WarpMode,
    ) {
        let outs = mode
            .outputs_per_wg()
            .expect("linear_mmv_q2_warp_mrow_mode_at: Q2WarpMode::Off cannot be dispatched");
        let (name, spv) = crate::gemm::native_mmv_q2_warp_mrow_spv(dtype, mode).expect(
            "linear_mmv_q2_warp_mrow_mode_at: (dtype, mode) gated by native_mmv_q2_warp_mrow_spv",
        );
        let align = if dtype == infr_core::DType::Pq2_0 {
            128
        } else {
            64
        };
        debug_assert!(in_f.is_multiple_of(align) && w_base.is_multiple_of(align));
        self.label_gemv(name, rows, in_f, out_f);
        if rows > 1 {
            self.be.note_linear_tier(crate::LinearTierEvent::MrowInt8);
        }
        // Match `linear_mmv_q2_warp_mode_at`'s subgroup pin so verify and decode always share the
        // same subgroup width and reduction tree.
        let kern = self.be.kernel_sg(name, spv, 3, 24, self.sgp());
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let tiles = out_f.div_ceil(outs) as u32;
        let groups = rows.div_ceil(4) as u32;
        if rows > 1 {
            self.work_next(
                crate::work::Family::Gemv,
                crate::work::gemm_flops(rows, in_f, out_f),
                crate::work::Split::WideGrid,
            );
        }
        self.math(om::int8(Q8_PLAIN));
        self.dispatch_wide(
            kern,
            &[Self::vkb(qa), Self::vkb(dact), Self::vkb(y)],
            1,
            &push,
            tiles * groups,
        );
    }

    /// `-DSTREAMED` twin of [`Self::linear_mmv_mw`] (slice A2 build-variant: see
    /// `crate::gemm::native_mmv_mw_spv`). `residual`: fused `y = residual + x·Wᵀ`,
    /// same convention as the resident fn — the `_res_streamed` SPV already exists in the build
    /// table (see `native_mmv_mw_spv`'s `res` column), this wrapper just wasn't
    /// exposing it until the resident-BDA routing fork in [`Self::linear_mmv_mw`] needed it (a
    /// non-unified-mmv-row1 GPU can reach the fused-add peephole on a wave32-native device with a
    /// resident-BDA weight).
    ///
    /// Returns [`infr_core::Error::Backend`] if no SPIR-V build exists for
    /// `(dtype, residual.is_some(), warps, self.sg16())`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv_mw_at(
        &self,
        dtype: infr_core::DType,
        warps: u32,
        arena_addr: u64,
        w_base: usize,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
    ) -> Result<()> {
        assert_native_k("linear_mmv_mw_at", in_f);
        let res = residual.is_some();
        let (name, spv) = crate::gemm::native_mmv_mw_spv(dtype, res, warps, self.sg16())
            .ok_or_else(|| {
                be(format!(
                    "no native_mmv_mw SPIR-V for dtype={dtype:?} res={res} warps={warps} sg16={}",
                    self.sg16()
                ))
            })?;
        self.label_gemv("mmv_mw_streamed", 1, in_f, out_f);
        let nbind = if res { 6 } else { 5 };
        let k = self.be.kernel_sg(name, spv, nbind, 24, self.sgp());
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&1u32.to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let mut bufs = vec![
            Self::vkb(qa),
            Self::vkb(qa),
            Self::vkb(dact),
            Self::vkb(sact),
        ];
        if let Some(r) = residual {
            bufs.push(Self::vkb(r));
        }
        bufs.push(Self::vkb(y));
        self.math(om::int8(Q8_PLAIN));
        self.dispatch_wide(k, &bufs, 1, &push, (out_f as u32).div_ceil(warps));
        Ok(())
    }

    /// Multi-row int8 dp4a GEMV (`1 <= rows <= 16`): [`Self::linear_native_mrow`]'s shape with
    /// `native_mmv.comp`'s integer-dot math — the weight sub-block is unpacked once into packed
    /// int8 words and dp4a'd against every row's pre-quantized activation block (`qa`/`dact`/
    /// `sact` from [`Self::quant_q8`] over `rows` rows). NUM_ROWS=2 outputs per workgroup
    /// (grid = ceil(out_f/2)). Caller gates on `crate::gemm::native_mmv_mrow_kernel_name`.
    ///
    /// `rows == 1` is not a special case: it is THE m=1 decode kernel now (see
    /// `native_mmv_mrow.comp`'s header). A row's math depends only on its own `qa`/`dact`/`sact`
    /// slice and is bit-identical whether `rows` is 1 or 16 — same threads, same sub-block
    /// striding, same accumulation order, same subgroupAdd width — which is exactly the guarantee
    /// `mmv_row1_bit_identical` proves and MTP token-identity needs. `residual`: fused
    /// `y = residual + x·Wᵀ` (only legal at `rows == 1`, the decode Linear+Add fusion — asserted)
    /// or `None` for the plain `y = x·Wᵀ` write used at every `rows`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv_mrow(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        w_base: usize,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        debug_assert!((1..=16).contains(&rows));
        debug_assert!(
            residual.is_none() || rows == 1,
            "fused residual is decode-only (rows=1)"
        );
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_mmv_mrow requires a u64 BDA device address");
        self.linear_mmv_mrow_at(
            dtype, arena_addr, w_base, qa, dact, sact, residual, y, rows, in_f, out_f,
        );
    }

    /// FUSE_QUANT variant of [`Self::linear_mmv_mrow`] — reads f32 activations directly and
    /// quantizes per 32-block inline, saving the separate `quant_q8` dispatch. Same push layout
    /// and BDA weight convention, but bindings are reduced (no qa/dact/sact buffers).
    /// Opt-in behind `mmv_mw.fuse_quant`; Q4_K/Q6_K only.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv_mrow_fuseq(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        w_base: usize,
        x: &dyn Buffer, // [rows, in_f] f32 activations
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_mmv_mrow_fuseq requires a u64 BDA device address");
        self.linear_mmv_mrow_fuseq_at(dtype, arena_addr, w_base, x, residual, y, rows, in_f, out_f);
    }

    /// [`Self::linear_mmv_mrow_fuseq`] for a weight read by 64-bit address `arena_addr` alone (a
    /// resident weight's BDA, or a streamed slot's arena base).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv_mrow_fuseq_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        x: &dyn Buffer, // [rows, in_f] f32 activations
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        debug_assert!(
            (1..=4).contains(&rows),
            "FUSE_QUANT is decode-only (rows<=4)"
        );
        debug_assert!(
            residual.is_none() || rows == 1,
            "fused residual is decode-only (rows=1)"
        );
        let res = residual.is_some();
        // Callers gate on this same lookup (`mmv_mrow_fuseq_variant`), so a miss is a caller bug.
        let (name, spv, outs) =
            mmv_mrow_fuseq_variant(self.vk(), dtype, in_f, res, MmvO4::of(self.be.tuning()))
                .unwrap_or_else(|| {
                    panic!(
                        "linear_mmv_mrow_fuseq: no FUSE_QUANT build for {dtype:?} residual={res}"
                    )
                });
        let nbind: usize = if res { 3 } else { 2 };
        let k = self.be.kernel(name, spv, nbind, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let groups = (out_f as u32).div_ceil(outs);
        let mut bufs = vec![Self::vkb(x)];
        if let Some(r) = residual {
            bufs.push(Self::vkb(r));
        }
        bufs.push(Self::vkb(y));
        // FILLER: the fused kernel has only 2-3 bindings but the BDA-read weight's SSBO slot
        // (binding 0) must still be a legal descriptor. x is already at binding 0 — ok.
        self.math(om::INT8_FUSED);
        self.dispatch_wide(k, &bufs, 1, &push, groups);
    }

    /// Native-block dequant GEMV with fused residual add: `y = residual + x·Wᵀ`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_add_native(
        &self,
        dtype: infr_core::DType,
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
            .expect("resident-BDA weight: linear_add_native requires a u64 BDA device address");
        self.linear_add_native_at(dtype, arena_addr, x, residual, y, rows, in_f, out_f);
    }

    /// `-DSTREAMED` twin of [`Self::linear_add_native`] (fused-residual native dequant GEMV).
    /// Mirrors the resident dispatcher's SG → variant → RM → plain-GEMV routing precedence EXACTLY
    /// (same heuristics, same env escapes) so a parity test comparing the two at the same shape
    /// lands on the same kernel. Same arena-by-address convention as
    /// [`Self::linear_native_at`] — binding 0 (the resident build's weight SSBO) takes a small
    /// FILLER (`x`) since the arena is never bound as a descriptor; `arena_lo`/`arena_hi` are
    /// appended LAST to the push block, after the resident `w_base` slot (always 0 — the residual
    /// native GEMV is not used for stacked experts). Reached through [`Self::linear_add_native`]
    /// for a resident weight; a streamed weight never takes the fused Linear+Add yet (the adapter's
    /// `execute_static` unfuses it).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_add_native_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        x: &dyn Buffer,
        residual: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        assert_native_k("linear_add_native_at", in_f);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        // push[12..16] = w_base, 0 (residual native GEMV is not used for stacked experts).
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let bufs = [
            Self::vkb(x),
            Self::vkb(x),
            Self::vkb(residual),
            Self::vkb(y),
        ];
        // Reassociation-tolerant subgroup route — precedence over RM, mirrors linear_add_native.
        if rows == 1 {
            if let Some(nr) = native_sg_choice(dtype, in_f, out_f, self.tuning()) {
                if let Some((name, spv)) = crate::gemm::native_sg_streamed_build_spv(dtype, true) {
                    let k = self
                        .be
                        .kernel_params(name, spv, 4, 24, self.gemv_sg_params(nr));
                    self.math(om::F32_LINEAR);
                    self.dispatch_wide(k, &bufs, 1, &push, (out_f as u32).div_ceil(nr));
                    return;
                }
            }
        }
        // Multi-output-row route — mirrors linear_add_native's variant-then-RM fallback.
        if rows == 1 {
            if let Some(v) = &self.tuning().gemv_variant {
                if let Some((name, spv)) =
                    crate::gemm::native_rm_v2_streamed_build_spv(v, dtype, true)
                {
                    let rm: u32 = 2;
                    let k = self.be.kernel(name, spv, 4, 24);
                    self.math(om::F32_LINEAR);
                    self.dispatch_wide(k, &bufs, 1, &push, (out_f as u32).div_ceil(rm));
                    return;
                }
            }
            if let Some(rm) = native_rm_choice(dtype, out_f, self.tuning()) {
                if let Some((name, spv)) =
                    crate::gemm::native_rm_streamed_build_spv(dtype, true, rm)
                {
                    let k = self.be.kernel(name, spv, 4, 24);
                    self.math(om::F32_LINEAR);
                    self.dispatch_wide(k, &bufs, 1, &push, (out_f as u32).div_ceil(rm));
                    return;
                }
            }
        }
        let (name, spv, math, per_wg) = self.native_gemv_build(dtype, NativeGemv::Residual);
        let k = self.be.kernel(name, spv, 4, 24);
        self.math(math);
        let groups = rows as u32 * (out_f as u32).div_ceil(per_wg);
        self.dispatch_wide(k, &bufs, 1, &push, groups);
    }

    /// Int8 dp4a decode GEMV (m=1): `y = x·Wᵀ` with `x` pre-quantized via [`Self::quant_q8`]
    /// (qa/dact/sact). NUM_ROWS=2 — one workgroup per 2 consecutive outputs (`ceil(out_f/2)`
    /// grid), the activation block read once for both. `w_base` = element offset (fused-QKV
    /// slices). Caller gates on `crate::gemm::native_mmv_kernel_name`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        w_base: usize,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_mmv requires a u64 BDA device address");
        self.linear_mmv_at(dtype, arena_addr, w_base, qa, dact, sact, y, in_f, out_f);
    }

    /// Int8 dp4a decode GEMV with fused residual add: `y = residual + x·Wᵀ` (see
    /// [`Self::linear_mmv`]).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_add_mmv(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        residual: &dyn Buffer,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_add_mmv requires a u64 BDA device address");
        self.linear_add_mmv_at(dtype, arena_addr, qa, dact, sact, residual, y, in_f, out_f);
    }

    /// `-DSTREAMED` twin of [`Self::linear_add_mmv`] (fused-residual int8 dp4a decode GEMV). Same
    /// arena-by-address / FILLER convention as [`Self::linear_mmv_at`] — binding 0 (the
    /// resident build's weight SSBO) takes a small FILLER (`qa`) since the arena is never bound as a
    /// descriptor; `residual` is inserted right before the trailing `y` write (6 bindings total, vs
    /// the plain arm's 5), and `arena_lo`/`arena_hi` are appended LAST to the push block. Reached
    /// through [`Self::linear_add_mmv`] for a resident weight; a streamed weight never takes the
    /// fused Linear+Add yet (the adapter's `execute_static` unfuses it).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_add_mmv_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        residual: &dyn Buffer,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
    ) {
        assert_native_k("linear_add_mmv_at", in_f);
        self.label_gemv("mmv_add_streamed", 1, in_f, out_f);
        let (name, spv) =
            crate::gemm::native_mmv_spv(dtype, true).expect("native mmv res streamed spv");
        let k = self.be.kernel(name, spv, 6, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&1u32.to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        // push[12..16] = w_base, 0 (the residual GEMV never reads stacked experts).
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        self.math(om::int8(Q8_PLAIN));
        self.dispatch_wide(
            k,
            &[
                Self::vkb(qa),
                Self::vkb(qa),
                Self::vkb(dact),
                Self::vkb(sact),
                Self::vkb(residual),
                Self::vkb(y),
            ],
            1,
            &push,
            (out_f as u32).div_ceil(2),
        );
    }

    /// Multi-warp int8 dp4a decode GEMV (`native_mmv_mw.comp`, `warps` rows/block, subgroupAdd).
    /// `residual` selects the fused-residual variant (extra `residual` binding).
    ///
    /// Returns [`infr_core::Error::Backend`] if `w` has no BDA device address or no SPIR-V build
    /// exists for `(dtype, residual.is_some(), warps, self.sg16())`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv_mw(
        &self,
        dtype: infr_core::DType,
        warps: u32,
        w: &dyn Buffer,
        w_base: usize,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
    ) -> Result<()> {
        let arena_addr = w.device_addr().ok_or_else(|| {
            be("resident-BDA weight: linear_mmv_mw requires a u64 BDA device address")
        })?;
        self.linear_mmv_mw_at(
            dtype, warps, arena_addr, w_base, qa, dact, sact, residual, y, in_f, out_f,
        )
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

    /// Id-indexed native-block GEMV `y = x · W[ids[slot]]ᵀ` from a stacked expert tensor (element
    /// stride per expert). Lets GPU-resident MoE decode pick the expert from a GPU buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native_id(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        ids: &dyn Buffer,
        slot: usize,
        stride: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_native_id requires a u64 BDA device address");
        let stride_bytes = expert_stride_bytes(dtype, stride);
        self.linear_native_id_at(
            dtype,
            arena_addr,
            stride_bytes,
            ids,
            slot,
            x,
            y,
            rows,
            in_f,
            out_f,
        );
    }

    /// Multi-slot id GEMV: all `n_used` experts in ONE dispatch → `y` is [n_used, out_f]. The experts
    /// run concurrently (no inter-expert barrier). `x_per_slot`: false → all slots read the same row
    /// `x` (gate/up); true → slot reads `x[slot*in_f..]` (down). Decode FFN fusion.
    ///
    /// `rows`: widens the SAME dispatch to `rows` independent tokens — `ids`/`wts`/`y` become
    /// `[rows, n_used, ...]` flat (the shader splits its flat `slot_global` index back into
    /// `row`/`slot` using `n_used`, so no push-constant change is needed here). `rows == 1` is the
    /// original decode call. This is the MoE small-m fast path (see `Op::MoeFfn` in
    /// adapter/lower/moe.rs): for a handful of prefill tokens it dispatches per-ACTIVE-expert GEMVs
    /// over only the routed rows, instead of the batched path's whole-expert-bank streaming GEMM.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native_id_multi(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        ids: &dyn Buffer,
        n_used: usize,
        stride: usize,
        x: &dyn Buffer,
        x_per_slot: bool,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        rows: usize,
    ) {
        let arena_addr = w.device_addr().expect(
            "resident-BDA weight: linear_native_id_multi requires a u64 BDA device address",
        );
        let stride_bytes = expert_stride_bytes(dtype, stride);
        self.linear_native_id_multi_at(
            dtype,
            arena_addr,
            stride_bytes,
            ids,
            n_used,
            x,
            x_per_slot,
            y,
            in_f,
            out_f,
            rows,
        );
    }

    /// `-DSTREAMED` twin of [`Self::linear_native_id`] (slice A4 build-variant: see
    /// `crate::gemm::native_id_build_spv`). The stacked expert tensor lives at
    /// `arena_addr` in a resident BDA arena; `stride_bytes` is the per-expert BYTE stride the
    /// shader applies on the 64-bit pointer (`w_addr = arena + u64(ids[slot]) * u64(stride_bytes)`)
    /// — the u32 element-space `ids*stride` multiply this replaces wraps past 2^32 elements.
    /// Binding 0 (the resident weight SSBO) takes a small FILLER (`x`). [`Self::linear_native_id`]
    /// forks here when its weight buffer is arena-allocated (`w.device_addr()`).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native_id_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        stride_bytes: u32,
        ids: &dyn Buffer,
        slot: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        assert_native_k("linear_native_id_at", in_f);
        self.label_gemv("gemv_id_streamed", rows, in_f, out_f);
        let (name, spv) = crate::gemm::native_id_build_spv(dtype).expect("native id streamed spv");
        let k = self.be.kernel(name, spv, 4, 28);
        let mut push = [0u8; 28];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(slot as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&stride_bytes.to_ne_bytes());
        push[20..24].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        self.math(om::F32_LINEAR);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(x), Self::vkb(ids), Self::vkb(y)],
            1,
            &push,
            (rows * out_f) as u32,
        );
    }

    /// `-DSTREAMED` twin of [`Self::linear_native_id_multi`] (slice A4 build-variant: see
    /// `crate::gemm::native_idm_build_spv`). Same BYTE-stride-on-the-pointer convention
    /// as [`Self::linear_native_id_at`]. Mirrors the resident dispatcher's SG routing (m=1
    /// decode, Q6_K/Q5_K/IQ3_S projection band) so a parity test comparing the two at the same
    /// shape lands on the same kernel. [`Self::linear_native_id_multi`] forks here when its weight
    /// buffer is arena-allocated (`w.device_addr()`).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native_id_multi_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        stride_bytes: u32,
        ids: &dyn Buffer,
        n_used: usize,
        x: &dyn Buffer,
        x_per_slot: bool,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        rows: usize,
    ) {
        assert_native_k("linear_native_id_multi_at", in_f);
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(n_used as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&stride_bytes.to_ne_bytes());
        push[16..20].copy_from_slice(&(x_per_slot as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let bufs = [Self::vkb(x), Self::vkb(x), Self::vkb(ids), Self::vkb(y)];
        // `moe.coopvec`: an F16 expert bank on a VK_NV_cooperative_vector device takes the coopvec
        // build (same push constants and bindings), one invocation per 16 output rows.
        if crate::gemm::moe_f16_coopvec_ok(
            self.be.caps(),
            self.tuning(),
            dtype,
            in_f,
            out_f,
            arena_addr,
            stride_bytes,
        ) {
            let (name, spv) = crate::gemm::native_idm_f16_coopvec_spv();
            self.label_gemv(name, rows, in_f, out_f);
            let k = self.be.kernel(name, spv, 4, 32);
            let groups = crate::gemm::idm_f16_coopvec_groups(rows, n_used, out_f);
            self.math(om::f16_operand(infr_core::DType::F16));
            self.dispatch_wide(k, &bufs, 1, &push, groups);
            return;
        }
        if rows == 1 {
            if let Some(nr) = native_id_sg_choice(dtype, in_f, out_f, self.tuning()) {
                if let Some((name, spv)) =
                    crate::gemm::native_idm_sg_build_spv(dtype, nr, self.sg16())
                {
                    let k = self.be.kernel_sg(name, spv, 4, 32, self.sgp());
                    let groups = (n_used * out_f.div_ceil(nr as usize)) as u32;
                    self.math(om::F32_LINEAR);
                    self.dispatch_wide(k, &bufs, 1, &push, groups);
                    return;
                }
            }
        }
        let (name, spv) =
            crate::gemm::native_idm_build_spv(dtype).expect("native idm streamed spv");
        let k = self.be.kernel(name, spv, 4, 32);
        self.math(om::F32_LINEAR);
        self.dispatch_wide(k, &bufs, 1, &push, (rows * n_used * out_f) as u32);
    }

    /// [`Self::linear_native_id`]'s paged twin: `w` is a `GpuPager` arena (fixed uniform slots, not one
    /// contiguous per-expert tensor) and `lut` a run of per-expert resident SLOT INDICES for
    /// exactly this layer — the kernel sets `w_addr = arena_base + uint64_t(lut[lut_base +
    /// ids[slot_idx]]) * slot_bytes` with the layer-LOCAL expert ids moe_topk produced (no host
    /// global-id rewrite; see `shaders/native_gemv_id.comp`'s `-DPAGED` branch — `lut_base` rides
    /// the otherwise-unused `stride` push slot). `lut` is the session's write-once LUT tape window in the inline paths
    /// (see `MoePagerSession::lut_window`). Always the tree kernel — the SG variant has no paged
    /// build (Q6_K/Q5_K only, gated off; see `native_id_sg_choice`'s doc — a paged model never
    /// reaches that gate today since MoE auto-fit picks the pager only on overflow, but this
    /// keeps the two builds from silently diverging if that changes).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native_id_paged(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        slot_bytes: u32,
        lut: &dyn Buffer,
        ids: &dyn Buffer,
        slot: usize,
        lut_base: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        assert_native_k("linear_native_id_paged", in_f);
        self.label_gemv("gemv_id_paged", rows, in_f, out_f);
        let name =
            crate::linear::native_id_paged_kernel_name(dtype).expect("native id paged kernel");
        let spv = crate::gemm::native_id_paged_build_spv(dtype).expect("native id paged spv");
        let k = self.be.kernel(name, spv, 5, 32);
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(slot as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(lut_base as u32).to_ne_bytes());
        // Arena base address (lo/hi) + per-slot byte stride: the `-DPAGED` shader reads the arena
        // by device address, not through binding 0 (see native_weight_addr.glsl).
        push[20..24].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&slot_bytes.to_ne_bytes());
        // Binding order MUST match the shader's `-DPAGED` layout (`native_gemv_id.comp`) AND keep
        // `y` last: `dispatch3`'s hazard tracking treats the tail `n_out` buffers as writes and
        // everything before as reads (one contiguous split) — `y` bound before `lut` would get
        // mis-tracked as a read, silently dropping the barrier a later dispatch needs. Binding 0
        // (the old arena SSBO) is now unread by the shader; it takes a harmless filler (`lut`
        // again — a valid, small, read-only buffer) so the descriptor set stays fully written.
        self.math(om::F32_LINEAR);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(lut),
                Self::vkb(x),
                Self::vkb(ids),
                Self::vkb(lut),
                Self::vkb(y),
            ],
            1,
            &push,
            (rows * out_f) as u32,
        );
    }

    /// [`Self::linear_native_id_multi`]'s paged twin — same local-ids + LUT-window hop as
    /// [`Self::linear_native_id_paged`] (`w_addr = arena_base + uint64_t(lut[lut_base + ids[slot]]) *
    /// slot_bytes`), for the decode/small-m all-`n_used`-experts-in-one-dispatch path. Always the
    /// tree kernel (see
    /// [`Self::linear_native_id_paged`]'s doc for why the SG fast path is skipped).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native_id_multi_paged(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        slot_bytes: u32,
        lut: &dyn Buffer,
        ids: &dyn Buffer,
        n_used: usize,
        lut_base: usize,
        x: &dyn Buffer,
        x_per_slot: bool,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        rows: usize,
    ) {
        assert_native_k("linear_native_id_multi_paged", in_f);
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(n_used as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(lut_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(x_per_slot as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(rows as u32).to_ne_bytes());
        // Arena base address (lo/hi) + per-slot byte stride — see `linear_native_id_paged`.
        push[24..28].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        push[32..36].copy_from_slice(&slot_bytes.to_ne_bytes());
        // `y` last — see `linear_native_id_paged`'s doc on why binding order matters for
        // `dispatch3`'s hazard tracking. Binding 0 (old arena SSBO) is unread; `lut` fills it.
        let bufs = [
            Self::vkb(lut),
            Self::vkb(x),
            Self::vkb(ids),
            Self::vkb(lut),
            Self::vkb(y),
        ];
        let name =
            crate::linear::native_idm_paged_kernel_name(dtype).expect("native idm paged kernel");
        let spv = crate::gemm::native_idm_paged_build_spv(dtype).expect("native idm paged spv");
        let k = self.be.kernel(name, spv, 5, 36);
        self.math(om::F32_LINEAR);
        self.dispatch_wide(k, &bufs, 1, &push, (rows * n_used * out_f) as u32);
    }

    /// Multi-slot id-indexed Q4_K dp4a (mmq) GEMV: like `linear_native_id_multi` but using hardware
    /// int8 dot-product against pre-quantized activations (`qa`/`dact`/`sact` from `quant_q8`, shared
    /// across slots). Q4_K weights only. `y` is [n_used, out_f].
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv_id_multi_q4k(
        &self,
        w: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        ids: &dyn Buffer,
        n_used: usize,
        stride: usize,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
    ) {
        let arena_addr = w.device_addr().expect(
            "resident-BDA weight: linear_mmv_id_multi_q4k requires a u64 BDA device address",
        );
        let stride_bytes = expert_stride_bytes(infr_core::DType::Q4K, stride);
        self.linear_mmv_id_multi_q4k_at(
            arena_addr,
            stride_bytes,
            qa,
            dact,
            sact,
            ids,
            n_used,
            y,
            in_f,
            out_f,
        );
    }

    /// `-DSTREAMED` twin of [`Self::linear_mmv_id_multi_q4k`] (slice A4 build-variant: see
    /// `crate::gemm::native_mmv_id_q4k_spv`). Same BYTE-stride-on-the-pointer convention
    /// as [`Self::linear_native_id_at`]; binding 0 takes a small FILLER (`qa`).
    /// [`Self::linear_mmv_id_multi_q4k`] forks here when its weight buffer is arena-allocated
    /// (`w.device_addr()`).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv_id_multi_q4k_at(
        &self,
        arena_addr: u64,
        stride_bytes: u32,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        ids: &dyn Buffer,
        n_used: usize,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
    ) {
        assert_native_k("linear_mmv_id_multi_q4k_at", in_f);
        let k = self.be.kernel(
            "native_mmv_id_q4k",
            crate::gemm::native_mmv_id_q4k_spv(),
            6,
            24,
        );
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(n_used as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&stride_bytes.to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        self.math(om::int8(Q8_PLAIN));
        self.dispatch_wide(
            k,
            &[
                Self::vkb(qa),
                Self::vkb(qa),
                Self::vkb(dact),
                Self::vkb(sact),
                Self::vkb(ids),
                Self::vkb(y),
            ],
            1,
            &push,
            (n_used * out_f) as u32,
        );
    }
}
