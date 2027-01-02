//! The `Recorder`'s native-block linear layers, their id-indexed forms included.

use super::*;

/// Which plain native GEMV [`Recorder::native_gemv_build`] selects. The residual and the
/// multi-row forms are separate builds, and no build is both.
#[derive(Clone, Copy, PartialEq, Eq)]
enum NativeGemv {
    Plain,
    Residual,
    MultiRow,
    MultiRow16,
}

/// One build chosen by [`Recorder::native_gemv_build`]: its cache name, SPIR-V, declared
/// precision, output rows per workgroup, and whether it uses `params.glsl` (`true` for
/// `native_gemv_bf16.comp` builds, `false` for unpinned shared-tree `native_gemv.comp` builds).
struct NativeGemvBuild {
    name: &'static str,
    spv: &'static [u32],
    math: Precision,
    per_wg: u32,
    use_params: bool,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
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
    /// counterpart would fire — the build tables are 1:1 mirrored (see `kernels/gemv.rs`), so
    /// every branch reachable here has a streamed kernel to route to.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
            && crate::kernels::bf16_gemv_variant(self.be.caps(), self.tuning())
                == crate::kernels::Bf16GemvVariant::Default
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
            if w_base == 0
                && crate::kernels::quant_coopvec_gemv_ok(
                    self.be.caps(),
                    self.tuning(),
                    self.be.coopvec_i8_i32(),
                    dtype,
                    rows,
                    in_f,
                    out_f,
                    arena_addr,
                )
            {
                self.linear_native_at(dtype, arena_addr, w_base, x, y, rows, in_f, out_f);
                return;
            }
            if let Some(nr) = native_sg_choice(dtype, in_f, out_f, self.tuning())
                && crate::kernels::native_sg_streamed_build_spv(dtype, false).is_some()
            {
                self.linear_native_sg_at(dtype, arena_addr, w_base, x, y, in_f, out_f, nr);
                return;
            }
            if let Some(v) = &self.tuning().gemv_variant
                && crate::kernels::native_rm_v2_streamed_build_spv(v, dtype, false).is_some()
            {
                self.linear_native_rm_v2_at(v, dtype, arena_addr, w_base, x, y, in_f, out_f);
                return;
            }
            if let Some(rm) = native_rm_choice(dtype, out_f, self.tuning())
                && crate::kernels::native_rm_streamed_build_spv(dtype, false, rm).is_some()
            {
                self.linear_native_rm_at(dtype, arena_addr, w_base, x, y, in_f, out_f, rm);
                return;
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
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
        if !self.native_k_fits("linear_native_at", in_f) {
            return;
        }
        if w_base == 0
            && crate::kernels::quant_coopvec_gemv_ok(
                self.be.caps(),
                self.tuning(),
                self.be.coopvec_i8_i32(),
                dtype,
                rows,
                in_f,
                out_f,
                arena_addr,
            )
            && let Some((name, spv)) = crate::kernels::native_quant_coopvec_spv(dtype, false)
        {
            self.label_gemv(name, rows, in_f, out_f);
            let k = self.be.kernel(name, spv, 3, 20);
            let mut push = [0u8; 20];
            push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
            push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
            push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
            push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
            push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
            self.math(om::int8(crate::recorder::Q8_PLAIN));
            self.dispatch_wide(
                k,
                &[Self::vkb(x), Self::vkb(x), Self::vkb(y)],
                1,
                &push,
                crate::kernels::quant_coopvec_groups(out_f),
            );
            return;
        }
        self.label_gemv("gemv_streamed", rows, in_f, out_f);
        let b = self.native_gemv_build(dtype, NativeGemv::Plain);
        let k = if b.use_params {
            self.be
                .kernel_params(b.name, b.spv, 3, 24, self.wg64_native_params())
        } else {
            self.be.kernel(b.name, b.spv, 3, 24)
        };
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
            self.math(b.math);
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
                |n| n.div_ceil(b.per_wg),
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
        self.math(b.math);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            rows as u32 * (out_f as u32).div_ceil(b.per_wg),
        );
    }

    /// The plain native GEMV build of `dtype` of the given `kind`: its kernel name and SPIR-V,
    /// the precision its dispatch declares, the output rows one of its workgroups owns (more than
    /// one only for an F16 build, `gemv.f16_rows`), and whether it takes `params.glsl` (`true` for
    /// every `native_gemv_bf16.comp` build, F16 and BF16 alike, sizing `part` by `P_WARPS` across
    /// all subgroup widths). Panics on a dtype without a build.
    fn native_gemv_build(&self, dtype: infr_core::DType, kind: NativeGemv) -> NativeGemvBuild {
        let mrow = matches!(kind, NativeGemv::MultiRow | NativeGemv::MultiRow16);
        let res = kind == NativeGemv::Residual;
        if dtype == infr_core::DType::F16 {
            if kind == NativeGemv::MultiRow16 {
                let (name, spv) = crate::kernels::native_mrow_f16_m16_spv();
                return NativeGemvBuild {
                    name,
                    spv,
                    math: om::F32_LINEAR,
                    per_wg: 1,
                    use_params: true,
                };
            }
            let per_wg = self.tuning().gemv_f16_rows;
            let (name, spv) = if mrow {
                crate::kernels::native_mrow_f16_spv(per_wg)
            } else {
                crate::kernels::native_f16_build_spv(per_wg, res)
            };
            return NativeGemvBuild {
                name,
                spv,
                math: om::F32_LINEAR,
                per_wg,
                use_params: true,
            };
        }
        if dtype == infr_core::DType::Bf16 {
            let v = crate::kernels::bf16_gemv_variant(self.be.caps(), self.tuning());
            let (name, spv) = if mrow {
                crate::kernels::native_mrow_bf16_spv(v)
            } else {
                crate::kernels::native_bf16_build_spv(v, res)
            };
            let math = if v == crate::kernels::Bf16GemvVariant::Bf16Dot {
                om::bf16_operand(infr_core::DType::Bf16)
            } else {
                om::F32_LINEAR
            };
            return NativeGemvBuild {
                name,
                spv,
                math,
                per_wg: 1,
                use_params: true,
            };
        }
        let (name, spv) = if mrow {
            crate::kernels::native_mrow_spv(dtype, false).expect("native mrow streamed spv")
        } else {
            crate::kernels::native_streamed_build_spv(dtype, res).expect("native streamed GEMV spv")
        };
        NativeGemvBuild {
            name,
            spv,
            math: om::F32_LINEAR,
            per_wg: 1,
            use_params: false,
        }
    }

    /// Multi-row native GEMV (`2 <= rows <= GEMV_MROW_ROWS`, or up to `GEMV_MROW_M16_ROWS` for
    /// F16, which takes `native_mrow_f16_m16` above 8 rows): the GEMV's out_f-wide
    /// cooperative-over-K grid, each workgroup decoding a weight sub-block ONCE and dotting it
    /// against every row — the spec-decode verify / short-suffix-prefill shape, where the
    /// single-M-tile coopmat GEMM
    /// underfills the GPU (measured 51-182 GB/s effective vs the GEMV's 292-651 on a 7900 XTX)
    /// and the plain GEMV re-streams the weight per row. Same push layout as the GEMV; `w_off`
    /// (fused-QKV slices) rides `w_base`. `residual`: fused `y = residual + x·Wᵀ` for the
    /// `native_gemv_mrow.comp` builds (the `-DUSE_RES` twin), one residual row per output row.
    /// Caller gates on `crate::kernels::native_mrow_kernel_name`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn linear_native_mrow(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        w_base: usize,
        x: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_native_mrow requires a u64 BDA device address");
        self.linear_native_mrow_at(dtype, arena_addr, w_base, x, residual, y, rows, in_f, out_f);
    }

    /// `-DSTREAMED` twin of [`Self::linear_native_mrow`] (slice A1 build-variant: see
    /// `crate::kernels::native_mrow_spv`). Same arena-by-address convention as
    /// [`Self::linear_native_at`] — binding 0 (the resident build's weight SSBO) takes a
    /// small FILLER (`x`) since the arena is never bound as a descriptor; `residual` inserts the
    /// residual binding right before the trailing `y` write. The adapter's `quant_linear`
    /// dispatches it for resident and streamed weights alike; a fused multi-row residual passes
    /// its `residual` to this same entry.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn linear_native_mrow_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        x: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let max_rows = if dtype == infr_core::DType::F16
            || crate::kernels::native_mrow_m16_spv(dtype, residual.is_some()).is_some()
        {
            GEMV_MROW_M16_ROWS
        } else {
            GEMV_MROW_ROWS
        };
        assert_mrow_rows("linear_native_mrow_at", rows, 2, max_rows);
        if !self.native_k_fits("linear_native_mrow_at", in_f) {
            return;
        }
        self.label_gemv("mrow_streamed", rows, in_f, out_f);
        self.be
            .note_linear_tier(crate::LinearTierEvent::MrowDequant);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        if matches!(dtype, infr_core::DType::F16 | infr_core::DType::Bf16) {
            assert!(
                residual.is_none(),
                "linear_native_mrow_at: no fused-residual build for {dtype:?}"
            );
            let kind = if dtype == infr_core::DType::F16 && rows > GEMV_MROW_ROWS {
                NativeGemv::MultiRow16
            } else {
                NativeGemv::MultiRow
            };
            let b = self.native_gemv_build(dtype, kind);
            let k = self
                .be
                .kernel_params(b.name, b.spv, 3, 24, self.wg64_native_params());
            self.math(b.math);
            self.dispatch_wide(
                k,
                &[Self::vkb(x), Self::vkb(x), Self::vkb(y)],
                1,
                &push,
                (out_f as u32).div_ceil(b.per_wg),
            );
            return;
        }
        let (name, spv) = if rows > GEMV_MROW_ROWS {
            crate::kernels::native_mrow_m16_spv(dtype, residual.is_some())
                .unwrap_or_else(|| panic!("native_mrow_m16_spv: no m16 mrow build for {dtype:?}"))
        } else {
            crate::kernels::native_mrow_spv(dtype, residual.is_some())
                .unwrap_or_else(|| panic!("native_mrow_spv: no mrow build for {dtype:?}"))
        };
        let k = self.be.kernel_params(
            name,
            spv,
            if residual.is_some() { 4 } else { 3 },
            24,
            self.wg64_params(),
        );
        let mut bufs = vec![Self::vkb(x), Self::vkb(x)];
        if let Some(r) = residual {
            bufs.push(Self::vkb(r));
        }
        bufs.push(Self::vkb(y));
        self.math(om::F32_LINEAR);
        self.dispatch_wide(k, &bufs, 1, &push, out_f as u32);
    }

    /// `-DSTREAMED` twin of the reassociation-tolerant subgroup+NUM_ROWS decode GEMV
    /// (`native_gemv_sg.comp`, slice A1 build-variant: see
    /// `crate::kernels::native_sg_streamed_build_spv`). `m=1` decode only (matches the resident SG
    /// route's own gate); `nr` ∈ {2,4,8}. Dispatched through [`Self::linear_native_routed_at`].
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
        if !self.native_k_fits("linear_native_sg_at", in_f) {
            return;
        }
        self.label_gemv("gemv_sg_streamed", 1, in_f, out_f);
        let (name, spv) = crate::kernels::native_sg_streamed_build_spv(dtype, false)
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
    /// build-variant: see `crate::kernels::native_rm_streamed_build_spv`). `m=1` decode only
    /// (matches the resident RM route's own gate); `rm` ∈ {2,4}. Dispatched through
    /// [`Self::linear_native_routed_at`].
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
        if !self.native_k_fits("linear_native_rm_at", in_f) {
            return;
        }
        self.label_gemv("gemv_rm_streamed", 1, in_f, out_f);
        let (name, spv) = crate::kernels::native_rm_streamed_build_spv(dtype, false, rm)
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

    /// `-DSTREAMED` twin of a `gemv.variant` RM kernel build (`native_gemv_rm_v2.comp`, slice A1
    /// build-variant: see `crate::kernels::native_rm_v2_streamed_build_spv`). `m=1` decode only,
    /// `RM=2` fixed (all current variant builds). Dispatched through
    /// [`Self::linear_native_routed_at`] when a GEMV variant is configured.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
        if !self.native_k_fits("linear_native_rm_v2_at", in_f) {
            return;
        }
        self.label_gemv("gemv_rm_v2_streamed", 1, in_f, out_f);
        let (name, spv) = crate::kernels::native_rm_v2_streamed_build_spv(variant, dtype, false)
            .expect("native rm_v2 streamed spv");
        let k = match variant {
            "reg" => self
                .be
                .kernel_params(name, spv, 3, 24, self.gemv_reg_params(in_f)),
            "sg" => self.be.kernel_params(name, spv, 3, 24, self.wg64_params()),
            _ => self.be.kernel(name, spv, 3, 24),
        };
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

    /// Native-block dequant GEMV with fused residual add: `y = residual + x·Wᵀ`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
    /// for a resident weight and through the adapter's fused Linear+Add lowering for a streamed
    /// slot's arena address.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
        if !self.native_k_fits("linear_add_native_at", in_f) {
            return;
        }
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
        if rows == 1
            && let Some(nr) = native_sg_choice(dtype, in_f, out_f, self.tuning())
            && let Some((name, spv)) = crate::kernels::native_sg_streamed_build_spv(dtype, true)
        {
            let k = self
                .be
                .kernel_params(name, spv, 4, 24, self.gemv_sg_params(nr));
            self.math(om::F32_LINEAR);
            self.dispatch_wide(k, &bufs, 1, &push, (out_f as u32).div_ceil(nr));
            return;
        }
        // Multi-output-row route — mirrors linear_add_native's variant-then-RM fallback.
        if rows == 1 {
            if let Some(v) = &self.tuning().gemv_variant
                && let Some((name, spv)) =
                    crate::kernels::native_rm_v2_streamed_build_spv(v, dtype, true)
            {
                let rm: u32 = 2;
                let k = match v.as_str() {
                    "reg" => self
                        .be
                        .kernel_params(name, spv, 4, 24, self.gemv_reg_params(in_f)),
                    "sg" => self.be.kernel_params(name, spv, 4, 24, self.wg64_params()),
                    _ => self.be.kernel(name, spv, 4, 24),
                };
                self.math(om::F32_LINEAR);
                self.dispatch_wide(k, &bufs, 1, &push, (out_f as u32).div_ceil(rm));
                return;
            }
            if let Some(rm) = native_rm_choice(dtype, out_f, self.tuning())
                && let Some((name, spv)) =
                    crate::kernels::native_rm_streamed_build_spv(dtype, true, rm)
            {
                let k = self.be.kernel(name, spv, 4, 24);
                self.math(om::F32_LINEAR);
                self.dispatch_wide(k, &bufs, 1, &push, (out_f as u32).div_ceil(rm));
                return;
            }
        }
        let b = self.native_gemv_build(dtype, NativeGemv::Residual);
        let k = if b.use_params {
            self.be
                .kernel_params(b.name, b.spv, 4, 24, self.wg64_native_params())
        } else {
            self.be.kernel(b.name, b.spv, 4, 24)
        };
        self.math(b.math);
        let groups = rows as u32 * (out_f as u32).div_ceil(b.per_wg);
        self.dispatch_wide(k, &bufs, 1, &push, groups);
    }

    /// Id-indexed native-block GEMV `y = x · W[ids[slot]]ᵀ` from a stacked expert tensor (element
    /// stride per expert). Lets GPU-resident MoE decode pick the expert from a GPU buffer.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
        let Some(stride_bytes) = self.expert_stride(dtype, stride) else {
            return;
        };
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
    /// original decode call. This is the MoE small-m fast path (see `small_m_ffn` in
    /// adapter/lower/moe/small_m.rs): for a handful of prefill tokens it dispatches
    /// per-ACTIVE-expert GEMVs over only the routed rows, instead of the batched path's
    /// whole-expert-bank streaming GEMM.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
        let Some(stride_bytes) = self.expert_stride(dtype, stride) else {
            return;
        };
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
    /// `crate::kernels::native_id_build_spv`). The stacked expert tensor lives at
    /// `arena_addr` in a resident BDA arena; `stride_bytes` is the per-expert BYTE stride the
    /// shader applies on the 64-bit pointer (`w_addr = arena + u64(ids[slot]) * u64(stride_bytes)`)
    /// — the u32 element-space `ids*stride` multiply this replaces wraps past 2^32 elements.
    /// Binding 0 (the resident weight SSBO) takes a small FILLER (`x`). [`Self::linear_native_id`]
    /// forks here when its weight buffer is arena-allocated (`w.device_addr()`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
        if !self.native_k_fits("linear_native_id_at", in_f) {
            return;
        }
        if !self.bindings_fit(
            "linear_native_id_at",
            expert_gemv_needs(rows, in_f, out_f, ExpertSlots::One { slot }),
            [ids, x, y],
        ) {
            return;
        }
        self.label_gemv("gemv_id_streamed", rows, in_f, out_f);
        let (name, spv) =
            crate::kernels::native_id_build_spv(dtype).expect("native id streamed spv");
        let k = self.be.kernel_params(name, spv, 4, 28, self.wg64_params());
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

    /// `-DSTREAMED` twin of [`Self::linear_native_id_multi`] (see
    /// `crate::kernels::native_idm_build_spv`). Same BYTE-stride-on-the-pointer convention
    /// as [`Self::linear_native_id_at`]. Routes `rows >= 1` through the subgroup build when
    /// `native_id_sg_choice` selects it (Q6_K/Q5_K/IQ3_S projection band).
    /// [`Self::linear_native_id_multi`] forks here when its weight buffer is arena-allocated
    /// (`w.device_addr()`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
        if !self.native_k_fits("linear_native_id_multi_at", in_f) {
            return;
        }
        if !self.bindings_fit(
            "linear_native_id_multi_at",
            expert_gemv_needs(rows, in_f, out_f, ExpertSlots::All { n_used, x_per_slot }),
            [ids, x, y],
        ) {
            return;
        }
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
        if crate::kernels::moe_f16_coopvec_ok(
            self.be.caps(),
            self.tuning(),
            dtype,
            in_f,
            out_f,
            arena_addr,
            stride_bytes,
        ) {
            let (name, spv) = crate::kernels::native_idm_f16_coopvec_spv();
            self.label_gemv(name, rows, in_f, out_f);
            let k = self.be.kernel(name, spv, 4, 32);
            let groups = crate::kernels::idm_f16_coopvec_groups(rows, n_used, out_f);
            if rows > 1 {
                self.work_next(
                    crate::work::Family::Gemv,
                    crate::work::gemm_flops(rows * n_used, in_f, out_f),
                    crate::work::Split::WideGrid,
                );
            }
            self.math(om::f16_operand(infr_core::DType::F16));
            self.dispatch_wide(k, &bufs, 1, &push, groups);
            return;
        }
        if crate::kernels::moe_quant_coopvec_ok(
            self.be.caps(),
            self.tuning(),
            self.be.coopvec_i8_i32(),
            dtype,
            in_f,
            out_f,
            arena_addr,
            stride_bytes,
        ) && let Some((name, spv)) = crate::kernels::native_idm_quant_coopvec_spv(dtype)
        {
            self.label_gemv(name, rows, in_f, out_f);
            let k = self.be.kernel(name, spv, 4, 32);
            let groups = crate::kernels::idm_quant_coopvec_groups(rows, n_used, out_f);
            if rows > 1 {
                self.work_next(
                    crate::work::Family::Gemv,
                    crate::work::gemm_flops(rows * n_used, in_f, out_f),
                    crate::work::Split::WideGrid,
                );
            }
            self.math(om::int8(crate::recorder::Q8_PLAIN));
            self.dispatch_wide(k, &bufs, 1, &push, groups);
            return;
        }
        if let Some(nr) = native_id_sg_choice(dtype, in_f, out_f, self.tuning())
            && let Some((name, spv)) =
                crate::kernels::native_idm_sg_build_spv(dtype, nr, self.sg16())
        {
            let k = self.be.kernel_params(
                name,
                spv,
                4,
                32,
                crate::spec::KernelParams::single(self.sgp(), nr),
            );
            let groups = (rows * n_used * out_f.div_ceil(nr as usize)) as u32;
            if rows > 1 {
                self.work_next(
                    crate::work::Family::Gemv,
                    crate::work::gemm_flops(rows * n_used, in_f, out_f),
                    crate::work::Split::WideGrid,
                );
            }
            self.math(om::F32_LINEAR);
            self.dispatch_wide(k, &bufs, 1, &push, groups);
            return;
        }
        let (name, spv) =
            crate::kernels::native_idm_build_spv(dtype).expect("native idm streamed spv");
        let k = self.be.kernel_params(name, spv, 4, 32, self.wg64_params());
        if rows > 1 {
            self.work_next(
                crate::work::Family::Gemv,
                crate::work::gemm_flops(rows * n_used, in_f, out_f),
                crate::work::Split::WideGrid,
            );
        }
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
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
        if !self.native_k_fits("linear_native_id_paged", in_f) {
            return;
        }
        let [ids_need, x_need, y_need] =
            expert_gemv_needs(rows, in_f, out_f, ExpertSlots::One { slot });
        if !self.bindings_fit(
            "linear_native_id_paged",
            [ids_need, x_need, y_need, expert_lut_need(lut_base)],
            [ids, x, y, lut],
        ) {
            return;
        }
        self.label_gemv("gemv_id_paged", rows, in_f, out_f);
        let name =
            crate::linear::native_id_paged_kernel_name(dtype).expect("native id paged kernel");
        let spv = crate::kernels::native_id_paged_build_spv(dtype).expect("native id paged spv");
        let k = self.be.kernel_params(name, spv, 5, 32, self.wg64_params());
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
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
        if !self.native_k_fits("linear_native_id_multi_paged", in_f) {
            return;
        }
        let [ids_need, x_need, y_need] =
            expert_gemv_needs(rows, in_f, out_f, ExpertSlots::All { n_used, x_per_slot });
        if !self.bindings_fit(
            "linear_native_id_multi_paged",
            [ids_need, x_need, y_need, expert_lut_need(lut_base)],
            [ids, x, y, lut],
        ) {
            return;
        }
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
        let spv = crate::kernels::native_idm_paged_build_spv(dtype).expect("native idm paged spv");
        let k = self.be.kernel_params(name, spv, 5, 36, self.wg64_params());
        if rows > 1 {
            self.work_next(
                crate::work::Family::Gemv,
                crate::work::gemm_flops(rows * n_used, in_f, out_f),
                crate::work::Split::WideGrid,
            );
        }
        self.math(om::F32_LINEAR);
        self.be
            .note_paged_handoff(crate::telemetry::PagedHandoffEvent::IdmDirect);
        self.dispatch_wide(k, &bufs, 1, &push, (rows * n_used * out_f) as u32);
    }

    /// [`Self::linear_native_id_multi_paged`]'s indirect twin for the opt-in paged-MoE decode
    /// handoff: identical kernel, bindings and push constants, but the workgroup count comes from
    /// a GPU-written `[gx, gy, gz]` triple at `args[args_off..]` (the layer's hit-check writes
    /// the real grid on a full hit and `[0, gy, 1]` on a miss, so a missed layer records no
    /// paged-kernel work and never dereferences a `NOT_RESIDENT` slot). No work-model tag is
    /// attached: an indirect grid is unknown on the host, and [`Self::dispatch_indirect`] refuses
    /// one.
    ///
    /// # Safety
    /// `args` must be a buffer of this backend holding at `args_off` a 4-byte-aligned
    /// `[gx, gy, gz]` triple written by a dispatch recorded in the same recording ahead of this
    /// one (a [`Self::moe_paged_hit`]), whose `gz`/grid dimensions are within the device's
    /// `maxComputeWorkGroupCount`, and the buffer must live until the recording's submissions
    /// complete.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, plus what picks the kernel and the indirect args"
    )]
    pub(crate) unsafe fn linear_native_id_multi_paged_indirect(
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
        args: &dyn Buffer,
        args_off: u64,
    ) {
        if !self.native_k_fits("linear_native_id_multi_paged", in_f) {
            return;
        }
        let [ids_need, x_need, y_need] =
            expert_gemv_needs(rows, in_f, out_f, ExpertSlots::All { n_used, x_per_slot });
        if !self.bindings_fit(
            "linear_native_id_multi_paged",
            [ids_need, x_need, y_need, expert_lut_need(lut_base)],
            [ids, x, y, lut],
        ) {
            return;
        }
        let vk_args = Self::vk_of(args);
        // The indirect command reads three u32 starting at `args_off`: require a 4-byte aligned
        // window inside the buffer's logical extent (the GPU writes it as a `uint[]`).
        if !args_off.is_multiple_of(4)
            || args_off
                .checked_add(12)
                .is_none_or(|end| end > args.len_bytes() as u64)
        {
            self.fail(be(format!(
                "linear_native_id_multi_paged_indirect: indirect args window at {args_off} does \
                 not hold a 12-byte triple inside the {}-byte buffer",
                args.len_bytes()
            )));
            return;
        }
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(n_used as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(lut_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(x_per_slot as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        push[32..36].copy_from_slice(&slot_bytes.to_ne_bytes());
        let bufs = [
            Self::vkb(lut),
            Self::vkb(x),
            Self::vkb(ids),
            Self::vkb(lut),
            Self::vkb(y),
        ];
        let name =
            crate::linear::native_idm_paged_kernel_name(dtype).expect("native idm paged kernel");
        let spv = crate::kernels::native_idm_paged_build_spv(dtype).expect("native idm paged spv");
        let k = self.be.kernel_params(name, spv, 5, 36, self.wg64_params());
        self.math(om::F32_LINEAR);
        self.be
            .note_paged_handoff(crate::telemetry::PagedHandoffEvent::IdmIndirect);
        // SAFETY: the caller's contract holds `args`'s window at `args_off` written by a
        // `moe_paged_hit` recorded earlier in this recording and the buffer alive through the
        // submissions; the kernel, bindings and push constants match the direct twin above.
        let at = vk_args.sub_offset as u64 + args_off;
        unsafe { self.dispatch_indirect(k, &bufs, 1, &push, vk_args.buffer, at) };
    }
}
