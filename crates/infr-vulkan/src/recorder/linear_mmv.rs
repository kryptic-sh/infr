//! The `Recorder`'s mmv GEMVs: the `linear_mmv*` entry points, their residual-add and
//! id-indexed forms included.

use super::*;

/// The activation codes a row-tile dispatch reads beside the first codes and their scale.
#[derive(Clone, Copy)]
pub enum RowTileCodes<'a> {
    /// One code per activation (`quant_q8`), with its block sums.
    One { sact: &'a dyn Buffer },
    /// Two (`quant_q8_lo`): the second codes.
    Two { qlo: &'a dyn Buffer },
}

/// What a multi-row int8 GEMV dispatch must reproduce bit for bit, which decides the subgroup
/// width of its builds past [`MMV_MROW_ROWS`] rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MrowTie {
    /// One-row decode: every speculative verify batch (`Graph::mtp_verify`), whose rows are scored
    /// against decode's, and every caller that has not said otherwise. It takes `device.sg_pref`,
    /// as decode does.
    Decode,
    /// Nothing: an ordinary batch. It takes `mmv_mrow.m16_width`.
    Free,
}

impl MrowTie {
    /// The tie of a forward of a graph whose [`infr_core::graph::Graph::mtp_verify`] is this.
    pub(crate) fn of(mtp_verify: bool) -> Self {
        if mtp_verify { Self::Decode } else { Self::Free }
    }

    /// The width a `rows`-row dispatch is pinned to, of `device.sg_pref` and
    /// `mmv_mrow.m16_width`.
    fn width(self, rows: usize, sg_pref: u32, m16_width: u32) -> u32 {
        if self == Self::Free && rows > MMV_MROW_ROWS {
            m16_width
        } else {
            sg_pref
        }
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// `-DSTREAMED` twin of [`Self::linear_mmv`] (slice A2 build-variant: see
    /// `crate::kernels::native_mmv_spv`). Same arena-by-address convention as
    /// [`Self::linear_native_at`] — binding 0 (the resident build's weight SSBO) takes a
    /// small FILLER (`qa`) since the arena is never bound as a descriptor. The adapter's
    /// `quant_linear` dispatches it (the opt-in m=1 int8 decode GEMV) for resident and streamed
    /// weights alike.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
        if !self.native_k_fits("linear_mmv_at", in_f) {
            return;
        }
        self.label_gemv("mmv_streamed", 1, in_f, out_f);
        let (name, spv) =
            crate::kernels::native_mmv_spv(dtype, false).expect("native mmv streamed spv");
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
    /// `crate::kernels::native_mmv_mrow_variant_spv`). Mirrors the resident dispatcher's
    /// o4/m4/m16 routing EXACTLY (same env escapes) so a parity test comparing the two at the same
    /// shape lands on the same layout variant. `residual`: fused `y = residual + x·Wᵀ` at any row
    /// count (`1..=MMV_MROW_M16_ROWS`, one residual row per output row through the `-DUSE_RES`
    /// build); the residual adds after the row's reduced sum. Binding count grows 5→6 when
    /// `Some`, with the arena address still riding the FILLER'd binding 0 and the residual
    /// inserted right before the trailing `y` write.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
        let tie = MrowTie::Decode;
        self.linear_mmv_mrow_rows_at(
            dtype, arena_addr, w_base, qa, dact, sact, residual, y, 0, rows, in_f, out_f, tie,
        );
    }

    /// The row-tile build of a format that has one, one dispatch over all `m` rows, on the codes
    /// `codes` names (`kernels::native_mmv_mrow_row_tiles_spv` for one, `_lo_spv` for two).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub(crate) fn linear_mmv_mrow_row_tiles_at(
        &self,
        dtype: infr_core::DType,
        codes: RowTileCodes<'_>,
        arena_addr: u64,
        w_base: usize,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        y: &dyn Buffer,
        m: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let (build, third) = match codes {
            RowTileCodes::One { sact } => {
                (crate::kernels::native_mmv_mrow_row_tiles_spv(dtype), sact)
            }
            RowTileCodes::Two { qlo } => {
                (crate::kernels::native_mmv_mrow_row_tiles_lo_spv(dtype), qlo)
            }
        };
        let (name, spv) =
            build.expect("linear_mmv_mrow_row_tiles_at: dtype gated by its row-tile build");
        if !self.native_k_fits("linear_mmv_mrow_row_tiles_at", in_f) {
            return;
        }
        self.label_gemv("mmvr_row_tiles", m, in_f, out_f);
        self.be.note_linear_tier(crate::LinearTierEvent::MrowInt8);
        // A row-tile build serves batches past the bands at `sg_pref`, whatever the graph:
        // `mmv_mrow.m16_width` is for the builds of nine to sixteen rows.
        let k = self.be.kernel_params(name, spv, 5, 24, self.wg64_params());
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let bufs = [
            Self::vkb(qa),
            Self::vkb(qa),
            Self::vkb(dact),
            Self::vkb(third),
            Self::vkb(y),
        ];
        match codes {
            RowTileCodes::One { .. } => self.math_in(om::int8(Q8_PLAIN), |reading| {
                mmv_mrow_declared(reading, dtype, 2)
            }),
            RowTileCodes::Two { .. } => self.math(om::int8(Q8_TWO_CODE)),
        }
        let groups = m.div_ceil(MMV_MROW_M16_ROWS) * out_f.div_ceil(2);
        self.dispatch_wide(k, &bufs, 1, &push, groups as u32);
    }

    /// [`Self::linear_mmv_mrow_at`] over `m` quantized rows, for a batch longer than the m16 band's
    /// rows (`MROW_BANDS`). A format with a row-tile build
    /// (`kernels::native_mmv_mrow_row_tiles_spv`) takes one dispatch at `device.sg_pref`, whatever
    /// the tie, each row summed as the 16-row build sums it at that width. The others go in chunks
    /// of `chunk` rows (the last one the remainder): each chunk's result is the one a call on just
    /// its rows gives at the same tie.
    ///
    /// The chunks write disjoint row ranges of `y` and read disjoint ranges of `qa`, `dact` and
    /// `sact`, so all but the first run as members of a disjoint batch ([`Self::suppress_sync`]):
    /// a member gets a barrier only where it meets work older than the batch, never for another
    /// member, and the next unsuppressed dispatch fences the batch.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel and the grid"
    )]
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
        let tie = MrowTie::Decode;
        self.linear_mmv_mrow_chunks_at(
            dtype, arena_addr, w_base, qa, dact, sact, y, m, chunk, in_f, out_f, tie,
        );
    }

    /// [`Self::linear_mmv_mrow_chunked_at`] with what the chunks' rows must reproduce (`tie`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel and the grid"
    )]
    pub(crate) fn linear_mmv_mrow_chunks_at(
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
        tie: MrowTie,
    ) {
        debug_assert!(
            !self.suppress.get(),
            "the chunks' first dispatch must run unsuppressed to order after its producers, and \
             turning suppression off afterwards would end a caller's batch early"
        );
        if crate::kernels::native_mmv_mrow_row_tiles_spv(dtype).is_some() {
            self.linear_mmv_mrow_row_tiles_at(
                dtype,
                RowTileCodes::One { sact },
                arena_addr,
                w_base,
                qa,
                dact,
                y,
                m,
                in_f,
                out_f,
            );
            return;
        }
        for (i, (row0, rows)) in row_chunks(m, chunk).enumerate() {
            if i == 1 {
                self.suppress_sync(true);
            }
            self.linear_mmv_mrow_rows_at(
                dtype, arena_addr, w_base, qa, dact, sact, None, y, row0, rows, in_f, out_f, tie,
            );
        }
        self.suppress_sync(false);
    }

    /// [`Self::linear_mmv_mrow_at`] over `rows` rows starting at row `row0` of the quantized
    /// activations and of `y`, with what the rows must reproduce (`tie`): one chunk of
    /// [`Self::linear_mmv_mrow_chunks_at`], or a whole forward's rows. The kernel indexes both
    /// from their bound offsets.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub(crate) fn linear_mmv_mrow_rows_at(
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
        tie: MrowTie,
    ) {
        assert_mrow_rows("linear_mmv_mrow_at", rows, 1, MMV_MROW_M16_ROWS);
        debug_assert!(
            row0 == 0 || residual.is_none(),
            "a row range with a fused residual is not offset"
        );
        if !self.native_k_fits("linear_mmv_mrow_at", in_f) {
            return;
        }
        self.label_gemv("mmvr_streamed", rows, in_f, out_f);
        if rows > 1 {
            self.be.note_linear_tier(crate::LinearTierEvent::MrowInt8);
        }
        let res = residual.is_some();
        // Callers gate on this same lookup (`mmv_mrow_variant`), so a miss is a caller bug.
        let (name, spv, outs) =
            mmv_mrow_variant(dtype, rows, in_f, res, MmvO4::of(self.be.tuning())).unwrap_or_else(
                || {
                    panic!(
                        "linear_mmv_mrow_at: no int8 mrow build for {dtype:?} rows={rows} \
                     in_f={in_f} residual={res} under the mmv_mrow knobs"
                    )
                },
            );
        let groups = (out_f as u32).div_ceil(outs);
        let nbind = if res { 6 } else { 5 };
        // Decode and every verify batch pin `sg_pref`: a verify batch's rows are scored against
        // one-row decode's at the same positions, so both must compile at one subgroup width and
        // execute the same reduction tree (bit-identical row for row), its builds past eight rows
        // and its fused-residual ones too. An ordinary batch has nothing to match, and its builds
        // past eight rows, full chunks included, take `mmv_mrow.m16_width`.
        let sg = tie.width(rows, self.sgp(), self.tuning().mmv_mrow_m16_width);
        let params = crate::spec::KernelParams::multi(sg, self.capped_warps(sg, 64));
        let k = self.be.kernel_params(name, spv, nbind, 24, params);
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

    /// 1-warp (32-lane) int8 dp4a `Q2_0` / `PQ2_0` / `Q1_0` / `PQ1_0` / `TQ1_0` / `PTQ1_0` decode
    /// GEMV (`native_mmv_q2_warp.comp`): `y = x·Wᵀ`, or `y = residual + x·Wᵀ` with `residual`.
    /// Uses `mmv_mw.q2_warp` (`nr2`, `k16_nr1`, or `k16_nr2`). Requires `in_f` and `w_base`
    /// aligned to the format's block size (`64` for `Q2_0` and `PQ1_0`, `128` for `PQ2_0`, `Q1_0`,
    /// and `PTQ1_0`, `256` for `TQ1_0`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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

    /// [`Self::linear_mmv_q2_warp_at`] at an explicit [`crate::kernels::Q2WarpMode`].
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
        mode: crate::kernels::Q2WarpMode,
    ) {
        let _ = mode
            .outputs_per_wg()
            .expect("linear_mmv_q2_warp_mode_at: Q2WarpMode::Off cannot be dispatched");
        let (name, spv) = crate::kernels::native_mmv_q2_warp_spv(dtype, mode, residual.is_some())
            .expect("linear_mmv_q2_warp_mode_at: (dtype, mode) gated by native_mmv_q2_warp_spv");
        let align = match dtype {
            infr_core::DType::Tq1_0 => 256,
            infr_core::DType::Pq2_0 | infr_core::DType::Q1_0 | infr_core::DType::Ptq1_0 => 128,
            _ => 64,
        };
        if !self.block_align_fits(name, in_f, w_base, align) {
            return;
        }
        self.label_gemv(name, 1, in_f, out_f);
        // Pin `sg_pref` via `params.glsl` so decode and its multi-row MTP-verify twin always
        // compile at the same subgroup width and execute the exact same reduction tree
        // (bit-identical row for row). Under `-DK16`, each 16-lane cluster owns `NR` outputs so a
        // 64-lane wave handles 4 clusters (`2x` the 32-lane workgroup's outputs).
        let params = self.wg32_params();
        let n_cl = ((params.sg * params.warps) / 16) as usize;
        let outs = match mode {
            crate::kernels::Q2WarpMode::K16Nr1 => n_cl,
            crate::kernels::Q2WarpMode::K16Nr2 => n_cl * 2,
            crate::kernels::Q2WarpMode::Nr2 => 2,
            crate::kernels::Q2WarpMode::Off => unreachable!(),
        };
        let kern = self.be.kernel_params(name, spv, 4, 20, params);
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
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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

    /// [`Self::linear_mmv_q2_warp_mrow_at`] at an explicit [`crate::kernels::Q2WarpMode`].
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
        mode: crate::kernels::Q2WarpMode,
    ) {
        let _ = mode
            .outputs_per_wg()
            .expect("linear_mmv_q2_warp_mrow_mode_at: Q2WarpMode::Off cannot be dispatched");
        let (name, spv) = crate::kernels::native_mmv_q2_warp_mrow_spv(dtype, mode).expect(
            "linear_mmv_q2_warp_mrow_mode_at: (dtype, mode) gated by native_mmv_q2_warp_mrow_spv",
        );
        let align = match dtype {
            infr_core::DType::Tq1_0 => 256,
            infr_core::DType::Pq2_0 | infr_core::DType::Q1_0 | infr_core::DType::Ptq1_0 => 128,
            _ => 64,
        };
        if !self.block_align_fits(name, in_f, w_base, align) {
            return;
        }
        self.label_gemv(name, rows, in_f, out_f);
        if rows > 1 {
            self.be.note_linear_tier(crate::LinearTierEvent::MrowInt8);
        }
        // Match `linear_mmv_q2_warp_mode_at`'s subgroup params so verify and decode always share
        // the same subgroup width and reduction tree.
        let params = self.wg32_params();
        let n_cl = ((params.sg * params.warps) / 16) as usize;
        let outs = match mode {
            crate::kernels::Q2WarpMode::K16Nr1 => n_cl,
            crate::kernels::Q2WarpMode::K16Nr2 => n_cl * 2,
            crate::kernels::Q2WarpMode::Nr2 => 2,
            crate::kernels::Q2WarpMode::Off => unreachable!(),
        };
        let kern = self.be.kernel_params(name, spv, 3, 24, params);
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

    /// [`Self::linear_mmv_mw`] with the weight given as its arena address and element base rather
    /// than as a buffer. `residual`: fused `y = residual + x·Wᵀ`, through the `_res` builds.
    ///
    /// Returns [`infr_core::Error::Backend`] if `in_f` is not a nonzero multiple of 32 or no
    /// SPIR-V build exists for `(dtype, residual.is_some(), warps, self.sg16())`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
        check_native_k("linear_mmv_mw_at", in_f)?;
        let res = residual.is_some();
        let (name, spv) = crate::kernels::native_mmv_mw_spv(dtype, res, warps, self.sg16())
            .ok_or_else(|| {
                be(format!(
                    "no native_mmv_mw SPIR-V for dtype={dtype:?} res={res} warps={warps} sg16={}",
                    self.sg16()
                ))
            })?;
        self.label_gemv("mmv_mw_streamed", 1, in_f, out_f);
        let nbind = if res { 6 } else { 5 };
        let sg = self.sgp();
        let effective_warps = self.capped_warps(sg, sg * warps);
        let k = self.be.kernel_params(
            name,
            spv,
            nbind,
            24,
            crate::spec::KernelParams::multi(sg, effective_warps),
        );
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
        self.dispatch_wide(k, &bufs, 1, &push, (out_f as u32).div_ceil(effective_warps));
        Ok(())
    }

    /// Multi-row int8 dp4a GEMV (`1 <= rows <= MMV_MROW_M16_ROWS`):
    /// [`Self::linear_native_mrow`]'s shape with
    /// `native_mmv.comp`'s integer-dot math — the weight sub-block is unpacked once into packed
    /// int8 words and dp4a'd against every row's pre-quantized activation block (`qa`/`dact`/
    /// `sact` from [`Self::quant_q8`] over `rows` rows). NUM_ROWS=2 outputs per workgroup
    /// (grid = ceil(out_f/2)). Caller gates on `crate::kernels::native_mmv_mrow_kernel_name`.
    ///
    /// `rows == 1` is not a special case: it is THE m=1 decode kernel now (see
    /// `native_mmv_mrow.comp`'s header). A row's math depends only on its own `qa`/`dact`/`sact`
    /// slice and, with `mmv_mrow.m1_decode` off, is bit-identical whatever `rows` is — same threads,
    /// same sub-block striding, same accumulation order, same subgroupAdd width (`device.sg_pref`,
    /// which every dispatch through this method takes) — which is exactly the guarantee
    /// `mmv_row1_bit_identical` proves and MTP token-identity needs. With it on, one row of Q4_K or
    /// Q6_K takes a build of its own, and equal bits are up to the driver. An ordinary batch, which
    /// the adapter records with `MrowTie::Free`, may run its builds past eight rows at
    /// `mmv_mrow.m16_width`, whose bits differ. `residual`: fused
    /// `y = residual + x·Wᵀ` (the decode Linear+Add fusion and the multi-row prefill/verify
    /// epilogue, one residual row per output row) or `None` for the plain `y = x·Wᵀ` write.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
        // The fused builds are all the narrow `-DMRV` tier.
        assert_mrow_rows("linear_mmv_mrow_fuseq_at", rows, 1, MMV_MROW_M4_ROWS);
        assert_residual_rows("linear_mmv_mrow_fuseq_at", residual.is_some(), rows);
        let res = residual.is_some();
        // Callers gate on this same lookup (`mmv_mrow_fuseq_variant`), so a miss is a caller bug.
        let (name, spv, outs) =
            mmv_mrow_fuseq_variant(dtype, in_f, res, MmvO4::of(self.be.tuning())).unwrap_or_else(
                || {
                    panic!(
                        "linear_mmv_mrow_fuseq: no FUSE_QUANT build for {dtype:?} residual={res}"
                    )
                },
            );
        let nbind: usize = if res { 3 } else { 2 };
        // Pin `sg_pref` via `params.glsl` to match `linear_mmv_mrow_rows_at` at these rows, so
        // decode's builds compile at one subgroup width and use the same reduction tree.
        // `mmv_mrow.m16_width` does not reach here: these builds take at most MMV_MROW_M4_ROWS rows.
        let k = self
            .be
            .kernel_params(name, spv, nbind, 24, self.wg64_params());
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

    /// Int8 dp4a decode GEMV (m=1): `y = x·Wᵀ` with `x` pre-quantized via [`Self::quant_q8`]
    /// (qa/dact/sact). NUM_ROWS=2 — one workgroup per 2 consecutive outputs (`ceil(out_f/2)`
    /// grid), the activation block read once for both. `w_base` = element offset (fused-QKV
    /// slices). Caller gates on `crate::kernels::native_mmv_kernel_name`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
    /// through [`Self::linear_add_mmv`] for a resident weight and through the adapter's fused
    /// `Linear+Add` lowering for a streamed slot.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
        if !self.native_k_fits("linear_add_mmv_at", in_f) {
            return;
        }
        self.label_gemv("mmv_add_streamed", 1, in_f, out_f);
        let (name, spv) =
            crate::kernels::native_mmv_spv(dtype, true).expect("native mmv res streamed spv");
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
    /// Returns [`infr_core::Error::Backend`] if `w` has no BDA device address, `in_f` is not a
    /// nonzero multiple of 32, or no SPIR-V build exists for
    /// `(dtype, residual.is_some(), warps, self.sg16())`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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

    /// Multi-slot id-indexed Q4_K dp4a (mmq) GEMV: like `linear_native_id_multi` but using hardware
    /// int8 dot-product against pre-quantized activations (`qa`/`dact`/`sact` from `quant_q8`, shared
    /// across slots). Q4_K weights only. `y` is [n_used, out_f].
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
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
        let Some(stride_bytes) = self.expert_stride(infr_core::DType::Q4K, stride) else {
            return;
        };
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
    /// `crate::kernels::native_mmv_id_q4k_spv`). Same BYTE-stride-on-the-pointer convention
    /// as [`Self::linear_native_id_at`]; binding 0 takes a small FILLER (`qa`).
    /// [`Self::linear_mmv_id_multi_q4k`] forks here when its weight buffer is arena-allocated
    /// (`w.device_addr()`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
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
        if !self.native_k_fits("linear_mmv_id_multi_q4k_at", in_f) {
            return;
        }
        if !self.bindings_fit(
            "linear_mmv_id_multi_q4k_at",
            expert_mmv_needs(n_used, in_f, out_f),
            [qa, dact, sact, ids, y],
        ) {
            return;
        }
        let k = self.be.kernel(
            "native_mmv_id_q4k",
            crate::kernels::native_mmv_id_q4k_spv(),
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

    /// Multi-slot, multi-row id-indexed int8 `dp4a` GEMV (`native_mmv_id_multi.comp`):
    /// `y[slot_global, o] = x[x_row] · W[ids[slot_global], o]ᵀ` across `rows * n_used` routed
    /// `(token, expert)` pairs against pre-quantized Q8 activations (`qa`/`dact`/`sact` from
    /// [`Self::quant_q8`]). `x_per_slot == false` shares `rows` activation rows across all
    /// `n_used` slots of each token (gate/up); `x_per_slot == true` reads per-slot activations
    /// `[rows * n_used, in_f]` (down). Supports `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`, `IQ4_NL`,
    /// and `MXFP4`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn linear_mmv_id_multi(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        ids: &dyn Buffer,
        n_used: usize,
        stride: usize,
        x_per_slot: bool,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        rows: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_mmv_id_multi requires a u64 BDA device address");
        let Some(stride_bytes) = self.expert_stride(dtype, stride) else {
            return;
        };
        self.linear_mmv_id_multi_at(
            dtype,
            arena_addr,
            stride_bytes,
            qa,
            dact,
            sact,
            ids,
            n_used,
            x_per_slot,
            y,
            in_f,
            out_f,
            rows,
        );
    }

    /// Resident-BDA twin of [`Self::linear_mmv_id_multi`]. `stride_bytes` is the per-expert byte
    /// stride applied on `arena_addr`; binding 0 takes `qa` as an unread filler so `y` stays last.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn linear_mmv_id_multi_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        stride_bytes: u32,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        ids: &dyn Buffer,
        n_used: usize,
        x_per_slot: bool,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        rows: usize,
    ) {
        if !self.native_k_fits("linear_mmv_id_multi_at", in_f) {
            return;
        }
        if !self.bindings_fit(
            "linear_mmv_id_multi_at",
            expert_mmv_multi_needs(rows, n_used, in_f, out_f, x_per_slot),
            [qa, dact, sact, ids, y],
        ) {
            return;
        }
        let (name, spv) = crate::kernels::native_mmv_idm_build_spv(dtype, self.sg16())
            .expect("native mmv idm spv");
        let k = self.be.kernel_params(
            name,
            spv,
            6,
            32,
            crate::spec::KernelParams::single(self.sgp(), 1),
        );
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(n_used as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&stride_bytes.to_ne_bytes());
        push[16..20].copy_from_slice(&(x_per_slot as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let groups = (rows * n_used * out_f.div_ceil(crate::kernels::NATIVE_MMV_IDM_NR)) as u32;
        if rows > 1 {
            self.work_next(
                crate::work::Family::Gemv,
                crate::work::gemm_flops(rows * n_used, in_f, out_f),
                crate::work::Split::WideGrid,
            );
        }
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
            groups,
        );
    }

    /// Paged twin of [`Self::linear_mmv_id_multi_at`]: reads the expert slot from the pager arena
    /// through the frozen LUT tape window at `lut[lut_base + ids[slot_global]]`, using
    /// `native_mmv_id_multi.comp -DPAGED`. `y` stays the last binding so hazard tracking marks
    /// every input (including `lut`) read and `y` write.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn linear_mmv_id_multi_paged(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        slot_bytes: u32,
        lut: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        ids: &dyn Buffer,
        n_used: usize,
        lut_base: usize,
        x_per_slot: bool,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        rows: usize,
    ) {
        if !self.native_k_fits("linear_mmv_id_multi_paged", in_f) {
            return;
        }
        let [qa_need, da_need, sa_need, ids_need, y_need] =
            expert_mmv_multi_needs(rows, n_used, in_f, out_f, x_per_slot);
        if !self.bindings_fit(
            "linear_mmv_id_multi_paged",
            [
                qa_need,
                da_need,
                sa_need,
                ids_need,
                y_need,
                expert_lut_need(lut_base),
            ],
            [qa, dact, sact, ids, y, lut],
        ) {
            return;
        }
        let (name, spv) = crate::kernels::native_mmv_idm_paged_build_spv(dtype, self.sg16())
            .expect("native mmv idm paged spv");
        let k = self.be.kernel_params(
            name,
            spv,
            7,
            36,
            crate::spec::KernelParams::single(self.sgp(), 1),
        );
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
        let groups = (rows * n_used * out_f.div_ceil(crate::kernels::NATIVE_MMV_IDM_NR)) as u32;
        if rows > 1 {
            self.work_next(
                crate::work::Family::Gemv,
                crate::work::gemm_flops(rows * n_used, in_f, out_f),
                crate::work::Split::WideGrid,
            );
        }
        self.math(om::int8(Q8_PLAIN));
        self.be
            .note_paged_handoff(crate::telemetry::PagedHandoffEvent::IdmDirect);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(lut),
                Self::vkb(qa),
                Self::vkb(dact),
                Self::vkb(sact),
                Self::vkb(ids),
                Self::vkb(lut),
                Self::vkb(y),
            ],
            1,
            &push,
            groups,
        );
    }

    /// Indirect twin of [`Self::linear_mmv_id_multi_paged`] for the opt-in paged-MoE decode
    /// handoff: identical kernel, bindings and push constants, reading the workgroup count from
    /// the GPU-written `[gx, gy, gz]` triple at `args[args_off..]`.
    ///
    /// # Safety
    /// `args` must be a buffer of this backend holding at `args_off` a 4-byte-aligned
    /// `[gx, gy, gz]` triple written by a dispatch recorded in the same recording ahead of this
    /// one (a [`Self::moe_paged_hit`]), whose `gz`/grid dimensions are within the device's
    /// `maxComputeWorkGroupCount`, and the buffer must live until the recording's submissions
    /// complete.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, plus the indirect args buffer and offset"
    )]
    pub(crate) unsafe fn linear_mmv_id_multi_paged_indirect(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        slot_bytes: u32,
        lut: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        ids: &dyn Buffer,
        n_used: usize,
        lut_base: usize,
        x_per_slot: bool,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        rows: usize,
        args: &dyn Buffer,
        args_off: u64,
    ) {
        if !self.native_k_fits("linear_mmv_id_multi_paged", in_f) {
            return;
        }
        let [qa_need, da_need, sa_need, ids_need, y_need] =
            expert_mmv_multi_needs(rows, n_used, in_f, out_f, x_per_slot);
        if !self.bindings_fit(
            "linear_mmv_id_multi_paged",
            [
                qa_need,
                da_need,
                sa_need,
                ids_need,
                y_need,
                expert_lut_need(lut_base),
            ],
            [qa, dact, sact, ids, y, lut],
        ) {
            return;
        }
        let vk_args = Self::vk_of(args);
        if !args_off.is_multiple_of(4)
            || args_off
                .checked_add(12)
                .is_none_or(|end| end > args.len_bytes() as u64)
        {
            self.fail(be(format!(
                "linear_mmv_id_multi_paged_indirect: indirect args window at {args_off} does not \
                 hold a 12-byte triple inside the {}-byte buffer",
                args.len_bytes()
            )));
            return;
        }
        let (name, spv) = crate::kernels::native_mmv_idm_paged_build_spv(dtype, self.sg16())
            .expect("native mmv idm paged spv");
        let k = self.be.kernel_params(
            name,
            spv,
            7,
            36,
            crate::spec::KernelParams::single(self.sgp(), 1),
        );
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
            Self::vkb(qa),
            Self::vkb(dact),
            Self::vkb(sact),
            Self::vkb(ids),
            Self::vkb(lut),
            Self::vkb(y),
        ];
        self.math(om::int8(Q8_PLAIN));
        self.be
            .note_paged_handoff(crate::telemetry::PagedHandoffEvent::IdmIndirect);
        // SAFETY: the caller's contract holds `args`'s window at `args_off` written by a
        // `moe_paged_hit` recorded earlier in this recording and the buffer alive through the
        // submissions; the kernel, bindings and push constants match the direct twin above.
        let at = vk_args.sub_offset as u64 + args_off;
        unsafe { self.dispatch_indirect(k, &bufs, 1, &push, vk_args.buffer, at) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_untied_dispatch_past_eight_rows_takes_its_own_width() {
        for rows in 1..=MMV_MROW_M16_ROWS {
            let free = if rows > MMV_MROW_ROWS { 8 } else { 16 };
            assert_eq!(MrowTie::of(false).width(rows, 16, 8), free, "{rows} rows");
            assert_eq!(
                MrowTie::of(true).width(rows, 16, 8),
                16,
                "{rows} rows, verify"
            );
        }
    }
}
