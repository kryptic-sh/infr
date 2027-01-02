//! The `Recorder`'s batched expert GEMMs, resident and paged.

use super::*;

/// How a batched expert GEMM names its per-expert byte stride: the resident wrappers carry the
/// graph's element-space stride, converted with the dtype's GGUF block layout; the whole-layer A/B
/// wrapper passes the registered per-expert byte stride directly.
#[derive(Clone, Copy)]
enum ExpertStride {
    Elements(usize),
    Bytes(u32),
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// ALL experts' mmq GEMMs in ONE dispatch (`gl_WorkGroupID.y` = expert): activation rows are
    /// packed by expert (bucket layout, segment e = offsets\[e\]..+counts\[e\]); the weight bank is
    /// indexed `w_base + e·stride`. Grid x covers the worst-case row tiles (`ceil(rows/BM)` — the
    /// whole chunk landing on one expert); tiles past a segment exit immediately, so the empty
    /// launches cost ~nothing while the dispatch count drops from ~n_expert·stages per layer to
    /// stages. `sact` is Q4_K/Q5_K/Q5_1's min-term row sums (None for Q6_K/Q8_0/Q5_0/Q3_K, which
    /// have no min, AND for Q2_K — also min-carrying, but its 16-elem sub-block is HALF the
    /// activation's 32-elem `sact` granularity, so it self-computes its own 16-wide Σx in-shader
    /// instead of binding this buffer; see `native_gemm_mmq_q2_k.comp`'s doc).
    ///
    /// `rows` is a GRID-SIZING BOUND ONLY (never read by the shader — the kernel derives every
    /// real row range from `counts`/`offsets`): it must be `>=` the largest possible `counts[e]`
    /// over any expert `e`. Pass the CHUNK's TOKEN count (`x.numel()/ne`), not `n_pairs` (=
    /// `tokens·n_used`, the total packed-buffer length) — a top-k router never assigns a token to
    /// the same expert twice, so `counts[e] <= tokens` always (one assignment per token, at most),
    /// an `n_used`×-tighter bound than `n_pairs`. Passing `n_pairs` here is still CORRECT (a valid
    /// superset of row tiles, just with more early-exiting empty ones) but launches `n_used`× the
    /// necessary workgroups — caught during the diffusion-gemma perf campaign: DG's
    /// caller was passing `n_pairs` (n_used=8 → 8× the row-tile grid) alongside qwen3moe's caller,
    /// which had the same bug. Fixed at both call sites, now in `run_bucketed_experts`
    /// (`adapter/lower/moe/batched.rs`).
    ///
    /// `n_used`: NOT read by the shader — used HERE only to pick the row TILE size (BM). The
    /// default kernel tiles M in BM=64 chunks; at small rows-per-expert (Qwen3.6-MoE's 256-expert
    /// pool averages `rows·n_used/n_expert` ≈ 16/expert at pp512) that tile is mostly masked
    /// waste — a full 64-row tile launches, does the full BM×BN×K compute, but only ~16 of the 64
    /// rows are real (the rest are past the expert's segment and their results are discarded at
    /// the store). `rows·n_used/n_expert` (integer division; sum(counts) == rows·n_used == n_pairs
    /// spread evenly is the EXACT mean, not a bound) selects a BM=32 tile
    /// (`native_gemm_mmq_*_xp32`) at or below `moe_mmq.bm32_max_avg_rows` (`0` disables `BM=32`),
    /// halving the tile's rows. The smaller tile's fixed cost per workgroup is spread over less
    /// work. Same K-accumulation order either way — this is tile GRANULARITY only, so results stay
    /// bit-identical to the BM=64 path.
    #[expect(
        clippy::too_many_arguments,
        reason = "bindings, push constants, what picks the kernel and the grid, and the stage label"
    )]
    pub fn matmul_mmq_experts(
        &self,
        dtype: infr_core::DType,
        stage: &'static str,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: Option<&dyn Buffer>,
        w: &dyn Buffer,
        w_base: usize,
        stride: usize,
        counts: &dyn Buffer,
        offsets: &dyn Buffer,
        c: &dyn Buffer,
        rows: usize,
        k: usize,
        n: usize,
        n_expert: usize,
        n_used: usize,
    ) {
        self.matmul_mmq_experts_with(
            dtype, stage, qa, dact, sact, None, w, w_base, stride, counts, offsets, c, rows, k, n,
            n_expert, n_used,
        );
    }

    /// [`Self::matmul_mmq_experts`]'s contiguous-BDA whole-layer twin: `arena_addr` is the 64-bit
    /// base address of a contiguous expert bank and `stride_bytes` its per-expert byte stride, so
    /// the STREAMED expert GEMM reads expert `e` at `arena_addr + e * stride_bytes` with NO LUT or
    /// slot indirection. Used by the paged MoE whole-layer A/B prefill path, whose ring half holds
    /// the layer's banks contiguously. Everything else (bindings, push constants, tile choice,
    /// precision accounting) is [`Self::matmul_mmq_experts_with`]'s.
    #[expect(
        clippy::too_many_arguments,
        reason = "bindings, push constants, what picks the kernel and the grid, and the stage label"
    )]
    pub fn matmul_mmq_experts_at(
        &self,
        dtype: infr_core::DType,
        stage: &'static str,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: Option<&dyn Buffer>,
        arena_addr: u64,
        w_base: usize,
        stride_bytes: u32,
        counts: &dyn Buffer,
        offsets: &dyn Buffer,
        c: &dyn Buffer,
        rows: usize,
        k: usize,
        n: usize,
        n_expert: usize,
        n_used: usize,
    ) {
        if !self.native_k_fits("matmul_mmq_experts", k) {
            return;
        }
        self.matmul_mmq_experts_core(
            dtype,
            stage,
            qa,
            dact,
            sact,
            None,
            arena_addr,
            w_base,
            ExpertStride::Bytes(stride_bytes),
            counts,
            offsets,
            c,
            rows,
            k,
            n,
            n_expert,
            n_used,
        );
    }

    /// [`Self::matmul_mmq_experts`], on activations from the outlier quantizer when `hres` is
    /// given ([`Self::quant_q8_gather_with`] / [`Self::quant_q8_with`]): each block whose scale
    /// carries the split mark adds its remainder times the weight element at its lane. Q4_K and
    /// Q6_K only (`moe_mmq_hi_ok`); the tile is picked as the plain GEMM's is. `None` is the
    /// plain GEMM.
    #[expect(
        clippy::too_many_arguments,
        reason = "bindings, push constants, what picks the kernel and the grid, and the stage label"
    )]
    pub fn matmul_mmq_experts_with(
        &self,
        dtype: infr_core::DType,
        stage: &'static str,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: Option<&dyn Buffer>,
        hres: Option<&dyn Buffer>,
        w: &dyn Buffer,
        w_base: usize,
        stride: usize,
        counts: &dyn Buffer,
        offsets: &dyn Buffer,
        c: &dyn Buffer,
        rows: usize,
        k: usize,
        n: usize,
        n_expert: usize,
        n_used: usize,
    ) {
        if !self.native_k_fits("matmul_mmq_experts", k) {
            return;
        }
        // The stacked expert bank is read from its resident-BDA arena address, never a bound SSBO.
        // `pc.m` is REPURPOSED as the per-expert BYTE stride applied on the pointer
        // (`w_addr += uint64_t(ex) * uint64_t(pc.m)`, see the shaders' STREAMED EXPERT_GRID arm) —
        // [`expert_stride_bytes`] converts the caller's element-space `stride` using the dtype's
        // GGUF block layout. `w_base` passes through unchanged (the small within-bank element
        // offset the shader still adds). The vacated weight-SSBO slot takes a small FILLER (`qa`,
        // same convention as [`Self::matmul_mmq`]) so the binding count/order matches the shader's
        // layout. Push layout matches the shaders' STREAMED PC struct: `m(=stride bytes), n, k,
        // w_base, arena_lo, arena_hi`.
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: matmul_mmq_experts requires a u64 BDA device address");
        self.matmul_mmq_experts_core(
            dtype,
            stage,
            qa,
            dact,
            sact,
            hres,
            arena_addr,
            w_base,
            ExpertStride::Elements(stride),
            counts,
            offsets,
            c,
            rows,
            k,
            n,
            n_expert,
            n_used,
        );
    }

    /// The shared body of [`Self::matmul_mmq_experts_with`] and [`Self::matmul_mmq_experts_at`]:
    /// both select the same STREAMED expert-GEMM kernel and differ only in how the bank's base
    /// address and per-expert byte stride arrive.
    #[expect(
        clippy::too_many_arguments,
        reason = "bindings, push constants, what picks the kernel and the grid, and the stage label"
    )]
    fn matmul_mmq_experts_core(
        &self,
        dtype: infr_core::DType,
        stage: &'static str,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: Option<&dyn Buffer>,
        hres: Option<&dyn Buffer>,
        arena_addr: u64,
        w_base: usize,
        stride: ExpertStride,
        counts: &dyn Buffer,
        offsets: &dyn Buffer,
        c: &dyn Buffer,
        rows: usize,
        k: usize,
        n: usize,
        n_expert: usize,
        n_used: usize,
    ) {
        let (small_tile, wide_bn) =
            moe_mmq_tile_choice(self.tuning(), dtype, rows, k, n, n_expert, n_used);
        let bm: usize = if small_tile { 32 } else { 64 };
        let bn: usize = if wide_bn {
            2 * MOE_EXPERT_BN
        } else {
            MOE_EXPERT_BN
        };
        // Kernel selection from the SINGLE dtype→kernel table shared with the paged twin (see
        // [`moe_mmq_desc`]) — resident suffix + tile picked here, byte-identical to the old inline
        // match. `wide_bn` is only ever set for Q4_K/Q6_K (see its definition above), which are the
        // only dtypes carrying `xp_wide`.
        let desc = moe_mmq_desc(dtype).unwrap_or_else(|| {
            unreachable!(
                "batched MoE expert GEMM (streamed): the MOE_MMQ_DTYPES set only (Q4_0/Q4_1/Q4_K/\
                 Q5_K/Q6_K/Q8_0/Q5_0/Q5_1/Q2_K/Q3_K/Q2_0/IQ4_NL/IQ4_XS/IQ2_S/IQ3_S/MXFP4/NVFP4)"
            )
        });
        let (name, spv) = if hres.is_some() {
            let hi = desc.xp_hi.as_ref().unwrap_or_else(|| {
                unreachable!("matmul_mmq_experts_with: {dtype:?} has no outlier build")
            });
            match (small_tile, wide_bn) {
                (false, false) => hi.xp,
                (true, false) => hi.xp32,
                (false, true) => hi.xp128,
                (true, true) => hi.xp32w,
            }
        } else if wide_bn {
            let (w128, w32w) = desc
                .xp_wide
                .expect("wide_bn is set only for Q4_K/Q6_K, which carry xp_wide");
            if small_tile { w32w } else { w128 }
        } else if small_tile {
            desc.xp32
        } else {
            desc.xp
        };
        // Checked before any label is set, so a refused dispatch leaves none pending.
        let Some(gx) = self.expert_grid_x_or_refuse(name, dtype, rows, bm, n, bn) else {
            return;
        };
        let stride_bytes = match stride {
            ExpertStride::Elements(elements) => {
                let Some(bytes) = self.expert_stride(dtype, elements) else {
                    return;
                };
                bytes
            }
            ExpertStride::Bytes(bytes) => {
                if !bytes.is_multiple_of(4) {
                    self.fail(be(format!(
                        "matmul_mmq_experts_at: per-expert byte stride {bytes} is not a multiple \
                         of 4"
                    )));
                    return;
                }
                bytes
            }
        };
        self.label_next(stage);
        // INFR_PROF_OP_SHAPES: itemize the stage label by tile kernel and shape
        // (`expert_down:native_gemm_mmq_q6k_xp:1536x2560`) — a model mixing down dtypes across
        // layers otherwise lands every layer in one `expert_down` bucket.
        if self.op_shapes {
            self.next_label
                .set(Some(intern_label(format!("{stage}:{name}:{k}x{n}"))));
        }
        let nb = desc.resident_nb + usize::from(hres.is_some());
        let kern = self.be.kernel(name, spv, nb, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&stride_bytes.to_ne_bytes()); // pc.m = per-expert BYTE stride
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let mut bufs = vec![Self::vkb(qa), Self::vkb(dact)];
        if let Some(sa) = sact {
            bufs.push(Self::vkb(sa));
        }
        // The vacated weight-SSBO slot takes a small FILLER (`qa`) — same convention as
        // `matmul_mmq_at`'s dense twin; the arena is read by device address, not this slot.
        bufs.extend_from_slice(&[Self::vkb(qa), Self::vkb(counts), Self::vkb(offsets)]);
        bufs.extend(hres.map(Self::vkb));
        bufs.push(Self::vkb(c));
        self.math(om::int8(if hres.is_some() { Q8_OUTLIER } else { Q8_PLAIN }));
        self.dispatch3(kern, &bufs, 1, &push, gx, n_expert as u32, 1);
    }

    /// Int8 cooperative-matrix (`WMMA`) batched-MoE `EXPERT_GRID` GEMM
    /// (`native_gemm_i8cm_kq.comp -DEXPERT_GRID`) for `Q4_K`, `Q6_K`, `MXFP4`, `Q5_0` and
    /// `Q8_0`: same bucketed expert contract and push layout as
    /// [`Self::matmul_mmq_experts_with`], gated behind `moe.coopmat_experts` (`Q4_K`/`Q6_K`),
    /// `moe.coopmat_mxfp4` (`MXFP4`) or `moe.coopmat_q5_0_q8_0` (`Q5_0`/`Q8_0`) and a verified
    /// int8 coopmat fragment layout (`VulkanBackend::moe_i8cm_ready`).
    #[expect(
        clippy::too_many_arguments,
        reason = "bindings, push constants, what picks the kernel and the grid, and the stage label"
    )]
    pub fn matmul_i8cm_kq_experts(
        &self,
        dtype: infr_core::DType,
        stage: &'static str,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        stride: usize,
        counts: &dyn Buffer,
        offsets: &dyn Buffer,
        c: &dyn Buffer,
        rows: usize,
        k: usize,
        n: usize,
        n_expert: usize,
        n_used: usize,
    ) {
        if !self.native_k_fits("matmul_i8cm_kq_experts", k) {
            return;
        }
        let avg_rows = moe_mmq_avg_rows(rows, n_expert, n_used);
        let small_tile = moe_mmq_small_tile(self.tuning(), avg_rows);
        // The 16-token tile (`_xp16`) is built for the default coopmat builds only; the cm2
        // builds stay on the 32/64 tiles, and the grid must match the build that runs.
        let (name, spv, bm, bn) =
            if crate::kernels::moe_i8cm_kq_coopmat2_ok(self.be.caps(), self.tuning(), dtype) {
                let bm = if small_tile { 32 } else { 64 };
                let (name, spv) = crate::kernels::native_gemm_i8cm_cm2_kq_xp_spv(dtype, small_tile)
                    .unwrap_or_else(|| {
                        panic!(
                            "matmul_i8cm_kq_experts: no cm2 EXPERT_GRID int8 coopmat build for \
                                 {dtype:?}"
                        )
                    });
                (name, spv, bm, MOE_EXPERT_BN)
            } else {
                let bm = if crate::kernels::native_gemm_i8cm_kq_xp16_ok(dtype)
                    && moe_mmq_bm16_ok(self.tuning(), rows, n_expert, n_used)
                {
                    16
                } else if small_tile {
                    32
                } else {
                    64
                };
                let (name, spv) = crate::kernels::native_gemm_i8cm_kq_xp_spv(
                    dtype,
                    bm,
                    self.be.i8cm_build_layout(),
                )
                .unwrap_or_else(|| {
                    panic!(
                        "matmul_i8cm_kq_experts: no EXPERT_GRID int8 coopmat build for {dtype:?}"
                    )
                });
                (name, spv, bm, MOE_EXPERT_BN)
            };
        let Some(gx) = self.expert_grid_x_or_refuse(name, dtype, rows, bm, n, bn) else {
            return;
        };
        let Some(stride_bytes) = self.expert_stride(dtype, stride) else {
            return;
        };
        let arena_addr = w.device_addr().expect(
            "resident-BDA weight: matmul_i8cm_kq_experts requires a u64 BDA device address",
        );
        self.label_next(stage);
        if self.op_shapes {
            self.next_label
                .set(Some(intern_label(format!("{stage}:{name}:{k}x{n}"))));
        }
        let kern = self.be.kernel_sg(name, spv, 6, 24, 32);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&stride_bytes.to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let bufs = [
            Self::vkb(qa),
            Self::vkb(dact),
            Self::vkb(sact),
            Self::vkb(counts),
            Self::vkb(offsets),
            Self::vkb(c),
        ];
        self.math(om::int8(Q8_PLAIN));
        self.dispatch3(kern, &bufs, 1, &push, gx, n_expert as u32, 1);
    }

    /// [`Self::matmul_mmq_experts`]'s paged twin: `arena` is a `GpuPager` arena (uniform slots)
    /// and `lut` a buffer of resident SLOT INDICES; the kernel resolves each bucket's arena
    /// address as `arena_base + uint64_t(lut[lut_base + expert]) * slot_bytes` instead of
    /// `w_base + expert·stride` (the shaders' `-DPAGED` build — slot indirection through
    /// `w_addr`/`arena_word()` at the `wb_rb()` chokepoint, replacing the old u32-element-space
    /// multiply that overflowed past ~102 Scout-sized slots). `lut`/`lut_base` name a run of
    /// `n_expert` slot indices for exactly this layer — the session's write-once LUT tape window
    /// (`MoePagerSession::lut_window`), frozen at
    /// record time so later staging can't mutate what an in-flight segment reads. The caller must
    /// have staged every ROUTED expert of this layer resident (all of them simultaneously —
    /// buckets run in one dispatch) before recording this; buckets with count 0 exit before any
    /// LUT/weight read, so unrouted experts may be absent (their window entries are whatever the
    /// mirror held — never dereferenced). Covers every dtype `paged_mmq_ok` accepts — the FULL
    /// `MOE_MMQ_DTYPES` set, since
    /// `MOE_MMQ_PAGED_DTYPES` now mirrors it (`moe_mmq_drift_test` checks the mirror); `sact` is
    /// `Some` only for the min-carrying dtypes (Q4_K/Q5_K/Q5_1/Q4_1 — the rest are
    /// symmetric-or-self-summed, same `MOE_MMQ_SACT_DTYPES` split the resident twin uses). Tile
    /// selection (BM=64 vs 32) matches the resident twin.
    #[expect(
        clippy::too_many_arguments,
        reason = "bindings, push constants, what picks the kernel and the grid, and the stage label"
    )]
    pub fn matmul_mmq_experts_paged(
        &self,
        dtype: infr_core::DType,
        stage: &'static str,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: Option<&dyn Buffer>,
        arena_addr: u64,
        slot_bytes: u32,
        lut: &dyn Buffer,
        lut_base: usize,
        counts: &dyn Buffer,
        offsets: &dyn Buffer,
        c: &dyn Buffer,
        rows: usize,
        k: usize,
        n: usize,
        n_expert: usize,
        n_used: usize,
    ) {
        if !self.native_k_fits("matmul_mmq_experts_paged", k) {
            return;
        }
        let (small_tile, _) =
            moe_mmq_tile_choice(self.tuning(), dtype, rows, k, n, n_expert, n_used);
        let bm: usize = if small_tile { 32 } else { 64 };
        // Kernel selection from the SAME dtype→kernel table as the resident twin (see
        // [`moe_mmq_desc`]): paged uses the `_xpg`/`_xpg32` variants and one MORE binding than
        // resident (the LUT slot — `nb = resident_nb + 1`). Min-carrying dtypes (Q4_K/Q5_K/Q5_1/
        // Q4_1) thus land at 8 bindings, the rest at 7; byte-identical to the old inline match.
        let desc = moe_mmq_desc(dtype).unwrap_or_else(|| {
            unreachable!(
                "paged batched MoE expert GEMM: the MOE_MMQ_PAGED_DTYPES set only \
                 (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q2_K/Q3_K/Q2_0/Q4_K/Q5_K/Q6_K/IQ4_NL/IQ4_XS/IQ2_S/\
                 IQ3_S/MXFP4/NVFP4)"
            )
        });
        let (name, spv) = if small_tile { desc.xpg32 } else { desc.xpg };
        // Checked before any label is set, so a refused dispatch leaves none pending.
        let Some(gx) = self.expert_grid_x_or_refuse(name, dtype, rows, bm, n, MOE_EXPERT_BN) else {
            return;
        };
        self.label_next(stage);
        let nb = desc.resident_nb + 1;
        let kern = self.be.kernel(name, spv, nb, 28);
        let mut push = [0u8; 28];
        // pc.m unused in the PAGED build (slot bases come from the LUT); pc.w_base carries the
        // layer's LUT window base.
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(lut_base as u32).to_ne_bytes());
        // Arena base address (lo/hi) + per-slot byte stride: the `-DPAGED` mmq shader reads the
        // arena by device address (native_weight_addr.glsl), not through the old WB binding.
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&slot_bytes.to_ne_bytes());
        let mut bufs = vec![Self::vkb(qa), Self::vkb(dact)];
        if let Some(sa) = sact {
            bufs.push(Self::vkb(sa));
        }
        // The old arena WB binding is now unread by the shader (arena is device-address addressed);
        // its descriptor slot takes a harmless filler (`lut` — a valid, small, read-only buffer),
        // keeping the binding count and every subsequent binding number unchanged.
        bufs.extend_from_slice(&[
            Self::vkb(lut),
            Self::vkb(lut),
            Self::vkb(counts),
            Self::vkb(offsets),
            Self::vkb(c),
        ]);
        self.math(om::int8(Q8_PLAIN));
        self.dispatch3(kern, &bufs, 1, &push, gx, n_expert as u32, 1);
    }

    /// Resident batched-MoE fp32 expert GEMM (`native_gemm_kq_fma.comp` `-DEXPERT_GRID`):
    /// reads packed f32 activations `a` (`[n_pairs, k]`) directly with no int8 quantization,
    /// dequantizes each expert's weights in-shader from `w`'s 64-bit BDA address, and clips loads
    /// and stores to each expert's packed segment `[offsets[e], offsets[e] + counts[e])`.
    /// Requires `dtype` in `native_gemm_kq_fma_block`, `k` and `w_base` multiples of that block,
    /// and `n` a multiple of the tile width (64, or 128 for wide Q4_K/Q6_K).
    #[expect(
        clippy::too_many_arguments,
        reason = "bindings, push constants, what picks the kernel and the grid, and the stage label"
    )]
    pub fn matmul_kq_fma_experts(
        &self,
        dtype: infr_core::DType,
        stage: &'static str,
        a: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        stride: usize,
        counts: &dyn Buffer,
        offsets: &dyn Buffer,
        c: &dyn Buffer,
        rows: usize,
        k: usize,
        n: usize,
        n_expert: usize,
        n_used: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: matmul_kq_fma_experts requires a u64 BDA device address");
        self.matmul_kq_fma_experts_core(
            dtype,
            stage,
            a,
            arena_addr,
            w_base,
            ExpertStride::Elements(stride),
            counts,
            offsets,
            c,
            rows,
            k,
            n,
            n_expert,
            n_used,
        );
    }

    /// Contiguous-BDA whole-layer twin of [`Self::matmul_kq_fma_experts`]: `arena_addr` is the
    /// 64-bit base address of a contiguous expert bank and `stride_bytes` its per-expert byte
    /// stride. Used by the paged MoE whole-layer A/B prefill path under float expert tiles.
    #[expect(
        clippy::too_many_arguments,
        reason = "bindings, push constants, what picks the kernel and the grid, and the stage label"
    )]
    pub fn matmul_kq_fma_experts_at(
        &self,
        dtype: infr_core::DType,
        stage: &'static str,
        a: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        stride_bytes: u32,
        counts: &dyn Buffer,
        offsets: &dyn Buffer,
        c: &dyn Buffer,
        rows: usize,
        k: usize,
        n: usize,
        n_expert: usize,
        n_used: usize,
    ) {
        self.matmul_kq_fma_experts_core(
            dtype,
            stage,
            a,
            arena_addr,
            w_base,
            ExpertStride::Bytes(stride_bytes),
            counts,
            offsets,
            c,
            rows,
            k,
            n,
            n_expert,
            n_used,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "bindings, push constants, what picks the kernel and the grid, and the stage label"
    )]
    fn matmul_kq_fma_experts_core(
        &self,
        dtype: infr_core::DType,
        stage: &'static str,
        a: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        stride: ExpertStride,
        counts: &dyn Buffer,
        offsets: &dyn Buffer,
        c: &dyn Buffer,
        rows: usize,
        k: usize,
        n: usize,
        n_expert: usize,
        n_used: usize,
    ) {
        if !self.native_k_fits("matmul_kq_fma_experts", k) {
            return;
        }
        let Some(block) = crate::kernels::native_gemm_kq_fma_block(dtype) else {
            self.fail(be(format!(
                "matmul_kq_fma_experts: {dtype:?} has no native_gemm_kq_fma expert build"
            )));
            return;
        };
        if !k.is_multiple_of(block) || !w_base.is_multiple_of(block) {
            self.fail(be(format!(
                "matmul_kq_fma_experts: {dtype:?} requires k ({k}) and w_base ({w_base}) to be \
                 multiples of {block}"
            )));
            return;
        }
        let (small_tile, mut wide_bn) =
            moe_mmq_tile_choice(self.tuning(), dtype, rows, k, n, n_expert, n_used);
        let bm = if small_tile {
            crate::kernels::KQ_FMA_EXPERT_BM_SMALL
        } else {
            crate::kernels::KQ_FMA_EXPERT_BM
        };
        let shared_limit = self.be.caps().max_shared_memory_bytes;
        if wide_bn && crate::kernels::native_gemm_kq_fma_expert_shared_bytes(bm, 128) > shared_limit
        {
            wide_bn = false;
        }
        let bn = if wide_bn { 128 } else { 64 };
        if crate::kernels::native_gemm_kq_fma_expert_shared_bytes(bm, bn) > shared_limit {
            self.fail(be(format!(
                "matmul_kq_fma_experts: tile {bm}x{bn} exceeds device shared memory limit \
                 {shared_limit}"
            )));
            return;
        }
        let (name, spv) = crate::kernels::native_gemm_kq_fma_expert_spv(dtype, bm, bn, false)
            .expect("matmul_kq_fma_experts: dtype/tile gated by native_gemm_kq_fma_block");
        let Some(gx) = self.expert_grid_x_or_refuse(name, dtype, rows, bm, n, bn) else {
            return;
        };
        let stride_bytes = match stride {
            ExpertStride::Elements(elements) => {
                let Some(bytes) = self.expert_stride(dtype, elements) else {
                    return;
                };
                bytes
            }
            ExpertStride::Bytes(bytes) => {
                if !bytes.is_multiple_of(4) {
                    self.fail(be(format!(
                        "matmul_kq_fma_experts_at: per-expert byte stride {bytes} is not a \
                         multiple of 4"
                    )));
                    return;
                }
                bytes
            }
        };
        self.label_next(stage);
        if self.op_shapes {
            self.next_label
                .set(Some(intern_label(format!("{stage}:{name}:{k}x{n}"))));
        }
        let kern = self.be.kernel(name, spv, 4, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&stride_bytes.to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let bufs = [
            Self::vkb(a),
            Self::vkb(counts),
            Self::vkb(offsets),
            Self::vkb(c),
        ];
        self.math(om::F32_LINEAR);
        self.dispatch3(kern, &bufs, 1, &push, gx, n_expert as u32, 1);
    }

    /// Paged twin of [`Self::matmul_kq_fma_experts`] (`-DEXPERT_GRID -DPAGED`): resolves each
    /// routed expert's arena slot through `lut[lut_base + expert] * slot_bytes` after the empty
    /// bucket early-exit, reading packed f32 activations `a` directly with no int8 quantization.
    #[expect(
        clippy::too_many_arguments,
        reason = "bindings, push constants, what picks the kernel and the grid, and the stage label"
    )]
    pub fn matmul_kq_fma_experts_paged(
        &self,
        dtype: infr_core::DType,
        stage: &'static str,
        a: &dyn Buffer,
        arena_addr: u64,
        slot_bytes: u32,
        lut: &dyn Buffer,
        lut_base: usize,
        counts: &dyn Buffer,
        offsets: &dyn Buffer,
        c: &dyn Buffer,
        rows: usize,
        k: usize,
        n: usize,
        n_expert: usize,
        n_used: usize,
    ) {
        if !self.native_k_fits("matmul_kq_fma_experts_paged", k) {
            return;
        }
        let Some(block) = crate::kernels::native_gemm_kq_fma_block(dtype) else {
            self.fail(be(format!(
                "matmul_kq_fma_experts_paged: {dtype:?} has no native_gemm_kq_fma expert build"
            )));
            return;
        };
        if !k.is_multiple_of(block) {
            self.fail(be(format!(
                "matmul_kq_fma_experts_paged: {dtype:?} requires k ({k}) to be a multiple of \
                 {block}"
            )));
            return;
        }
        let (small_tile, _) =
            moe_mmq_tile_choice(self.tuning(), dtype, rows, k, n, n_expert, n_used);
        let bm = if small_tile {
            crate::kernels::KQ_FMA_EXPERT_BM_SMALL
        } else {
            crate::kernels::KQ_FMA_EXPERT_BM
        };
        let shared_limit = self.be.caps().max_shared_memory_bytes;
        if crate::kernels::native_gemm_kq_fma_expert_shared_bytes(bm, MOE_EXPERT_BN) > shared_limit
        {
            self.fail(be(format!(
                "matmul_kq_fma_experts_paged: tile {bm}x{MOE_EXPERT_BN} exceeds device shared \
                 memory limit {shared_limit}"
            )));
            return;
        }
        let (name, spv) =
            crate::kernels::native_gemm_kq_fma_expert_spv(dtype, bm, MOE_EXPERT_BN, true).expect(
                "matmul_kq_fma_experts_paged: dtype/tile gated by native_gemm_kq_fma_block",
            );
        let Some(gx) = self.expert_grid_x_or_refuse(name, dtype, rows, bm, n, MOE_EXPERT_BN) else {
            return;
        };
        self.label_next(stage);
        if self.op_shapes {
            self.next_label
                .set(Some(intern_label(format!("{stage}:{name}:{k}x{n}"))));
        }
        let kern = self.be.kernel(name, spv, 5, 28);
        let mut push = [0u8; 28];
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(lut_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&slot_bytes.to_ne_bytes());
        let bufs = [
            Self::vkb(a),
            Self::vkb(lut),
            Self::vkb(counts),
            Self::vkb(offsets),
            Self::vkb(c),
        ];
        self.math(om::F32_LINEAR);
        self.dispatch3(kern, &bufs, 1, &push, gx, n_expert as u32, 1);
    }
}
