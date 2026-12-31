//! The `Recorder`'s elementwise and data-movement ops: copies, gathers, scales, adds, activation
//! gates, the Hadamard rotation, the activation quantizers, and the bandwidth probes.

use super::*;
use infr_core::graph::SwigluClamp;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// E2B per-layer inp_gate: fused f32 GEMV + GELU activation * strided up-read.
    /// `dst[r,o] = gelu(sum_k x[r,k] * w[o,k]) * up[up_off + r*up_stride + o]`.
    /// Scalar MROW=4 kernel computing the same math as a separate Linear(f32) + GatedAct(gelu,
    /// stride). Not claimed bit-identical to that pair: each output is reduced over a
    /// shared-memory tree, in a different order from the f32 GEMV's reduction.
    /// Resident-BDA route: `w.device_addr()` `Some` forks to the `-DSTREAMED` twin (the only
    /// weight build — see [`Self::e2b_gate_at`]'s doc).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn e2b_gate(
        &self,
        w: &dyn Buffer,
        x: &dyn Buffer,
        up: &dyn Buffer,
        up_off: usize,
        up_stride: usize,
        y: &dyn Buffer,
        m: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: e2b_gate requires a u64 BDA device address");
        self.e2b_gate_at(arena_addr, x, up, up_off, up_stride, y, m, in_f, out_f);
    }

    /// Arena-addressed body of [`Self::e2b_gate`] (weight read through a typed 64-bit
    /// buffer_reference — see `shaders/e2b_gate.comp`'s STREAMED doc). Binding 0 (the old
    /// resident build's weight SSBO) takes a harmless FILLER (`x`). Production routes here
    /// through [`Self::e2b_gate`] (the weight's own BDA address); parity tests call it directly
    /// with an explicit arena address.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn e2b_gate_at(
        &self,
        arena_addr: u64,
        x: &dyn Buffer,
        up: &dyn Buffer,
        up_off: usize,
        up_stride: usize,
        y: &dyn Buffer,
        m: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let k = self
            .be
            .kernel("e2b_gate", crate::kernels::e2b_gate_spv(), 4, 28);
        let mut push = [0u8; 28];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(up_off as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(up_stride as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let groups = out_f as u32 * (m as u32).div_ceil(4);
        self.math(om::F32_WEIGHT_LINEAR);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(x), Self::vkb(up), Self::vkb(y)],
            1,
            &push,
            groups,
        );
    }

    /// Probe-only sequential-read kernel (`bw_scan.comp`): every thread streams consecutive vec4
    /// words, so the read is one linear run and the result is this device's read-only bandwidth
    /// ceiling. Nothing in production dispatches it.
    pub fn bw_scan_at(&self, src: &dyn Buffer, dst: &dyn Buffer, n_vec4: usize, groups: usize) {
        let kern = self
            .be
            .kernel("bw_scan", crate::kernels::bw_scan_spv(), 2, 4);
        let mut push = [0u8; 4];
        push[0..4].copy_from_slice(&(n_vec4 as u32).to_ne_bytes());
        self.neutral();
        self.dispatch(
            kern,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            groups as u32,
        );
    }

    /// Probe-only checksum read (`bw_check.comp`): [`Self::bw_scan_at`]'s linear read, folded into
    /// a position-dependent integer checksum per thread, so the placement probe (`uma_probe.rs`)
    /// can check what the device read while it times the read. Nothing in production dispatches
    /// it.
    #[cfg(test)]
    pub(crate) fn bw_check_at(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n_vec4: usize,
        groups: usize,
    ) {
        let kern = self
            .be
            .kernel("bw_check", crate::kernels::bw_check_spv(), 2, 4);
        let mut push = [0u8; 4];
        push[0..4].copy_from_slice(&(n_vec4 as u32).to_ne_bytes());
        self.neutral();
        self.dispatch(
            kern,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            groups as u32,
        );
    }

    /// What [`Self::bw_check_at`] leaves per thread over the first `n_vec4` vec4s of `words` at
    /// `groups` workgroups of 256: the host's side of the probes' checksum comparison.
    #[cfg(test)]
    pub(crate) fn bw_check_expected(words: &[u32], n_vec4: usize, groups: usize) -> Vec<[u32; 4]> {
        let threads = groups * 256;
        let mut out = vec![[0u32; 4]; threads];
        for (i, v) in words[..n_vec4 * 4].as_chunks::<4>().0.iter().enumerate() {
            for (o, w) in out[i % threads].iter_mut().zip(v) {
                *o ^= w.wrapping_add(i as u32);
            }
        }
        out
    }

    /// The last-level cache sweep's read (`bw_check.comp` built with `-DSWEEP`): `passes` reads of
    /// the first `n_vec4` words of `src` in one dispatch (see `crate::llc`).
    pub(crate) fn bw_sweep_at(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n_vec4: usize,
        passes: usize,
        groups: usize,
    ) {
        let kern = self
            .be
            .kernel("bw_sweep", crate::kernels::bw_sweep_spv(), 2, 8);
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(n_vec4 as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(passes as u32).to_ne_bytes());
        self.neutral();
        self.dispatch(
            kern,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            groups as u32,
        );
    }

    /// Gather + dequantize embedding rows (`Op::EmbedGather`): `dst[r,:] = table[ids[r],:] *
    /// scale`. One workgroup per row; per-format decode from native_decode.glsl. Caller gates on
    /// [`embed_gather_supported`](crate::linear::embed_gather_supported). Refuses a table that needs
    /// the 64-bit row fold (see `embed_gather_folds`) but whose row stride is not word-aligned.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn embed_gather(
        &self,
        dtype: infr_core::DType,
        table: &dyn Buffer,
        ids: &dyn Buffer,
        dst: &dyn Buffer,
        rows: usize,
        ne: usize,
        scale: f32,
    ) -> Result<()> {
        let arena_addr = table
            .device_addr()
            .expect("resident-BDA weight: embed_gather requires a u64 BDA embedding table address");
        // A table past the u32 addressing caps (a 256k-vocab frontier model; see
        // `embed_gather_folds`) would wrap the shader's u32 row base or its byte offsets — pass the
        // row byte stride so it folds `ids` into the 64-bit table base instead (issue #77). Every
        // current table fits u32 → `row_bytes = 0` → the shader keeps its original element-offset
        // path, byte-identical (incl. gemma's non-word-aligned quant rows, which the 64-bit fold
        // could not honor). The fold requires a word-aligned row stride; a table that needs the
        // fold without one — or is forced onto it by lowered `INFR_BDA_CHUNK_*` caps — is refused.
        check_embed_row(dtype, ne)?;
        let (block_elems, block_bytes) = infr_gguf::block_layout(dtype);
        let row_stride = (ne / block_elems) * block_bytes;
        let vocab = table.len_bytes() / row_stride.max(1);
        let row_bytes = if embed_gather_folds(vocab, ne, row_stride, self.chunk_caps()) {
            if !row_stride.is_multiple_of(4) {
                return Err(be(format!(
                    "embed_gather: a {dtype:?} table past the u32 addressing caps (vocab={vocab}, \
                     ne={ne}, or caps lowered by INFR_BDA_CHUNK_ELEMS / INFR_BDA_CHUNK_BYTES) has \
                     a non-word-aligned row stride ({row_stride} bytes) — the 64-bit row fold it \
                     needs would misalign the buffer_reference reads; this table is unsupported"
                )));
            }
            row_stride as u32
        } else {
            0 // fits u32: keep the original element-offset gather path
        };
        if row_bytes != 0 && self.be.cfg().debug.bda_chunk {
            tracing::info!(
                "[infr] embed_gather {dtype:?} vocab={vocab} ne={ne} -> 64-bit row-base fold \
                 (row_bytes={row_bytes})"
            );
        }
        self.embed_gather_at(
            dtype, arena_addr, ids, dst, rows, ne, scale, row_bytes, vocab,
        );
        Ok(())
    }

    /// Dequantize and transpose a resident embedding table into DiffusionGemma's f16 `[ne, vocab]`
    /// `sc_embT` weight (`Backend::build_sc_embt`): `dst[e, v] = f16(table[v, e])`. One workgroup
    /// per (64-token tile, 32-element sub-block); the table is read from a `bufferDeviceAddress`
    /// arena (the sole build — see `crate::kernels::embed_transpose_spv`). The cast is
    /// `float16_t(x)`'s round-to-nearest-even, the host `half::f16::from_f32`'s (not
    /// `packHalf2x16`'s: RADV lowers that one to its round-toward-zero pack).
    pub fn embed_transpose(
        &self,
        dtype: infr_core::DType,
        table: &dyn Buffer,
        dst: &dyn Buffer,
        ne: usize,
        vocab: usize,
    ) -> Result<()> {
        let arena_addr = table
            .device_addr()
            .ok_or_else(|| be("embed_transpose: the table has no device address".to_string()))?;
        let (block_elems, block_bytes) = infr_gguf::block_layout(dtype);
        let table_numel = (table.len_bytes() / block_bytes.max(1)) * block_elems;
        infr_core::graph::check_embed_transpose(
            dtype,
            table_numel,
            infr_core::DType::F16,
            dst.len_bytes() / 2,
            ne,
            vocab,
        )
        .map_err(|e| be(format!("embed_transpose: {e}")))?;
        let (name, spv) = crate::kernels::embed_transpose_spv(dtype)
            .ok_or_else(|| be(format!("embed_transpose: no kernel for a {dtype:?} table")))?;
        let k = self.be.kernel(name, spv, 1, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(vocab as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(ne as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        // The destination is f16 (round to nearest even, as `half::f16::from_f32`).
        self.rounds(Rounds::F16);
        // x: one workgroup per 64-token tile; y: the 32-element sub-block within the row.
        self.dispatch3(
            k,
            &[Self::vkb(dst)],
            1,
            &push,
            (vocab as u32).div_ceil(64),
            (ne / 32) as u32,
            1,
        );
        Ok(())
    }

    /// `-DSTREAMED` twin of [`Self::embed_gather`] (slice A5 build-variant: see
    /// `crate::kernels::embed_gather_spv`). The token-embedding table is read from a
    /// resident `bufferDeviceAddress` arena instead of a bound SSBO — binding 0 (the resident
    /// build's weight SSBO) takes a harmless FILLER (`ids`) since the arena is never bound as a
    /// descriptor. `row_bytes` is the mode selector (0 = element-offset gather for a u32-fitting
    /// table; nonzero = 64-bit row-base fold for a table past the u32 addressing caps — see the
    /// `.comp` PC doc).
    /// `n_rows` is the table's row count: an id at or past it gathers a zero row instead of
    /// reading past the arena.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn embed_gather_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        ids: &dyn Buffer,
        dst: &dyn Buffer,
        rows: usize,
        ne: usize,
        scale: f32,
        row_bytes: u32,
        n_rows: usize,
    ) {
        // The dequant shaders gather in whole 32-element sub-blocks (`nsub = ne / 32`), so a
        // ragged tail of `ne % 32` elements is left unwritten (uninitialized embedding rows) and
        // `ne < 32` writes nothing at all — the same silent-zeros class as the GEMV families,
        // guarded the same way (see [`check_native_k`], which also says why release builds check
        // it too). The raw F32 build (`embed_gather_f32`) indexes elementwise and accepts any
        // `ne > 0`.
        if dtype == infr_core::DType::F32 {
            if ne == 0 {
                self.fail(be(
                    "embed_gather_at (F32): table row (ne=0) must be positive".to_string(),
                ));
                return;
            }
        } else if !self.native_k_fits("embed_gather_at (row width ne)", ne) {
            return;
        }
        let (name, spv) = if dtype == infr_core::DType::F32 {
            ("embed_gather_f32", crate::kernels::embed_gather_f32_spv())
        } else {
            crate::kernels::embed_gather_spv(dtype).expect("embed_gather streamed spv")
        };
        let k = self.be.kernel(name, spv, 3, 28);
        let mut push = [0u8; 28];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(ne as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&scale.to_ne_bytes());
        // Arena base BYTE address (lo/hi split — a uvec2 avoids the 8-byte push alignment a
        // uint64_t member forces; see native_weight_addr.glsl), appended before row_bytes.
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&row_bytes.to_ne_bytes());
        // Saturating: a table of 2^32 rows or more is never out of range by this test.
        push[24..28].copy_from_slice(&u32::try_from(n_rows).unwrap_or(u32::MAX).to_ne_bytes());
        self.neutral();
        self.dispatch(
            k,
            &[Self::vkb(ids), Self::vkb(ids), Self::vkb(dst)],
            1,
            &push,
            rows as u32,
        );
    }

    /// I32 lookup-table row gather (`gather_i32.comp`, `Op::GatherI32`):
    /// `dst[r, j] = table[ids[r], j]`, integers copied verbatim. One thread per output element.
    ///
    /// The table is BOUND (not read through the resident-BDA arena like [`Self::embed_gather`]'s):
    /// `ffn_gate_tid2eid` is `n_expert_used * n_vocab` dwords, far inside `maxStorageBufferRange`,
    /// which `Self::vkb` asserts for a resident-BDA sub-tensor anyway.
    pub fn gather_i32(
        &self,
        table: &dyn Buffer,
        ids: &dyn Buffer,
        dst: &dyn Buffer,
        rows: usize,
        ne: usize,
    ) {
        let k = self
            .be
            .kernel("gather_i32", crate::kernels::gather_i32_spv(), 3, 12);
        // The table's LOGICAL row count, not what the bound range holds: the allocator rounds a
        // buffer up, so the shader's own `table.length()` would admit ids into the padding.
        let n_rows = table.len_bytes() / 4 / ne.max(1);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(ne as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&u32::try_from(n_rows).unwrap_or(u32::MAX).to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(table), Self::vkb(ids), Self::vkb(dst)],
            1,
            &push,
            (rows * ne).div_ceil(64) as u32,
        );
    }

    /// Record a buffer→buffer copy of `bytes` from `src[src_offset..]` into `dst[dst_offset..]`.
    /// A range past its buffer, or onto itself, records nothing and fails the recording.
    pub fn copy(
        &self,
        src: &dyn Buffer,
        src_offset: usize,
        dst: &dyn Buffer,
        dst_offset: usize,
        bytes: usize,
    ) {
        // Vulkan rejects a 0-byte `vkCmdCopyBuffer` region (`VUID-VkBufferCopy-size-01988`).
        if bytes == 0 {
            return;
        }
        if let Err(e) = crate::buffer::check_copy_ranges(
            Self::vk_of(src).extent(),
            src_offset,
            Self::vk_of(dst).extent(),
            dst_offset,
            bytes,
        ) {
            self.fail(e);
            return;
        }
        // Transfer chokepoint: previously un-stamped, so copy time silently landed in the
        // preceding label's bucket. Distinct from the `copy_strided` compute kernel.
        self.neutral();
        self.stamp("copy_buffer", &[Self::bound_at(dst)], 1);
        let device = &self.be.shared.device;
        // `cmd_copy_buffer` takes raw handles + explicit byte offsets, not a descriptor — go
        // through `vk_handle`, not `vkb` (whose sub-range `DescriptorBufferInfo` doesn't apply
        // here). A resident-BDA sub-tensor's logical byte 0 sits at `sub_offset` within its shared
        // arena block, so that offset joins the caller's — for every ordinary buffer it is 0 and
        // this is the plain copy it always was.
        let src_h = Self::vk_handle(src);
        let dst_h = Self::vk_handle(dst);
        let src_sub = Self::vk_of(src).sub_offset;
        let dst_sub = Self::vk_of(dst).sub_offset;
        self.sync(
            &[hazard::Span::transfer(Self::vk_of(src), src_offset, bytes)],
            &[hazard::Span::transfer(Self::vk_of(dst), dst_offset, bytes)],
            true,
        );
        self.dirty_transfer.set(true);
        // SAFETY: `self.cmd` is this recorder's open command buffer on `device`; `bytes > 0` and
        // `check_copy_ranges` verified both ranges lie within their buffers (adding `sub_offset`
        // keeps each inside its underlying `vk::Buffer`). The caller holds `src` and `dst` alive
        // until the GPU finishes with this recording (or its last replay).
        unsafe {
            device.cmd_copy_buffer(
                self.cmd.get(),
                src_h,
                dst_h,
                &[vk::BufferCopy {
                    src_offset: (src_offset + src_sub) as u64,
                    dst_offset: (dst_offset + dst_sub) as u64,
                    size: bytes as u64,
                }],
            );
        }
    }

    /// Fused SwiGLU over a combined `gu` `[rows, 2*nff]` → `y` `[rows, nff]`. `clamp` is the
    /// per-layer SwiGLU limit (`Op::GatedActFused::swiglu_clamp`, pre- or post-SiLU); `None` for
    /// every other arch.
    pub fn silu_mul_fused(
        &self,
        gu: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        nff: usize,
        clamp: Option<SwigluClamp>,
    ) {
        let (name, spv) = match clamp {
            Some(SwigluClamp::PostAct(_)) => (
                "silu_mul_fused_post_clamp",
                crate::kernels::silu_mul_fused_post_clamp_spv(),
            ),
            None | Some(SwigluClamp::PreAct(_)) => {
                ("silu_mul_fused", crate::kernels::silu_mul_fused_spv())
            }
        };
        self.gated_mul_fused(
            name,
            spv,
            gu,
            None,
            y,
            rows,
            nff,
            clamp.map(SwigluClamp::limit),
        );
    }

    /// Fused SwiGLU with llama4's per-row routing weight folded into the activation
    /// (`silu_mul_fused.comp`'s `-DWEIGHT_BEFORE` build):
    /// `y[r,i] = silu(w[r]·gu[r,i])·(w[r]·gu[r,nff+i])`, bit-identical to [`Self::moe_weight_scale`]
    /// over `gu` followed by [`Self::silu_mul_fused`]. `weights` holds one f32 per row.
    pub fn silu_mul_fused_weight_before(
        &self,
        gu: &dyn Buffer,
        weights: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        nff: usize,
        clamp: Option<f32>,
    ) {
        let spv = crate::kernels::silu_mul_fused_weight_before_spv();
        self.gated_mul_fused(
            "silu_mul_fused_weight_before",
            spv,
            gu,
            Some(weights),
            y,
            rows,
            nff,
            clamp,
        );
    }

    /// Fused gated squared ReLU over a combined `gu` `[rows, 2*nff]` → `y` `[rows, nff]`. Same
    /// layout/dispatch as [`Self::silu_mul_fused`]; BitNet b1.58 uses it, and no arch clamps it.
    pub fn relu2_mul_fused(&self, gu: &dyn Buffer, y: &dyn Buffer, rows: usize, nff: usize) {
        let spv = crate::kernels::relu2_mul_fused_spv();
        self.gated_mul_fused("relu2_mul_fused", spv, gu, None, y, rows, nff, None);
    }

    /// The dispatch of a `silu_mul_fused.comp` build `name`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the kernel, then one argument per binding and push constant"
    )]
    fn gated_mul_fused(
        &self,
        name: &'static str,
        spv: &[u32],
        gu: &dyn Buffer,
        weights: Option<&dyn Buffer>,
        y: &dyn Buffer,
        rows: usize,
        nff: usize,
        clamp: Option<f32>,
    ) {
        let k = self
            .be
            .kernel(name, spv, 2 + usize::from(weights.is_some()), 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nff as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(u32::from(clamp.is_some())).to_ne_bytes());
        push[12..16].copy_from_slice(&clamp.unwrap_or(0.0).to_ne_bytes());
        // Thread-per-element kernel (local_size 64) — dispatch element-count/64 workgroups.
        let groups = ((rows * nff) as u32).div_ceil(64);
        let mut binds = Vec::with_capacity(3);
        binds.push(Self::vkb(gu));
        if let Some(weights) = weights {
            binds.push(Self::vkb(weights));
        }
        binds.push(Self::vkb(y));
        self.neutral();
        self.dispatch_wide(k, &binds, 1, &push, groups);
    }

    /// Fused GeGLU (GELU tanh-approx gate) over a combined `gu` `[rows, 2*nff]` → `y` `[rows, nff]`.
    /// Same layout/dispatch as [`Self::silu_mul_fused`]; gemma uses GELU instead of SiLU.
    pub fn gelu_mul_fused(
        &self,
        gu: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        nff: usize,
        clamp: Option<f32>,
    ) {
        let k = self.be.kernel(
            "gelu_mul_fused",
            crate::kernels::gelu_mul_fused_spv(),
            2,
            16,
        );
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nff as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(u32::from(clamp.is_some())).to_ne_bytes());
        push[12..16].copy_from_slice(&clamp.unwrap_or(0.0).to_ne_bytes());
        // Thread-per-element kernel (local_size 64) — dispatch element-count/64 workgroups.
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(gu), Self::vkb(y)],
            1,
            &push,
            ((rows * nff) as u32).div_ceil(64),
        );
    }

    /// Fused exact-GELU (`gelu_erf`) gate over a combined `gu` `[rows, 2*nff]` → `y` `[rows, nff]`.
    pub fn gelu_erf_mul_fused(
        &self,
        gu: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        nff: usize,
        clamp: Option<f32>,
    ) {
        let k = self.be.kernel(
            "gelu_erf_mul_fused",
            crate::kernels::gelu_erf_mul_fused_spv(),
            2,
            16,
        );
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nff as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(u32::from(clamp.is_some())).to_ne_bytes());
        push[12..16].copy_from_slice(&clamp.unwrap_or(0.0).to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(gu), Self::vkb(y)],
            1,
            &push,
            ((rows * nff) as u32).div_ceil(64),
        );
    }

    /// Fused SwiGLU + `quant_q8` over a combined `gu` `[rows, 2*nff]` → `y` `[rows, nff]` and
    /// `(qa, dact, sact)` in one dispatch (`silu_mul_fused.comp`'s `-DQ8` build, plus
    /// `-DPOST_ACT_CLAMP` for [`SwigluClamp::PostAct`]). Bit-identical to [`Self::silu_mul_fused`]
    /// followed by [`Self::quant_q8`]. Caller guarantees `nff > 0 && nff % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn silu_mul_fused_q8(
        &self,
        gu: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        rows: usize,
        nff: usize,
        clamp: Option<SwigluClamp>,
    ) {
        let (name, spv) = match clamp {
            Some(SwigluClamp::PostAct(_)) => (
                "silu_mul_fused_q8_post_clamp",
                crate::kernels::silu_mul_fused_q8_post_clamp_spv(),
            ),
            None | Some(SwigluClamp::PreAct(_)) => {
                ("silu_mul_fused_q8", crate::kernels::silu_mul_fused_q8_spv())
            }
        };
        self.gated_mul_fused_q8(
            name,
            spv,
            gu,
            None,
            y,
            qa,
            dact,
            sact,
            None,
            rows,
            nff,
            clamp.map(SwigluClamp::limit),
        );
    }

    /// Fused SwiGLU + two-code `quant_q8_lo` over a combined `gu` `[rows, 2*nff]`
    /// (`silu_mul_fused.comp`'s `-DQ8 -DACT_LO` build, plus `-DPOST_ACT_CLAMP` for
    /// [`SwigluClamp::PostAct`]). Caller guarantees `nff > 0 && nff % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn silu_mul_fused_q8_lo(
        &self,
        gu: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        qlo: &dyn Buffer,
        slo: &dyn Buffer,
        rows: usize,
        nff: usize,
        clamp: Option<SwigluClamp>,
    ) {
        let (name, spv) = match clamp {
            Some(SwigluClamp::PostAct(_)) => (
                "silu_mul_fused_q8_post_clamp_lo",
                crate::kernels::silu_mul_fused_q8_post_clamp_lo_spv(),
            ),
            None | Some(SwigluClamp::PreAct(_)) => (
                "silu_mul_fused_q8_lo",
                crate::kernels::silu_mul_fused_q8_lo_spv(),
            ),
        };
        self.gated_mul_fused_q8(
            name,
            spv,
            gu,
            None,
            y,
            qa,
            dact,
            sact,
            Some((qlo, slo)),
            rows,
            nff,
            clamp.map(SwigluClamp::limit),
        );
    }

    /// Fused SwiGLU + `quant_q8` with llama4's per-row routing weight folded into the activation
    /// (`silu_mul_fused.comp`'s `-DWEIGHT_BEFORE -DQ8` build). Bit-identical to
    /// [`Self::moe_weight_scale`] over `gu` followed by [`Self::silu_mul_fused_q8`]. Caller
    /// guarantees `nff > 0 && nff % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn silu_mul_fused_q8_weight_before(
        &self,
        gu: &dyn Buffer,
        weights: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        rows: usize,
        nff: usize,
        clamp: Option<f32>,
    ) {
        let spv = crate::kernels::silu_mul_fused_q8_weight_before_spv();
        self.gated_mul_fused_q8(
            "silu_mul_fused_q8_weight_before",
            spv,
            gu,
            Some(weights),
            y,
            qa,
            dact,
            sact,
            None,
            rows,
            nff,
            clamp,
        );
    }

    /// Fused GeGLU + `quant_q8` over a combined `gu` `[rows, 2*nff]` → `y` `[rows, nff]` and
    /// `(qa, dact, sact)` in one dispatch (`silu_mul_fused.comp`'s `-DGELU -DQ8` build).
    /// Bit-identical to [`Self::gelu_mul_fused`] followed by [`Self::quant_q8`]. Caller
    /// guarantees `nff > 0 && nff % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn gelu_mul_fused_q8(
        &self,
        gu: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        rows: usize,
        nff: usize,
        clamp: Option<f32>,
    ) {
        let spv = crate::kernels::gelu_mul_fused_q8_spv();
        self.gated_mul_fused_q8(
            "gelu_mul_fused_q8",
            spv,
            gu,
            None,
            y,
            qa,
            dact,
            sact,
            None,
            rows,
            nff,
            clamp,
        );
    }

    /// Fused GeGLU + two-code `quant_q8_lo` over a combined `gu` `[rows, 2*nff]`
    /// (`silu_mul_fused.comp`'s `-DGELU -DQ8 -DACT_LO` build).
    /// Caller guarantees `nff > 0 && nff % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn gelu_mul_fused_q8_lo(
        &self,
        gu: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        qlo: &dyn Buffer,
        slo: &dyn Buffer,
        rows: usize,
        nff: usize,
        clamp: Option<f32>,
    ) {
        let spv = crate::kernels::gelu_mul_fused_q8_lo_spv();
        self.gated_mul_fused_q8(
            "gelu_mul_fused_q8_lo",
            spv,
            gu,
            None,
            y,
            qa,
            dact,
            sact,
            Some((qlo, slo)),
            rows,
            nff,
            clamp,
        );
    }

    /// Fused exact-GELU (`gelu_erf`) + `quant_q8` over a combined `gu` `[rows, 2*nff]` → `y`
    /// `[rows, nff]` and `(qa, dact, sact)` in one dispatch (`silu_mul_fused.comp -DGELU_ERF -DQ8`).
    /// Caller guarantees `nff > 0 && nff % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn gelu_erf_mul_fused_q8(
        &self,
        gu: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        rows: usize,
        nff: usize,
        clamp: Option<f32>,
    ) {
        let spv = crate::kernels::gelu_erf_mul_fused_q8_spv();
        self.gated_mul_fused_q8(
            "gelu_erf_mul_fused_q8",
            spv,
            gu,
            None,
            y,
            qa,
            dact,
            sact,
            None,
            rows,
            nff,
            clamp,
        );
    }

    /// Fused exact-GELU (`gelu_erf`) + two-code `quant_q8_lo` over a combined `gu` `[rows, 2*nff]`
    /// (`silu_mul_fused.comp -DGELU_ERF -DQ8 -DACT_LO`). Caller guarantees `nff > 0 && nff % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn gelu_erf_mul_fused_q8_lo(
        &self,
        gu: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        qlo: &dyn Buffer,
        slo: &dyn Buffer,
        rows: usize,
        nff: usize,
        clamp: Option<f32>,
    ) {
        let spv = crate::kernels::gelu_erf_mul_fused_q8_lo_spv();
        self.gated_mul_fused_q8(
            "gelu_erf_mul_fused_q8_lo",
            spv,
            gu,
            None,
            y,
            qa,
            dact,
            sact,
            Some((qlo, slo)),
            rows,
            nff,
            clamp,
        );
    }

    /// The dispatch of a `-DQ8` (or `-DQ8 -DACT_LO`) `silu_mul_fused.comp` build `name`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the kernel, then one argument per binding and push constant"
    )]
    fn gated_mul_fused_q8(
        &self,
        name: &'static str,
        spv: &[u32],
        gu: &dyn Buffer,
        weights: Option<&dyn Buffer>,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        lo: Option<(&dyn Buffer, &dyn Buffer)>,
        rows: usize,
        nff: usize,
        clamp: Option<f32>,
    ) {
        let n_lo = if lo.is_some() { 2 } else { 0 };
        let k = self.be.kernel_params(
            name,
            spv,
            5 + usize::from(weights.is_some()) + n_lo,
            16,
            self.wg64_q8_params(),
        );
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nff as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(u32::from(clamp.is_some())).to_ne_bytes());
        push[12..16].copy_from_slice(&clamp.unwrap_or(0.0).to_ne_bytes());
        let groups = ((rows * nff) as u32).div_ceil(64);
        let mut binds = Vec::with_capacity(6 + n_lo);
        binds.push(Self::vkb(gu));
        if let Some(weights) = weights {
            binds.push(Self::vkb(weights));
        }
        binds.extend([
            Self::vkb(y),
            Self::vkb(qa),
            Self::vkb(dact),
            Self::vkb(sact),
        ]);
        if let Some((qlo, slo)) = lo {
            binds.extend([Self::vkb(qlo), Self::vkb(slo)]);
            self.rounds_tail(Rounds::ActInt8(Q8_TWO_CODE), Outputs::RESULT_THEN_Q8_LO);
            self.dispatch_wide(k, &binds, 6, &push, groups);
        } else {
            self.rounds_tail(Rounds::ActInt8(Q8_PLAIN), Outputs::RESULT_THEN_Q8);
            self.dispatch_wide(k, &binds, 4, &push, groups);
        }
    }

    /// SwiGLU over separate contiguous `gate`/`up` buffers. `clamp` is the per-layer SwiGLU limit
    /// (`Op::GatedAct::swiglu_clamp`, pre- or post-SiLU); `None` for every other arch.
    pub fn silu_mul(
        &self,
        gate: &dyn Buffer,
        up: &dyn Buffer,
        y: &dyn Buffer,
        n: usize,
        clamp: Option<SwigluClamp>,
    ) {
        let (name, spv) = match clamp {
            Some(SwigluClamp::PostAct(_)) => (
                "silu_mul_post_clamp",
                crate::kernels::silu_mul_post_clamp_spv(),
            ),
            None | Some(SwigluClamp::PreAct(_)) => ("silu_mul", crate::kernels::silu_mul_spv()),
        };
        self.gated_mul(
            name,
            spv,
            gate,
            up,
            None,
            y,
            n,
            0,
            clamp.map(SwigluClamp::limit),
        );
    }

    /// SwiGLU over separate contiguous `gate`/`up` buffers with llama4's per-row routing weight
    /// folded into the activation (`silu_mul.comp`'s `-DWEIGHT_BEFORE` build):
    /// `y = silu(w·gate)·(w·up)`, bit-identical to [`Self::moe_weight_scale`] on each buffer
    /// followed by [`Self::silu_mul`]. `row_width` (`nff`) elements per routing weight; `weights`
    /// holds one f32 per row.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn silu_mul_weight_before(
        &self,
        gate: &dyn Buffer,
        up: &dyn Buffer,
        weights: &dyn Buffer,
        y: &dyn Buffer,
        n: usize,
        row_width: usize,
        clamp: Option<f32>,
    ) {
        let spv = crate::kernels::silu_mul_weight_before_spv();
        self.gated_mul(
            "silu_mul_weight_before",
            spv,
            gate,
            up,
            Some(weights),
            y,
            n,
            row_width,
            clamp,
        );
    }

    /// Gated squared ReLU over separate contiguous `gate`/`up` buffers (BitNet b1.58; no arch
    /// clamps it).
    pub fn relu2_mul(&self, gate: &dyn Buffer, up: &dyn Buffer, y: &dyn Buffer, n: usize) {
        let spv = crate::kernels::relu2_mul_spv();
        self.gated_mul("relu2_mul", spv, gate, up, None, y, n, 0, None);
    }

    /// SwiGLU over separate `gate`/`up` buffers with optional per-row `gate_stride` /
    /// `gate_block_width` (e.g. Mamba-2 `z`-gate sliced out of `ssm_in`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn silu_mul_strided(
        &self,
        gate: &dyn Buffer,
        up: &dyn Buffer,
        y: &dyn Buffer,
        n: usize,
        row_width: usize,
        gate_stride: usize,
        gate_block_width: usize,
        clamp: Option<SwigluClamp>,
    ) {
        let (name, spv) = match clamp {
            Some(SwigluClamp::PostAct(_)) => (
                "silu_mul_post_clamp",
                crate::kernels::silu_mul_post_clamp_spv(),
            ),
            None | Some(SwigluClamp::PreAct(_)) => ("silu_mul", crate::kernels::silu_mul_spv()),
        };
        self.gated_mul_strided(
            name,
            spv,
            gate,
            up,
            None,
            y,
            n,
            row_width,
            gate_stride,
            row_width,
            gate_block_width,
            clamp.map(SwigluClamp::limit),
        );
    }

    /// SwiGLU + `quant_q8` over separate `gate`/`up` buffers with optional per-row `gate_stride` /
    /// `gate_block_width`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn silu_mul_q8_strided(
        &self,
        gate: &dyn Buffer,
        up: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        n: usize,
        row_width: usize,
        gate_stride: usize,
        gate_block_width: usize,
        clamp: Option<SwigluClamp>,
    ) {
        let (name, spv) = match clamp {
            Some(SwigluClamp::PostAct(_)) => (
                "silu_mul_q8_post_clamp",
                crate::kernels::silu_mul_q8_post_clamp_spv(),
            ),
            None | Some(SwigluClamp::PreAct(_)) => {
                ("silu_mul_q8", crate::kernels::silu_mul_q8_spv())
            }
        };
        self.gated_mul_q8(
            name,
            spv,
            gate,
            up,
            None,
            y,
            qa,
            dact,
            sact,
            None,
            n,
            0,
            0,
            row_width,
            gate_stride,
            row_width,
            gate_block_width,
            clamp.map(SwigluClamp::limit),
        );
    }

    /// SwiGLU + two-code `quant_q8_lo` over separate `gate`/`up` buffers with optional per-row
    /// `gate_stride` / `gate_block_width`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn silu_mul_q8_strided_lo(
        &self,
        gate: &dyn Buffer,
        up: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        qlo: &dyn Buffer,
        slo: &dyn Buffer,
        n: usize,
        row_width: usize,
        gate_stride: usize,
        gate_block_width: usize,
        clamp: Option<SwigluClamp>,
    ) {
        let (name, spv) = match clamp {
            Some(SwigluClamp::PostAct(_)) => (
                "silu_mul_q8_post_clamp_lo",
                crate::kernels::silu_mul_q8_post_clamp_lo_spv(),
            ),
            None | Some(SwigluClamp::PreAct(_)) => {
                ("silu_mul_q8_lo", crate::kernels::silu_mul_q8_lo_spv())
            }
        };
        self.gated_mul_q8(
            name,
            spv,
            gate,
            up,
            None,
            y,
            qa,
            dact,
            sact,
            Some((qlo, slo)),
            n,
            0,
            0,
            row_width,
            gate_stride,
            row_width,
            gate_block_width,
            clamp.map(SwigluClamp::limit),
        );
    }

    /// The dispatch of a contiguous `silu_mul.comp` build `name`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the kernel, then one argument per binding and push constant"
    )]
    fn gated_mul(
        &self,
        name: &'static str,
        spv: &[u32],
        gate: &dyn Buffer,
        up: &dyn Buffer,
        weights: Option<&dyn Buffer>,
        y: &dyn Buffer,
        n: usize,
        row_width: usize,
        clamp: Option<f32>,
    ) {
        self.gated_mul_strided(
            name, spv, gate, up, weights, y, n, row_width, 0, 0, 0, clamp,
        );
    }

    /// The dispatch of a `silu_mul.comp` build `name` with optional gate stride/block width.
    #[expect(
        clippy::too_many_arguments,
        reason = "the kernel, then one argument per binding and push constant"
    )]
    fn gated_mul_strided(
        &self,
        name: &'static str,
        spv: &[u32],
        gate: &dyn Buffer,
        up: &dyn Buffer,
        weights: Option<&dyn Buffer>,
        y: &dyn Buffer,
        n: usize,
        row_width: usize,
        gate_stride: usize,
        gate_row_width: usize,
        gate_block_width: usize,
        clamp: Option<f32>,
    ) {
        let k = self
            .be
            .kernel(name, spv, 3 + usize::from(weights.is_some()), 36);
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(row_width as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(gate_stride as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(gate_row_width as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(gate_block_width as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&(u32::from(clamp.is_some())).to_ne_bytes());
        push[32..36].copy_from_slice(&clamp.unwrap_or(0.0).to_ne_bytes());
        let groups = (n as u32).div_ceil(64);
        let mut binds = Vec::with_capacity(4);
        binds.push(Self::vkb(gate));
        binds.push(Self::vkb(up));
        if let Some(weights) = weights {
            binds.push(Self::vkb(weights));
        }
        binds.push(Self::vkb(y));
        self.neutral();
        self.dispatch_wide(k, &binds, 1, &push, groups);
    }

    /// SwiGLU + `quant_q8` over separate contiguous `gate`/`up` buffers → `y` and
    /// `(qa, dact, sact)` in one dispatch (`silu_mul.comp`'s `-DQ8` build, plus `-DPOST_ACT_CLAMP`
    /// for [`SwigluClamp::PostAct`]). Bit-identical to [`Self::silu_mul`] followed by
    /// [`Self::quant_q8`]. Caller guarantees `n > 0 && n % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn silu_mul_q8(
        &self,
        gate: &dyn Buffer,
        up: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        n: usize,
        clamp: Option<SwigluClamp>,
    ) {
        let (name, spv) = match clamp {
            Some(SwigluClamp::PostAct(_)) => (
                "silu_mul_q8_post_clamp",
                crate::kernels::silu_mul_q8_post_clamp_spv(),
            ),
            None | Some(SwigluClamp::PreAct(_)) => {
                ("silu_mul_q8", crate::kernels::silu_mul_q8_spv())
            }
        };
        self.gated_mul_q8(
            name,
            spv,
            gate,
            up,
            None,
            y,
            qa,
            dact,
            sact,
            None,
            n,
            0,
            0,
            0,
            0,
            0,
            0,
            clamp.map(SwigluClamp::limit),
        );
    }

    /// SwiGLU + two-code `quant_q8_lo` over separate contiguous `gate`/`up` buffers
    /// (`silu_mul.comp`'s `-DQ8 -DACT_LO` build, plus `-DPOST_ACT_CLAMP` for
    /// [`SwigluClamp::PostAct`]). Caller guarantees `n > 0 && n % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn silu_mul_q8_lo(
        &self,
        gate: &dyn Buffer,
        up: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        qlo: &dyn Buffer,
        slo: &dyn Buffer,
        n: usize,
        clamp: Option<SwigluClamp>,
    ) {
        let (name, spv) = match clamp {
            Some(SwigluClamp::PostAct(_)) => (
                "silu_mul_q8_post_clamp_lo",
                crate::kernels::silu_mul_q8_post_clamp_lo_spv(),
            ),
            None | Some(SwigluClamp::PreAct(_)) => {
                ("silu_mul_q8_lo", crate::kernels::silu_mul_q8_lo_spv())
            }
        };
        self.gated_mul_q8(
            name,
            spv,
            gate,
            up,
            None,
            y,
            qa,
            dact,
            sact,
            Some((qlo, slo)),
            n,
            0,
            0,
            0,
            0,
            0,
            0,
            clamp.map(SwigluClamp::limit),
        );
    }

    /// SwiGLU + `quant_q8` over separate `gate`/`up` buffers with llama4's per-row routing weight
    /// folded into the activation (`silu_mul.comp`'s `-DWEIGHT_BEFORE -DQ8` build). Bit-identical
    /// to [`Self::moe_weight_scale`] on each buffer followed by [`Self::silu_mul_q8`]. `row_width`
    /// (`nff`) elements per routing weight; caller guarantees `n > 0 && n % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn silu_mul_q8_weight_before(
        &self,
        gate: &dyn Buffer,
        up: &dyn Buffer,
        weights: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        n: usize,
        row_width: usize,
        clamp: Option<f32>,
    ) {
        self.gated_mul_q8(
            "silu_mul_q8_weight_before",
            crate::kernels::silu_mul_q8_weight_before_spv(),
            gate,
            up,
            Some(weights),
            y,
            qa,
            dact,
            sact,
            None,
            n,
            0,
            0,
            row_width,
            0,
            0,
            0,
            clamp,
        );
    }

    /// Strided GeGLU + `quant_q8` over separate `gate`/`up` buffers → `y` and
    /// `(qa, dact, sact)` in one dispatch (`silu_mul.comp`'s `-DGELU -DQ8` build). Bit-identical
    /// to [`Self::gelu_mul_off`] followed by [`Self::quant_q8`]. Caller guarantees
    /// `n > 0 && n % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn gelu_mul_q8(
        &self,
        gate: &dyn Buffer,
        up: &dyn Buffer,
        up_off_bytes: usize,
        up_stride_bytes: usize,
        row_width: usize,
        gate_stride_bytes: usize,
        gate_row_width: usize,
        gate_block_width: usize,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        n: usize,
    ) {
        self.gated_mul_q8(
            "gelu_mul_q8",
            crate::kernels::gelu_mul_q8_spv(),
            gate,
            up,
            None,
            y,
            qa,
            dact,
            sact,
            None,
            n,
            up_off_bytes / 4,
            up_stride_bytes / 4,
            row_width,
            gate_stride_bytes / 4,
            gate_row_width,
            gate_block_width / 4,
            None,
        );
    }

    /// Strided GeGLU + two-code `quant_q8_lo` over separate `gate`/`up` buffers
    /// (`silu_mul.comp`'s `-DGELU -DQ8 -DACT_LO` build). Caller guarantees `n > 0 && n % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn gelu_mul_q8_lo(
        &self,
        gate: &dyn Buffer,
        up: &dyn Buffer,
        up_off_bytes: usize,
        up_stride_bytes: usize,
        row_width: usize,
        gate_stride_bytes: usize,
        gate_row_width: usize,
        gate_block_width: usize,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        qlo: &dyn Buffer,
        slo: &dyn Buffer,
        n: usize,
    ) {
        self.gated_mul_q8(
            "gelu_mul_q8_lo",
            crate::kernels::gelu_mul_q8_lo_spv(),
            gate,
            up,
            None,
            y,
            qa,
            dact,
            sact,
            Some((qlo, slo)),
            n,
            up_off_bytes / 4,
            up_stride_bytes / 4,
            row_width,
            gate_stride_bytes / 4,
            gate_row_width,
            gate_block_width / 4,
            None,
        );
    }

    /// Exact-GELU (`gelu_erf`) + `quant_q8` over separate `gate`/`up` buffers
    /// (`silu_mul.comp -DGELU_ERF -DQ8`). Caller guarantees `n % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn gelu_erf_mul_q8(
        &self,
        gate: &dyn Buffer,
        up: &dyn Buffer,
        up_off_bytes: usize,
        up_stride_bytes: usize,
        row_width: usize,
        gate_stride_bytes: usize,
        gate_row_width: usize,
        gate_block_width: usize,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        n: usize,
    ) {
        self.gated_mul_q8(
            "gelu_erf_mul_q8",
            crate::kernels::gelu_erf_mul_q8_spv(),
            gate,
            up,
            None,
            y,
            qa,
            dact,
            sact,
            None,
            n,
            up_off_bytes / 4,
            up_stride_bytes / 4,
            row_width,
            gate_stride_bytes / 4,
            gate_row_width,
            gate_block_width / 4,
            None,
        );
    }

    /// Exact-GELU (`gelu_erf`) + two-code `quant_q8_lo` over separate `gate`/`up` buffers
    /// (`silu_mul.comp -DGELU_ERF -DQ8 -DACT_LO`). Caller guarantees `n % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn gelu_erf_mul_q8_lo(
        &self,
        gate: &dyn Buffer,
        up: &dyn Buffer,
        up_off_bytes: usize,
        up_stride_bytes: usize,
        row_width: usize,
        gate_stride_bytes: usize,
        gate_row_width: usize,
        gate_block_width: usize,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        qlo: &dyn Buffer,
        slo: &dyn Buffer,
        n: usize,
    ) {
        self.gated_mul_q8(
            "gelu_erf_mul_q8_lo",
            crate::kernels::gelu_erf_mul_q8_lo_spv(),
            gate,
            up,
            None,
            y,
            qa,
            dact,
            sact,
            Some((qlo, slo)),
            n,
            up_off_bytes / 4,
            up_stride_bytes / 4,
            row_width,
            gate_stride_bytes / 4,
            gate_row_width,
            gate_block_width / 4,
            None,
        );
    }

    /// The dispatch of a `-DQ8` (or `-DQ8 -DACT_LO`) `silu_mul.comp` build `name`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the kernel, then one argument per binding and push constant"
    )]
    fn gated_mul_q8(
        &self,
        name: &'static str,
        spv: &[u32],
        gate: &dyn Buffer,
        up: &dyn Buffer,
        weights: Option<&dyn Buffer>,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        lo: Option<(&dyn Buffer, &dyn Buffer)>,
        n: usize,
        up_off: usize,
        up_stride: usize,
        row_width: usize,
        gate_stride: usize,
        gate_row_width: usize,
        gate_block_width: usize,
        clamp: Option<f32>,
    ) {
        let n_lo = if lo.is_some() { 2 } else { 0 };
        let k = self.be.kernel_params(
            name,
            spv,
            6 + usize::from(weights.is_some()) + n_lo,
            36,
            self.wg64_q8_params(),
        );
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(up_off as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(up_stride as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(row_width as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(gate_stride as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(gate_row_width as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(gate_block_width as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&(u32::from(clamp.is_some())).to_ne_bytes());
        push[32..36].copy_from_slice(&clamp.unwrap_or(0.0).to_ne_bytes());
        let groups = (n as u32).div_ceil(64);
        let mut binds = Vec::with_capacity(7 + n_lo);
        binds.push(Self::vkb(gate));
        binds.push(Self::vkb(up));
        if let Some(weights) = weights {
            binds.push(Self::vkb(weights));
        }
        binds.extend([
            Self::vkb(y),
            Self::vkb(qa),
            Self::vkb(dact),
            Self::vkb(sact),
        ]);
        if let Some((qlo, slo)) = lo {
            binds.extend([Self::vkb(qlo), Self::vkb(slo)]);
            self.rounds_tail(Rounds::ActInt8(Q8_TWO_CODE), Outputs::RESULT_THEN_Q8_LO);
            self.dispatch_wide(k, &binds, 6, &push, groups);
        } else {
            self.rounds_tail(Rounds::ActInt8(Q8_PLAIN), Outputs::RESULT_THEN_Q8);
            self.dispatch_wide(k, &binds, 4, &push, groups);
        }
    }

    /// Batched strided row copy in ONE dispatch (word granularity): `rows` slices of `nw` u32
    /// words, `dst[dst_off + r*dst_stride + ..nw] = src[src_off + r*src_stride + ..nw]` (all in
    /// words). Replaces the per-row copy-command loop for Op::CopyStrided — at rows=512 that was
    /// 512 vkCmdCopyBuffer + hazard checks per split op, dwarfing the bytes moved.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn copy_strided(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        rows: usize,
        nw: usize,
        src_off: usize,
        src_stride: usize,
        dst_off: usize,
        dst_stride: usize,
    ) {
        let kern = self
            .be
            .kernel("copy_strided", crate::kernels::copy_strided_spv(), 2, 24);
        let mut push = [0u8; 24];
        for (i, v) in [rows, nw, src_off, src_stride, dst_off, dst_stride]
            .iter()
            .enumerate()
        {
            push[i * 4..i * 4 + 4].copy_from_slice(&(*v as u32).to_ne_bytes());
        }
        self.neutral();
        self.dispatch_wide(
            kern,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            ((rows * nw) as u32).div_ceil(256),
        );
    }

    /// Elementwise sigmoid gate: `y[i] = a[i] * sigmoid(b[i])` (Qwen3-Next attention output gate).
    /// `gate_stride_elements`, `gate_row_width`, `gate_block_width`: interleaved gate buffer params.
    /// All zero = flat gate read.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn mul_sigmoid(
        &self,
        a: &dyn Buffer,
        b: &dyn Buffer,
        y: &dyn Buffer,
        n: usize,
        gate_stride_el: usize,
        gate_row_width: usize,
        gate_block_width: usize,
    ) {
        let kern = self
            .be
            .kernel("mul_sigmoid", crate::kernels::mul_sigmoid_spv(), 3, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(gate_stride_el as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(gate_row_width as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(gate_block_width as u32).to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            kern,
            &[Self::vkb(a), Self::vkb(b), Self::vkb(y)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// Elementwise sigmoid gate + `quant_q8`: `y[i] = a[i] * sigmoid(b[idx(i)])` and
    /// `(qa, dact, sact)` in one dispatch (`mul_sigmoid.comp`'s `-DQ8` build). Bit-identical to
    /// [`Self::mul_sigmoid`] followed by [`Self::quant_q8`]. The interleaved gate read keeps its
    /// `gate_stride_el`, `gate_row_width`, `gate_block_width` params. Caller guarantees
    /// `n > 0 && n % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn mul_sigmoid_q8(
        &self,
        a: &dyn Buffer,
        b: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        n: usize,
        gate_stride_el: usize,
        gate_row_width: usize,
        gate_block_width: usize,
    ) {
        let kern = self.be.kernel_params(
            "mul_sigmoid_q8",
            crate::kernels::mul_sigmoid_q8_spv(),
            6,
            16,
            self.wg64_q8_params(),
        );
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(gate_stride_el as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(gate_row_width as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(gate_block_width as u32).to_ne_bytes());
        self.rounds_tail(Rounds::ActInt8(Q8_PLAIN), Outputs::RESULT_THEN_Q8);
        self.dispatch_wide(
            kern,
            &[
                Self::vkb(a),
                Self::vkb(b),
                Self::vkb(y),
                Self::vkb(qa),
                Self::vkb(dact),
                Self::vkb(sact),
            ],
            4,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// Per-head sigmoid gate (`Op::HeadGate`): `y[i] = x[i] * sigmoid(g[i / head_dim])` over `n`
    /// elements, `g` holding one logit per head per row. See shaders/head_gate.comp.
    pub fn head_gate(
        &self,
        x: &dyn Buffer,
        g: &dyn Buffer,
        y: &dyn Buffer,
        n: usize,
        head_dim: usize,
    ) {
        let kern = self
            .be
            .kernel("head_gate", crate::kernels::head_gate_spv(), 3, 8);
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(head_dim as u32).to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            kern,
            &[Self::vkb(x), Self::vkb(g), Self::vkb(y)],
            1,
            &push,
            (n as u32).div_ceil(256),
        );
    }

    /// Per-head sigmoid gate + `quant_q8` (`head_gate.comp`'s `-DQ8` build): `y[i]` and
    /// `(qa, dact, sact)` in one dispatch, in place when `y` aliases `x`. Bit-identical to
    /// [`Self::head_gate`] followed by [`Self::quant_q8`]. Caller guarantees
    /// `n > 0 && n % 32 == 0` with each row width (`head_dim` × heads) a multiple of 32.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn head_gate_q8(
        &self,
        x: &dyn Buffer,
        g: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        n: usize,
        head_dim: usize,
    ) {
        let params = self.wg256_q8_params();
        let kern = self.be.kernel_params(
            "head_gate_q8",
            crate::kernels::head_gate_q8_spv(),
            6,
            8,
            params,
        );
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(head_dim as u32).to_ne_bytes());
        self.rounds_tail(Rounds::ActInt8(Q8_PLAIN), Outputs::RESULT_THEN_Q8);
        self.dispatch_wide(
            kern,
            &[
                Self::vkb(x),
                Self::vkb(g),
                Self::vkb(y),
                Self::vkb(qa),
                Self::vkb(dact),
                Self::vkb(sact),
            ],
            4,
            &push,
            (n as u32).div_ceil(params.sg * params.warps),
        );
    }

    /// GeGLU with separate gate/up buffers: `y[i] = gelu(gate[i]) * up[idx(i)]` (GELU
    /// tanh-approx). `up_off_bytes` lets a layer-major slice of a larger buffer be read in place
    /// (gemma4 per-layer-embd gate: `gelu(inp_gate·hidden) * inp_per_layer[il]`).
    /// `up_stride_bytes` is the per-row byte stride when reading from a wider row-major tensor;
    /// 0 means rows are tightly packed. `row_width` is the element count per row.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn gelu_mul_off(
        &self,
        gate: &dyn Buffer,
        up: &dyn Buffer,
        up_off_bytes: usize,
        up_stride_bytes: usize,
        row_width: usize,
        gate_stride_bytes: usize,
        gate_row_width: usize,
        gate_block_width: usize,
        y: &dyn Buffer,
        n: usize,
    ) {
        let k = self
            .be
            .kernel("gelu_mul", crate::kernels::gelu_mul_spv(), 3, 36);
        // The strided GeGLU shares silu_mul.comp (`-DGELU`), so it pushes that kernel's FULL
        // params — the trailing `do_clamp`/`limit` pair included, left zero here: no caller clamps
        // through this form (gemma4's per-layer-embd gate), and a short push would leave the
        // shader reading whatever the last dispatch left in those two words.
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&((up_off_bytes / 4) as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&((up_stride_bytes / 4) as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(row_width as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((gate_stride_bytes / 4) as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(gate_row_width as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&((gate_block_width / 4) as u32).to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(gate), Self::vkb(up), Self::vkb(y)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// Exact-GELU (`gelu_erf`) with separate gate/up buffers: `y[i] = gelu_erf(gate[i]) * up[idx(i)]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn gelu_erf_mul_off(
        &self,
        gate: &dyn Buffer,
        up: &dyn Buffer,
        up_off_bytes: usize,
        up_stride_bytes: usize,
        row_width: usize,
        gate_stride_bytes: usize,
        gate_row_width: usize,
        gate_block_width: usize,
        y: &dyn Buffer,
        n: usize,
    ) {
        let k = self
            .be
            .kernel("gelu_erf_mul", crate::kernels::gelu_erf_mul_spv(), 3, 36);
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&((up_off_bytes / 4) as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&((up_stride_bytes / 4) as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(row_width as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((gate_stride_bytes / 4) as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(gate_row_width as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&((gate_block_width / 4) as u32).to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(gate), Self::vkb(up), Self::vkb(y)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// Zero a buffer's first `n` 4-byte elements (cmd_fill_buffer) — clears the bucket counters.
    /// More than the buffer holds records nothing and fails the recording.
    pub fn zero(&self, buf: &dyn Buffer, n: usize) {
        self.fill_word(buf, n, 0);
    }

    /// Fill a buffer's first `n` 4-byte elements with `word` (`vkCmdFillBuffer`).
    /// More than the buffer holds records nothing and fails the recording.
    pub(crate) fn fill_word(&self, buf: &dyn Buffer, n: usize, word: u32) {
        // `vkCmdFillBuffer` takes no empty range (`VUID-vkCmdFillBuffer-size-00026`).
        if n == 0 {
            return;
        }
        let size = Self::vk_of(buf).size;
        let op_name = if word == 0 { "zero" } else { "fill_word" };
        if let Err(e) = crate::check_extent(op_name, "into", n.saturating_mul(4), size) {
            self.fail(e);
            return;
        }
        // Transfer chokepoint (see `copy`): previously an un-stamped blind spot.
        self.neutral();
        let label = if word == 0 { "zero_fill" } else { "fill_word" };
        self.stamp(label, &[Self::bound_at(buf)], 1);
        // `cmd_fill_buffer` takes a raw handle + explicit byte offset, not a descriptor — go
        // through `vk_handle`, not `vkb`. The fill starts at the buffer's `sub_offset` (0 for every
        // ordinary buffer): a sub-view shares its arena's handle, and a fill at byte 0 would
        // clobber whatever tensor sits at the arena's front — same rule as `fill_buf` in alloc.rs.
        let buf_h = Self::vk_handle(buf);
        let sub = Self::vk_of(buf).sub_offset;
        self.sync(
            &[],
            &[hazard::Span::transfer(Self::vk_of(buf), 0, n * 4)],
            true,
        );
        self.dirty_transfer.set(true);
        // SAFETY: `self.cmd` is this recorder's open command buffer on this device; `n > 0`,
        // `check_extent` verified `n * 4 <= buf.size`, and `sub` and `n * 4` are 4-byte aligned.
        // The caller holds `buf` alive until the GPU finishes with this recording (or its last
        // replay).
        unsafe {
            self.be.shared.device.cmd_fill_buffer(
                self.cmd.get(),
                buf_h,
                sub as u64,
                (n * 4) as u64,
                word,
            );
        }
    }

    /// Quantize f32 activations `a` \[m,k\] → int8 `qa` \[m,k\], and per 32-element block the f16
    /// scale `dact` and the integer code sum `sact` (int16), both \[m, k/32\], for the dp4a mmq
    /// matmul. (Pass 1 of mmq, reusable standalone.)
    pub fn quant_q8(
        &self,
        a: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        m: usize,
        k: usize,
    ) {
        self.quant_q8_with(a, qa, dact, sact, None, m, k);
    }

    /// [`Self::quant_q8`], on the outlier quantizer when `hres` (`[m, k/32]` `vec2`) is given:
    /// see [`Self::quant_q8_gather_with`].
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn quant_q8_with(
        &self,
        a: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        hres: Option<&dyn Buffer>,
        m: usize,
        k: usize,
    ) {
        let (name, spv) = match hres {
            None => ("quant_q8", crate::kernels::quant_q8_spv()),
            Some(_) => ("quant_q8_hi", crate::kernels::quant_q8_hi_spv()),
        };
        // `hres` last when given; the plain build binds the first four (no allocation per call).
        let all = [
            Self::vkb(a),
            Self::vkb(qa),
            Self::vkb(dact),
            Self::vkb(sact),
            Self::vkb(hres.unwrap_or(sact)),
        ];
        let bufs = &all[..4 + usize::from(hres.is_some())];
        let params = self.quant_q8_params();
        let blocks_per_wg = (params.sg * params.warps) as usize / 32;
        let kq = self.be.kernel_params(name, spv, bufs.len(), 12, params);
        let mut p = [0u8; 12];
        p[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        p[4..8].copy_from_slice(&(k as u32).to_ne_bytes());
        p[8..12].copy_from_slice(&32u32.to_ne_bytes());
        self.rounds_tail(
            Rounds::ActInt8(if hres.is_some() { Q8_OUTLIER } else { Q8_PLAIN }),
            Outputs {
                full: 0,
                rounded: 3 + usize::from(hres.is_some()),
            },
        );
        self.dispatch_wide(
            kq,
            bufs,
            bufs.len() - 1,
            &p,
            (m * (k / 32)).div_ceil(blocks_per_wg) as u32,
        );
    }

    /// [`Self::quant_q8`] with the second code of the two-code activations (`quant_q8.comp`'s
    /// `-DLO`): `qa`/`dact`/`sact` the first code (rounded against the f16 scale it is read with),
    /// its scale and code sum; `qlo` \[m,k\] the second code, in steps of
    /// `dact / QUANT_Q8_LO_DIV`; `slo` (\[m, k/32\], f32) each block's sum of second codes.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn quant_q8_lo(
        &self,
        a: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        qlo: &dyn Buffer,
        slo: &dyn Buffer,
        m: usize,
        k: usize,
    ) {
        let bufs = [
            Self::vkb(a),
            Self::vkb(qa),
            Self::vkb(dact),
            Self::vkb(sact),
            Self::vkb(qlo),
            Self::vkb(slo),
        ];
        let params = self.quant_q8_params();
        let blocks_per_wg = (params.sg * params.warps) as usize / 32;
        let kq = self.be.kernel_params(
            "quant_q8_lo",
            crate::kernels::quant_q8_lo_spv(),
            bufs.len(),
            12,
            params,
        );
        let mut p = [0u8; 12];
        p[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        p[4..8].copy_from_slice(&(k as u32).to_ne_bytes());
        p[8..12].copy_from_slice(&32u32.to_ne_bytes());
        self.rounds_tail(
            Rounds::ActInt8(Q8_TWO_CODE),
            Outputs {
                full: 0,
                rounded: 5,
            },
        );
        self.dispatch_wide(
            kq,
            &bufs,
            bufs.len() - 1,
            &p,
            (m * (k / 32)).div_ceil(blocks_per_wg) as u32,
        );
    }

    /// `acc += scale * x` (axpy), in place into `acc`. Accumulates weighted MoE expert outputs into
    /// the resident hidden state on the GPU (chained across experts via WAW barriers on `acc`).
    /// In-place elementwise scalar multiply: `y[i] *= scale` for `i < n` (gemma4 layer output scale).
    pub fn scale(&self, y: &dyn Buffer, scale: f32, n: usize) {
        let k = self.be.kernel("scale", crate::kernels::scale_spv(), 1, 8);
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&scale.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(k, &[Self::vkb(y)], 1, &push, (n as u32).div_ceil(64));
    }

    /// Elementwise softcap `y[i] = cap·tanh(x[i]/cap)` (gemma final-logit / attn softcap). In-place
    /// safe — bind `x == y`.
    pub fn softcap(&self, x: &dyn Buffer, y: &dyn Buffer, cap: f32, n: usize) {
        let k = self
            .be
            .kernel("softcap", crate::kernels::softcap_spv(), 2, 8);
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&cap.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            (n as u32).div_ceil(256),
        );
    }

    pub fn add_scaled(&self, x: &dyn Buffer, acc: &dyn Buffer, scale: f32, n: usize) {
        let k = self
            .be
            .kernel("add_scaled", crate::kernels::add_scaled_spv(), 2, 8);
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&scale.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(acc)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// Elementwise add; in place allowed (`a` may equal `y`).
    pub fn add(&self, a: &dyn Buffer, b: &dyn Buffer, y: &dyn Buffer, n: usize) {
        let k = self.be.kernel("add", crate::kernels::add_spv(), 3, 4);
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(a), Self::vkb(b), Self::vkb(y)],
            1,
            &(n as u32).to_ne_bytes(),
            (n as u32).div_ceil(256),
        );
    }

    /// Elementwise add reading packed f16 `b` and accumulating in f32: `y[i] = a[i] + f32(b[i])`.
    /// In-place allowed (`a` may equal `y`). `b` must be at least `ceil(n / 2) * 4` bytes.
    pub fn add_f16(&self, a: &dyn Buffer, b: &dyn Buffer, y: &dyn Buffer, n: usize) {
        let k = self
            .be
            .kernel("add_f16", crate::kernels::add_f16_spv(), 3, 4);
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(a), Self::vkb(b), Self::vkb(y)],
            1,
            &(n as u32).to_ne_bytes(),
            (n as u32).div_ceil(256),
        );
    }

    /// Elementwise add reading packed bf16 `b` and accumulating in f32: `y[i] = a[i] + f32(b[i])`.
    /// In-place allowed (`a` may equal `y`). `b` must be at least `ceil(n / 2) * 4` bytes.
    pub fn add_bf16(&self, a: &dyn Buffer, b: &dyn Buffer, y: &dyn Buffer, n: usize) {
        let k = self
            .be
            .kernel("add_bf16", crate::kernels::add_bf16_spv(), 3, 4);
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(a), Self::vkb(b), Self::vkb(y)],
            1,
            &(n as u32).to_ne_bytes(),
            (n as u32).div_ceil(256),
        );
    }

    /// Cast f32 `src[0..n]` into packed f16 `dst` (2 elements per u32). `dst` must be at least
    /// `ceil(n / 2) * 4` bytes.
    pub fn cast_f32_to_f16(&self, src: &dyn Buffer, dst: &dyn Buffer, n: usize) {
        let k = self.be.kernel(
            "cast_f32_to_f16",
            crate::kernels::cast_f32_to_f16_spv(),
            2,
            4,
        );
        self.rounds(Rounds::F16);
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &(n as u32).to_ne_bytes(),
            (n as u32).div_ceil(256),
        );
    }

    /// Cast f32 `src[0..n]` into packed bf16 `dst` (2 elements per u32, round-to-nearest-even).
    /// `dst` must be at least `ceil(n / 2) * 4` bytes.
    pub fn cast_f32_to_bf16(&self, src: &dyn Buffer, dst: &dyn Buffer, n: usize) {
        let k = self.be.kernel(
            "cast_f32_to_bf16",
            crate::kernels::cast_f32_to_bf16_spv(),
            2,
            4,
        );
        self.rounds(Rounds::Bf16);
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &(n as u32).to_ne_bytes(),
            (n as u32).div_ceil(256),
        );
    }

    /// Broadcast bias add: `y[i] = x[i] + bias[i % n]` over `rows*n` elements (Qwen2 q/k/v `Wx+b`).
    pub fn add_bias(
        &self,
        x: &dyn Buffer,
        bias: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        n: usize,
    ) {
        let total = (rows * n) as u32;
        let k = self
            .be
            .kernel("add_bias", crate::kernels::add_bias_spv(), 3, 8);
        let mut pc = (n as u32).to_ne_bytes().to_vec();
        pc.extend_from_slice(&total.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(bias), Self::vkb(y)],
            1,
            &pc,
            total.div_ceil(64),
        );
    }

    /// Broadcast multiply: `dst[i] = x[i] * vec[i % n]` over `total = rows*n` elements
    /// (diffusion-gemma's router input scale — the multiplicative twin of `add_bias`).
    pub fn mul_vec(&self, x: &dyn Buffer, vec: &dyn Buffer, y: &dyn Buffer, rows: usize, n: usize) {
        let total = (rows * n) as u32;
        let k = self
            .be
            .kernel("mul_vec", crate::kernels::mul_vec_spv(), 3, 8);
        let mut pc = (n as u32).to_ne_bytes().to_vec();
        pc.extend_from_slice(&total.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(vec), Self::vkb(y)],
            1,
            &pc,
            total.div_ceil(64),
        );
    }

    /// Specialization parameters for a `hadamard.comp` `-DQ8` or `-DHAD_SHUFFLE` build with
    /// `threads` workgroup invocations (`64` for `s128_q8`, `256` for the rest). Uses native 64
    /// on wave64 devices and 32 elsewhere.
    pub(crate) fn hadamard_params(be: &VulkanBackend, threads: u32) -> crate::spec::KernelParams {
        let sg = Self::native_sg_of(be).max(32);
        crate::spec::KernelParams::multi(sg, (threads / sg).max(1))
    }

    /// The `hadamard.comp` build serving `block` and `q8`: its stem, SPIR-V, chunk, and its
    /// `params.glsl` specialization (`None` for the non-subgroup builds). Blocks 512/1024 take
    /// their shuffle builds when the device admits them; otherwise they fall back to the wide
    /// shared-memory build.
    pub(crate) fn hadamard_build(
        be: &VulkanBackend,
        block: usize,
        q8: bool,
    ) -> (
        &'static str,
        &'static [u32],
        usize,
        Option<crate::spec::KernelParams>,
    ) {
        if block <= HADAMARD_NARROW_BLOCK {
            return if q8 {
                (
                    "hadamard_s128_q8",
                    crate::kernels::hadamard_narrow_q8_spv(),
                    HADAMARD_NARROW_BLOCK,
                    Some(Self::hadamard_params(be, 64)),
                )
            } else {
                (
                    "hadamard_s128",
                    crate::kernels::hadamard_narrow_spv(),
                    HADAMARD_NARROW_BLOCK,
                    None,
                )
            };
        }
        // The 512/1024 shuffle builds' inner stages use `subgroupShuffleXor`, which needs the
        // device's compute-stage subgroup shuffle operation. Short-circuit on the block first, and
        // admit only the build that can actually serve it.
        let shuffle = be.shared.subgroup_shuffle;
        let params256 = Self::hadamard_params(be, 256);
        if shuffle && block == HADAMARD_S512_BLOCK {
            let pinned = be.admits(
                if q8 {
                    crate::kernels::hadamard_s512_q8_spv()
                } else {
                    crate::kernels::hadamard_s512_spv()
                },
                crate::spec::Shape::Params(params256),
            );
            if pinned {
                return if q8 {
                    (
                        "hadamard_s512_q8",
                        crate::kernels::hadamard_s512_q8_spv(),
                        HADAMARD_S512_BLOCK,
                        Some(params256),
                    )
                } else {
                    (
                        "hadamard_s512",
                        crate::kernels::hadamard_s512_spv(),
                        HADAMARD_S512_BLOCK,
                        Some(params256),
                    )
                };
            }
        }
        if shuffle && block == HADAMARD_S1024_BLOCK {
            let pinned = be.admits(
                if q8 {
                    crate::kernels::hadamard_s1024_q8_spv()
                } else {
                    crate::kernels::hadamard_s1024_spv()
                },
                crate::spec::Shape::Params(params256),
            );
            if pinned {
                return if q8 {
                    (
                        "hadamard_s1024_q8",
                        crate::kernels::hadamard_s1024_q8_spv(),
                        HADAMARD_S1024_BLOCK,
                        Some(params256),
                    )
                } else {
                    (
                        "hadamard_s1024",
                        crate::kernels::hadamard_s1024_spv(),
                        HADAMARD_S1024_BLOCK,
                        Some(params256),
                    )
                };
            }
        }
        if q8 {
            (
                "hadamard_q8",
                crate::kernels::hadamard_q8_spv(),
                block,
                Some(params256),
            )
        } else {
            ("hadamard", crate::kernels::hadamard_spv(), block, None)
        }
    }

    /// Prism's block Walsh-Hadamard transform over `rows` rows of `n` (`Op::Hadamard` /
    /// `Op::HadamardPerm`, whose geometry `infr_core::graph::check_hadamard` has checked); in place
    /// allowed (`x` may equal `y` when `perm` is `None`). Refuses an element count past the
    /// shader's `uint` index rather than truncating it.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn hadamard(
        &self,
        x: &dyn Buffer,
        signs: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        n: usize,
        block: usize,
        inverse: bool,
        perm: Option<infr_core::graph::HadamardPerm>,
    ) -> Result<()> {
        let max_block = infr_core::graph::HADAMARD_MAX_BLOCK as usize;
        if block > max_block {
            return Err(be(format!(
                "hadamard: block={block} is past {max_block}, the most one hadamard.comp \
                 workgroup transforms"
            )));
        }
        let Some(total) = rows.checked_mul(n).and_then(|t| u32::try_from(t).ok()) else {
            return Err(be(format!(
                "hadamard: {rows} rows of {n} elements exceed hadamard.comp's u32 element index"
            )));
        };
        let blocks = total / block as u32;
        let (name, spv, chunk, params) = Self::hadamard_build(self.be, block, false);
        let k = match params {
            Some(p) => self.be.kernel_params(name, spv, 3, 28, p),
            None => self.be.kernel(name, spv, 3, 28),
        };
        let (perm_hd, perm_nk, perm_rep) = perm.map_or((0u32, 0u32, 0u32), |p| (p.hd, p.nk, p.rep));
        let mut pc = Vec::with_capacity(28);
        for w in [
            n as u32,
            block as u32,
            u32::from(inverse),
            blocks,
            perm_hd,
            perm_nk,
            perm_rep,
        ] {
            pc.extend_from_slice(&w.to_ne_bytes());
        }
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(signs), Self::vkb(y)],
            1,
            &pc,
            (total as usize).div_ceil(chunk) as u32,
        );
        Ok(())
    }

    /// Fused Walsh-Hadamard transform + `quant_q8` (`hadamard.comp`'s `-DQ8` builds): writes `y`
    /// and `(qa, dact, sact)` in one dispatch. Bit-identical to [`Self::hadamard`] followed by
    /// [`Self::quant_q8`]. In-place allowed (`x` may equal `y` when `perm` is `None`). Caller
    /// guarantees `block >= 32` and `n % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn hadamard_q8(
        &self,
        x: &dyn Buffer,
        signs: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        rows: usize,
        n: usize,
        block: usize,
        inverse: bool,
        perm: Option<infr_core::graph::HadamardPerm>,
    ) -> Result<()> {
        let max_block = infr_core::graph::HADAMARD_MAX_BLOCK as usize;
        if block < 32 || block > max_block || !n.is_multiple_of(32) {
            return Err(be(format!(
                "hadamard_q8: requires 32 <= block <= {max_block} and n % 32 == 0 \
                 (got block={block}, n={n})"
            )));
        }
        let Some(total) = rows.checked_mul(n).and_then(|t| u32::try_from(t).ok()) else {
            return Err(be(format!(
                "hadamard_q8: {rows} rows of {n} elements exceed hadamard.comp's u32 element index"
            )));
        };
        let blocks = total / block as u32;
        let (name, spv, chunk, params) = Self::hadamard_build(self.be, block, true);
        let k = self.be.kernel_params(
            name,
            spv,
            6,
            28,
            params.expect("hadamard_q8 build always uses params.glsl"),
        );
        let (perm_hd, perm_nk, perm_rep) = perm.map_or((0u32, 0u32, 0u32), |p| (p.hd, p.nk, p.rep));
        let mut pc = Vec::with_capacity(28);
        for w in [
            n as u32,
            block as u32,
            u32::from(inverse),
            blocks,
            perm_hd,
            perm_nk,
            perm_rep,
        ] {
            pc.extend_from_slice(&w.to_ne_bytes());
        }
        self.rounds_tail(Rounds::ActInt8(Q8_PLAIN), Outputs::RESULT_THEN_Q8);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(x),
                Self::vkb(signs),
                Self::vkb(y),
                Self::vkb(qa),
                Self::vkb(dact),
                Self::vkb(sact),
            ],
            4,
            &pc,
            (total as usize).div_ceil(chunk) as u32,
        );
        Ok(())
    }
}

/// Refuses an embedding row the gather kernels cannot read: the dequant builds take whole
/// 32-element sub-blocks (see `check_native_k`) and whole blocks of their dtype, while the raw
/// F32 build (`embed_gather_f32`) accepts any positive `ne`.
fn check_embed_row(dtype: infr_core::DType, ne: usize) -> Result<()> {
    if dtype == infr_core::DType::F32 {
        if ne == 0 {
            return Err(be(
                "embed_gather: table row (ne=0) must be positive".to_string()
            ));
        }
        return Ok(());
    }
    let (block_elems, _) = infr_gguf::block_layout(dtype);
    if ne == 0 || !ne.is_multiple_of(32) || !ne.is_multiple_of(block_elems) {
        return Err(be(format!(
            "embed_gather: table row (ne={ne}) is not a nonzero multiple of 32 and a whole number \
             of {dtype:?} blocks ({block_elems})"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod embed_row_tests {
    use super::check_embed_row;
    use infr_core::DType;

    #[test]
    fn an_embedding_row_off_the_kernel_grid_is_refused() {
        // Not a multiple of 32, empty, and 32 wide but short of a Q4_K block.
        for (dtype, ne) in [(DType::F16, 48), (DType::F32, 0), (DType::Q4K, 32)] {
            assert!(check_embed_row(dtype, ne).is_err(), "{dtype:?} ne={ne}");
        }
        for (dtype, ne) in [
            (DType::F32, 12),
            (DType::F32, 16),
            (DType::F16, 64),
            (DType::Q4K, 256),
        ] {
            assert!(check_embed_row(dtype, ne).is_ok(), "{dtype:?} ne={ne}");
        }
    }
}
