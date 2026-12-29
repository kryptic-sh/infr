//! The `Recorder`'s KV-cache stores, quantizers and dequantizes.

use super::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// Cast-copy f32 `src[0..n]` → f16 `dst[off..off+n]`: activations into an f16 GEMM operand, an
    /// f32 KV cache into an f16 scratch, a cross-dtype copy.
    pub fn store_f16(&self, src: &dyn Buffer, dst: &dyn Buffer, n: usize, off: usize) {
        self.store_f16_cast(src, dst, n, off, 0, Rounds::F16)
    }

    /// Row-scaled f32 → f16 cast (`store_f16.comp` `-DROW_SCALE`, `gemm.act_scale = row`): one
    /// workgroup per row (`m` rows of width `k`). Rows whose max magnitude fits in f16
    /// (`<= 65504.0`) or contains a non-finite element cast unchanged with `srow[row] = 1.0`;
    /// louder rows scale by `2^-e` before casting and record `srow[row] = 2^e`.
    pub fn store_f16_row(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        srow: &dyn Buffer,
        m: usize,
        k: usize,
    ) {
        let kern = self.be.kernel_params(
            "store_f16_row",
            crate::kernels::store_f16_row_spv(),
            3,
            8,
            self.wg256_params(),
        );
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(k as u32).to_ne_bytes());
        self.rounds_tail(
            Rounds::ActF16RowScaled,
            Outputs {
                full: 0,
                rounded: 2,
            },
        );
        self.dispatch_wide(
            kern,
            &[Self::vkb(src), Self::vkb(dst), Self::vkb(srow)],
            2,
            &push,
            m as u32,
        );
    }

    /// Maximum-only per-row f16 activation scale (`store_f16.comp` `-DMAX_ONLY`, stem
    /// `row_scale_f16`, `gemm.act_scale = row`): one workgroup per row (`m` rows of width `k`).
    /// Writes `srow[row] = 1.0` when `amax <= 65504.0` or non-finite, else `2^e` with
    /// `e = floor(log2(amax)) - 14`, without writing an f16 activation buffer — for the staged
    /// cooperative-matrix GEMMs that scale activations in their own staging loop.
    pub fn row_scale_f16(&self, src: &dyn Buffer, srow: &dyn Buffer, m: usize, k: usize) {
        let kern = self.be.kernel_params(
            "row_scale_f16",
            crate::kernels::row_scale_f16_spv(),
            2,
            8,
            self.wg256_params(),
        );
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(k as u32).to_ne_bytes());
        self.rounds(Rounds::ActF16RowScaled);
        self.dispatch_wide(kern, &[Self::vkb(src), Self::vkb(srow)], 1, &push, m as u32);
    }

    /// [`Self::store_f16`] into the f16 KV cache, with a SOURCE element offset — the second half
    /// of a KV write that crosses an SWA ring cache's wrap boundary reads the source's tail
    /// (`src[src_off..]`).
    pub fn store_f16_off(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        off: usize,
        src_off: usize,
    ) {
        let kv = om::kv_store(false, infr_core::DType::F16);
        self.store_f16_cast(src, dst, n, off, src_off, kv)
    }

    /// The f32 → f16 cast of [`Self::store_f16`] and [`Self::store_f16_off`], its dispatch marked
    /// as rounding `rounds`.
    fn store_f16_cast(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        off: usize,
        src_off: usize,
        rounds: Rounds,
    ) {
        let k = self
            .be
            .kernel("store_f16", crate::kernels::store_f16_spv(), 2, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(off as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(src_off as u32).to_ne_bytes());
        // [12..16] cap: dyn-only (ring row modulo), zero here.
        self.rounds(rounds);
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// `-DKV_BDA` twin of [`Self::store_f16_off`]: writes the f16 cache at `dst_addr`. `dst` stays
    /// bound at slot 1 as the inert write descriptor keeping the store→read barrier.
    pub fn store_f16_off_at(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        dst_addr: u64,
        n: usize,
        off: usize,
        src_off: usize,
    ) {
        let k = self
            .be
            .kernel("store_f16_bda", crate::kernels::store_f16_bda_spv(), 2, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(off as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(src_off as u32).to_ne_bytes());
        // [12..16] cap: dyn-only, zero here.
        push[16..20].copy_from_slice(&(dst_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((dst_addr >> 32) as u32).to_ne_bytes());
        self.rounds(om::kv_store(false, infr_core::DType::F16));
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// `-DKV_BDA` twin of [`Self::store_f16_dyn`]: writes the f16 cache at `dst_addr` (row from
    /// `params`). `dst` stays bound at slot 2 (inert) for the store→read barrier.
    pub fn store_f16_dyn_at(
        &self,
        src: &dyn Buffer,
        params: &dyn Buffer,
        dst: &dyn Buffer,
        dst_addr: u64,
        n: usize,
        cap_rows: usize,
    ) {
        self.store_f16_dyn_at_impl(src, params, dst, dst_addr, n, cap_rows, false);
    }

    /// `-DSRC_F16 -DKV_BDA` twin of [`Self::store_f16_dyn_at`]: copies an already-f16 source row
    /// into the f16 KV cache at `dst_addr` (row from `params`).
    pub fn store_f16_f16_dyn_at(
        &self,
        src: &dyn Buffer,
        params: &dyn Buffer,
        dst: &dyn Buffer,
        dst_addr: u64,
        n: usize,
        cap_rows: usize,
    ) {
        self.store_f16_dyn_at_impl(src, params, dst, dst_addr, n, cap_rows, true);
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    fn store_f16_dyn_at_impl(
        &self,
        src: &dyn Buffer,
        params: &dyn Buffer,
        dst: &dyn Buffer,
        dst_addr: u64,
        n: usize,
        cap_rows: usize,
        src_f16: bool,
    ) {
        let (name, spv) = if src_f16 {
            (
                "store_f16_f16_dyn_bda",
                crate::kernels::store_f16_f16_dyn_bda_spv(),
            )
        } else {
            ("store_f16_dyn_bda", crate::kernels::store_f16_dyn_bda_spv())
        };
        let k = self.be.kernel(name, spv, 3, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(cap_rows as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(dst_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((dst_addr >> 32) as u32).to_ne_bytes());
        self.rounds(om::kv_store(src_f16, infr_core::DType::F16));
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(params), Self::vkb(dst)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// Quantize `src[src_off..src_off+n]` → the Vulkan planar Q8_0 KV cache at element offset
    /// `off`. `cap` = total cache elements (the scales region begins at byte `cap`). `src_f16`
    /// selects the f16-source variant (the un-fused roped K staging); f32 otherwise (the V
    /// projection). `n`/`off`/`src_off` are block-aligned (KV row width is a multiple of 32);
    /// `src_off` > 0 only for the second half of a write crossing an SWA ring cache's wrap.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn store_q8(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        off: usize,
        cap: usize,
        src_f16: bool,
        src_off: usize,
    ) {
        // #74 (slice 5): BDA-only. `dst` (the planar-Q8 KV cache) is written by device address; it
        // stays bound at slot 1 as an inert descriptor so Recorder::sync keeps the store→read barrier.
        let dst_addr = dst
            .device_addr()
            .expect("store_q8: KV cache dst must have a device address (BufferUsage::KvCache)");
        let (name, spv) = if src_f16 {
            ("store_q8_f16", crate::kernels::store_q8_f16_spv())
        } else {
            ("store_q8", crate::kernels::store_q8_spv())
        };
        let params = self.sg32_params();
        let blocks_per_wg = (params.sg / 32) as usize;
        // Pinned like `quant_q8`: each 32-lane cluster quantizes one 32-element block.
        let k = self.be.kernel_params(name, spv, 2, 24, params);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(off as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(cap as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(src_off as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(dst_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((dst_addr >> 32) as u32).to_ne_bytes());
        // One workgroup per `blocks_per_wg` 32-element blocks.
        self.rounds(om::kv_store(src_f16, infr_core::DType::Q8_0));
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            (n / 32).div_ceil(blocks_per_wg) as u32,
        );
    }

    /// Record-once decode variant of [`Recorder::store_q8`]: the write offset is `p_pos*n` (one KV
    /// row at the token's position), `p_pos` read from the `params` SSBO so the buffer replays.
    pub fn store_q8_dyn(
        &self,
        src: &dyn Buffer,
        params: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        cap: usize,
        src_f16: bool,
    ) {
        // #74 (slice 5): BDA-only. `dst` (the planar-Q8 KV cache) is written by device address; it
        // stays bound at slot 2 as an inert descriptor so Recorder::sync keeps the store→read barrier.
        let dst_addr = dst
            .device_addr()
            .expect("store_q8_dyn: KV cache dst must have a device address (BufferUsage::KvCache)");
        let (name, spv) = if src_f16 {
            ("store_q8_f16_dyn", crate::kernels::store_q8_f16_dyn_spv())
        } else {
            ("store_q8_dyn", crate::kernels::store_q8_dyn_spv())
        };
        let k_params = self.sg32_params();
        let blocks_per_wg = (k_params.sg / 32) as usize;
        let k = self.be.kernel_params(name, spv, 3, 24, k_params);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        // [4..8] off: unused (from params). [12..16] src_off: always 0 here (a single decode row
        // never crosses the ring wrap). The kernel derives the ring row capacity from cap/n.
        push[8..12].copy_from_slice(&(cap as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(dst_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((dst_addr >> 32) as u32).to_ne_bytes());
        self.rounds(om::kv_store(src_f16, infr_core::DType::Q8_0));
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(params), Self::vkb(dst)],
            1,
            &push,
            (n / 32).div_ceil(blocks_per_wg) as u32,
        );
    }

    /// Expand `n` elements of the planar Q8_0 cache → an f16 buffer (dequant the KV prefix so the
    /// f16 flash / non-FA prefill kernels can read it; the persistent cache stays Q8). `cap` = total
    /// cache elements (the planar scales region base).
    pub fn dequant_q8_f16(&self, src: &dyn Buffer, dst: &dyn Buffer, n: usize, cap: usize) {
        // #74 (slice 5): BDA-only. `src` (the planar-Q8 KV cache) is read by device address; it stays
        // bound at slot 0 as an inert descriptor so Recorder::sync keeps the store→dequant-read barrier.
        let src_addr = src.device_addr().expect(
            "dequant_q8_f16: KV cache src must have a device address (BufferUsage::KvCache)",
        );
        let k = self.be.kernel(
            "dequant_q8_f16",
            crate::kernels::dequant_q8_f16_spv(),
            2,
            16,
        );
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(cap as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(src_addr as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&((src_addr >> 32) as u32).to_ne_bytes());
        self.rounds(Rounds::KvDequantF16);
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// Quantize `src[0..n]` → the standard GGUF-block KV cache of `dt` at element offset `off` (one
    /// thread per 32-block). `src_f16` = f16 source (roped K); f32 otherwise (V).
    pub fn quant_kv(
        &self,
        dt: infr_core::DType,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        off: usize,
        src_f16: bool,
    ) {
        // #74 (slice 5): BDA-only. `dst` (the GGUF-block KV cache) is written by device address; it
        // stays bound at slot 1 as an inert descriptor so Recorder::sync keeps the store→read barrier.
        let dst_addr = dst
            .device_addr()
            .expect("quant_kv: KV cache dst must have a device address (BufferUsage::KvCache)");
        let (name, spv) = crate::kernels::quant_kv_kernel(dt, src_f16);
        let k = self.be.kernel(name, spv, 2, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(off as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(dst_addr as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&((dst_addr >> 32) as u32).to_ne_bytes());
        self.rounds(om::kv_store(src_f16, dt));
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            ((n / 32) as u32).div_ceil(64),
        );
    }

    /// Record-once decode (`-DUSE_PARAMS`) variant of [`Recorder::quant_kv`]: writes one KV row
    /// (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, or `IQ4_NL`) at `p_pos` (wrapped modulo `cap_rows` when
    /// non-zero) read from `params`. `dst` is written by device address and stays bound at slot 2
    /// for hazard tracking.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding, dtype, and push constant"
    )]
    pub fn quant_kv_dyn(
        &self,
        dt: infr_core::DType,
        src: &dyn Buffer,
        params: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        cap_rows: usize,
        src_f16: bool,
    ) {
        let dst_addr = dst
            .device_addr()
            .expect("quant_kv_dyn: KV cache dst must have a device address (BufferUsage::KvCache)");
        let (name, spv) = crate::kernels::quant_kv_dyn_kernel(dt, src_f16);
        let k = self.be.kernel(name, spv, 3, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(cap_rows as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(dst_addr as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&((dst_addr >> 32) as u32).to_ne_bytes());
        self.rounds(om::kv_store(src_f16, dt));
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(params), Self::vkb(dst)],
            1,
            &push,
            ((n / 32) as u32).div_ceil(64),
        );
    }

    /// Quantize `src[0..n]` → a TurboQuant KV cache of `dt` at element offset `off` (one thread per
    /// 128-block: L2-norm + WHT + centroid). `src_f16` = f16 K source; f32 V otherwise.
    pub fn quant_turbo(
        &self,
        dt: infr_core::DType,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        off: usize,
        src_f16: bool,
    ) {
        let (name, spv) = crate::kernels::quant_turbo_kernel(dt, src_f16);
        let k = self.be.kernel(name, spv, 2, 8);
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(off as u32).to_ne_bytes());
        self.rounds(om::kv_store(src_f16, dt));
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            ((n / 128) as u32).div_ceil(64),
        );
    }

    /// Expand `n` elements of a TurboQuant KV cache of `dt` → an f16 buffer (unpack + inverse WHT).
    /// One thread per 128-block.
    pub fn dequant_turbo_f16(
        &self,
        dt: infr_core::DType,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
    ) {
        let (name, spv) = crate::kernels::dequant_turbo_kernel(dt);
        let k = self.be.kernel(name, spv, 2, 4);
        let mut push = [0u8; 4];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        self.rounds(Rounds::KvDequantF16);
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            ((n / 128) as u32).div_ceil(64),
        );
    }

    /// Cast-store `src[0..n]` → a DENSE KV cache of `dst_dt` (F32/Bf16) at element offset `off`.
    /// `src_f16` = f16 source (roped K); f32 otherwise (V). One thread per element.
    pub fn store_kv_dense(
        &self,
        dst_dt: infr_core::DType,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        off: usize,
        src_f16: bool,
    ) {
        // #74 (slice 5): BDA-only. `dst` (the dense KV cache) is written by device address; it stays
        // bound at slot 1 as an inert descriptor so Recorder::sync keeps the store→read barrier.
        let dst_addr = dst.device_addr().expect(
            "store_kv_dense: KV cache dst must have a device address (BufferUsage::KvCache)",
        );
        let (name, spv) = crate::kernels::store_kv_dense_kernel(dst_dt, src_f16);
        let k = self.be.kernel(name, spv, 2, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(off as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(dst_addr as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&((dst_addr >> 32) as u32).to_ne_bytes());
        self.rounds(om::kv_store(src_f16, dst_dt));
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// Record-once decode (`-DUSE_PARAMS`) variant of [`Recorder::store_kv_dense`]: writes one KV
    /// row (`F32` or `Bf16`) at `p_pos` (wrapped modulo `cap_rows` when non-zero) read from
    /// `params`. `dst` is written by device address and stays bound at slot 2 for hazard tracking.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding, dtype, and push constant"
    )]
    pub fn store_kv_dense_dyn(
        &self,
        dst_dt: infr_core::DType,
        src: &dyn Buffer,
        params: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        cap_rows: usize,
        src_f16: bool,
    ) {
        let dst_addr = dst.device_addr().expect(
            "store_kv_dense_dyn: KV cache dst must have a device address (BufferUsage::KvCache)",
        );
        let (name, spv) = crate::kernels::store_kv_dense_dyn_kernel(dst_dt, src_f16);
        let k = self.be.kernel(name, spv, 3, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(cap_rows as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(dst_addr as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&((dst_addr >> 32) as u32).to_ne_bytes());
        self.rounds(om::kv_store(src_f16, dst_dt));
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(params), Self::vkb(dst)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// Expand `n` elements of a standard-GGUF-block KV cache of `dt` → an f16 buffer (reuses the
    /// native_decode `dq()`), so the f16 attention can read a quantized KV prefix. One thread/element.
    pub fn dequant_kv_f16(
        &self,
        dt: infr_core::DType,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
    ) {
        // #74 (slice 5): BDA-only. `src` (the GGUF-block KV cache) is read by device address; it stays
        // bound at slot 0 as an inert descriptor so Recorder::sync keeps the store→dequant-read barrier.
        let src_addr = src.device_addr().expect(
            "dequant_kv_f16: KV cache src must have a device address (BufferUsage::KvCache)",
        );
        let (name, spv) = crate::kernels::dequant_kv_kernel(dt);
        let k = self.be.kernel(name, spv, 2, 12);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(src_addr as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&((src_addr >> 32) as u32).to_ne_bytes());
        self.rounds(Rounds::KvDequantF16);
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// Cast-copy f32 `src[0..n]` → f16 `dst[row*n..]` (one KV row at position pos from `params`;
    /// `cap_rows` = the cache's row capacity, so an SWA ring cache writes row `pos % cap_rows` —
    /// identity on a full-context cache).
    pub fn store_f16_dyn(
        &self,
        src: &dyn Buffer,
        params: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        cap_rows: usize,
    ) {
        self.store_f16_dyn_impl(src, params, dst, n, cap_rows, false);
    }

    /// `-DSRC_F16` twin of [`Self::store_f16_dyn`]: copies an already-f16 source row into the f16
    /// KV cache at row `pos % cap_rows` from `params`.
    pub fn store_f16_f16_dyn(
        &self,
        src: &dyn Buffer,
        params: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        cap_rows: usize,
    ) {
        self.store_f16_dyn_impl(src, params, dst, n, cap_rows, true);
    }

    fn store_f16_dyn_impl(
        &self,
        src: &dyn Buffer,
        params: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        cap_rows: usize,
        src_f16: bool,
    ) {
        let (name, spv) = if src_f16 {
            ("store_f16_f16_dyn", crate::kernels::store_f16_f16_dyn_spv())
        } else {
            ("store_f16_dyn", crate::kernels::store_f16_dyn_spv())
        };
        let k = self.be.kernel(name, spv, 3, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        // [4..8] off: unused (computed as (pos % cap)*n from params). [8..12] src_off: 0.
        push[12..16].copy_from_slice(&(cap_rows as u32).to_ne_bytes());
        self.rounds(om::kv_store(src_f16, infr_core::DType::F16));
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(params), Self::vkb(dst)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }
    /// Strided/bias-prologue f32→f16 store (bound), used by fused-QKV V direct writes and Qwen2 V.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn store_f16_addressed(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        bias: Option<&dyn Buffer>,
        n: usize,
        off: usize,
        src_off: usize,
        src_stride: usize,
        row_width: usize,
    ) {
        let name = if bias.is_some() {
            "store_f16_bias"
        } else {
            "store_f16_strided"
        };
        let spv = if bias.is_some() {
            crate::kernels::store_f16_bias_spv()
        } else {
            crate::kernels::store_f16_strided_spv()
        };
        let k = self
            .be
            .kernel(name, spv, 2 + usize::from(bias.is_some()), 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(off as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(src_off as u32).to_ne_bytes());
        // [12..16] cap: dyn-only, zero here.
        push[16..20].copy_from_slice(&(src_stride as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(row_width as u32).to_ne_bytes());
        let mut bind: Vec<&dyn Buffer> = vec![src];
        if let Some(b) = bias {
            bind.push(b);
        }
        bind.push(dst);
        self.rounds(Rounds::F16);
        self.dispatch_wide(
            k,
            &bind.iter().map(|b| Self::vkb(*b)).collect::<Vec<_>>(),
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// BDA variant of [`Self::store_f16_addressed`].
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn store_f16_addressed_at(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        dst_addr: u64,
        bias: Option<&dyn Buffer>,
        n: usize,
        off: usize,
        src_off: usize,
        src_stride: usize,
        row_width: usize,
    ) {
        let name = if bias.is_some() {
            "store_f16_bias_bda"
        } else {
            "store_f16_strided_bda"
        };
        let spv = if bias.is_some() {
            crate::kernels::store_f16_bias_bda_spv()
        } else {
            crate::kernels::store_f16_strided_bda_spv()
        };
        let k = self
            .be
            .kernel(name, spv, 2 + usize::from(bias.is_some()), 32);
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(off as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(src_off as u32).to_ne_bytes());
        // [12..16] cap: dyn-only, zero here.
        push[16..20].copy_from_slice(&(src_stride as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(row_width as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(dst_addr as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&((dst_addr >> 32) as u32).to_ne_bytes());
        let mut bind: Vec<&dyn Buffer> = vec![src];
        if let Some(b) = bias {
            bind.push(b);
        }
        bind.push(dst);
        self.rounds(om::kv_store(false, infr_core::DType::F16));
        self.dispatch_wide(
            k,
            &bind.iter().map(|b| Self::vkb(*b)).collect::<Vec<_>>(),
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// Dynamic record-once strided/bias f32→f16 store (bound or BDA cache).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn store_f16_addressed_dyn(
        &self,
        src: &dyn Buffer,
        params: &dyn Buffer,
        dst: &dyn Buffer,
        dst_addr: Option<u64>,
        bias: Option<&dyn Buffer>,
        n: usize,
        cap_rows: usize,
        src_off: usize,
        src_stride: usize,
        row_width: usize,
    ) {
        let (name, spv, size): (&'static str, &'static [u32], usize) =
            match (bias.is_some(), dst_addr.is_some()) {
                (true, true) => (
                    "store_f16_dyn_bias_bda",
                    crate::kernels::store_f16_dyn_bias_bda_spv(),
                    32,
                ),
                (true, false) => (
                    "store_f16_dyn_bias",
                    crate::kernels::store_f16_dyn_bias_spv(),
                    24,
                ),
                (false, true) => (
                    "store_f16_dyn_strided_bda",
                    crate::kernels::store_f16_dyn_strided_bda_spv(),
                    32,
                ),
                (false, false) => (
                    "store_f16_dyn_strided",
                    crate::kernels::store_f16_dyn_strided_spv(),
                    24,
                ),
            };
        let k = self
            .be
            .kernel(name, spv, 3 + usize::from(bias.is_some()), size as u32);
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(src_off as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(cap_rows as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(src_stride as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(row_width as u32).to_ne_bytes());
        if let Some(a) = dst_addr {
            push[24..28].copy_from_slice(&(a as u32).to_ne_bytes());
            push[28..32].copy_from_slice(&((a >> 32) as u32).to_ne_bytes());
        }
        let mut bind: Vec<&dyn Buffer> = vec![src, params];
        if let Some(b) = bias {
            bind.push(b);
        }
        bind.push(dst);
        self.rounds(om::kv_store(false, infr_core::DType::F16));
        self.dispatch_wide(
            k,
            &bind.iter().map(|b| Self::vkb(*b)).collect::<Vec<_>>(),
            1,
            &push[..size],
            (n as u32).div_ceil(64),
        );
    }

    /// Strided/bias-prologue planar-Q8 store from f32 source (static).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn store_q8_addressed(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        bias: Option<&dyn Buffer>,
        n: usize,
        off: usize,
        cap: usize,
        src_off: usize,
        src_stride: usize,
        row_width: usize,
    ) {
        let dst_addr = dst
            .device_addr()
            .expect("store_q8_addressed: KV cache needs a device address");
        let (name, spv) = if bias.is_some() {
            ("store_q8_bias", crate::kernels::store_q8_bias_spv())
        } else {
            ("store_q8_strided", crate::kernels::store_q8_strided_spv())
        };
        let k_params = self.sg32_params();
        let blocks_per_wg = (k_params.sg / 32) as usize;
        let k = self
            .be
            .kernel_params(name, spv, 2 + usize::from(bias.is_some()), 32, k_params);
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(off as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(cap as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(src_off as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(src_stride as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(row_width as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(dst_addr as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&((dst_addr >> 32) as u32).to_ne_bytes());
        let mut bind: Vec<&dyn Buffer> = vec![src];
        if let Some(b) = bias {
            bind.push(b);
        }
        bind.push(dst);
        self.rounds(om::kv_store(false, infr_core::DType::Q8_0));
        self.dispatch_wide(
            k,
            &bind.iter().map(|b| Self::vkb(*b)).collect::<Vec<_>>(),
            1,
            &push,
            (n / 32).div_ceil(blocks_per_wg) as u32,
        );
    }

    /// Dynamic record-once strided/bias planar-Q8 store from f32 source.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn store_q8_addressed_dyn(
        &self,
        src: &dyn Buffer,
        params: &dyn Buffer,
        dst: &dyn Buffer,
        bias: Option<&dyn Buffer>,
        n: usize,
        cap: usize,
        src_off: usize,
        src_stride: usize,
        row_width: usize,
    ) {
        let dst_addr = dst
            .device_addr()
            .expect("store_q8_addressed_dyn: KV cache needs a device address");
        let (name, spv) = if bias.is_some() {
            ("store_q8_dyn_bias", crate::kernels::store_q8_dyn_bias_spv())
        } else {
            (
                "store_q8_dyn_strided",
                crate::kernels::store_q8_dyn_strided_spv(),
            )
        };
        let k_params = self.sg32_params();
        let blocks_per_wg = (k_params.sg / 32) as usize;
        let k = self
            .be
            .kernel_params(name, spv, 3 + usize::from(bias.is_some()), 32, k_params);
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(cap as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(src_off as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(src_stride as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(row_width as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(dst_addr as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&((dst_addr >> 32) as u32).to_ne_bytes());
        let mut bind: Vec<&dyn Buffer> = vec![src, params];
        if let Some(b) = bias {
            bind.push(b);
        }
        bind.push(dst);
        self.rounds(om::kv_store(false, infr_core::DType::Q8_0));
        self.dispatch_wide(
            k,
            &bind.iter().map(|b| Self::vkb(*b)).collect::<Vec<_>>(),
            1,
            &push,
            (n / 32).div_ceil(blocks_per_wg) as u32,
        );
    }
}
