//! The `Recorder`'s matrix multiplies: the native-block, K-quant, int8 and fp8 GEMMs for prefill
//! and batched rows, their split-K and chunked forms, and the f8 repack and quantize helpers.

use super::*;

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
    /// `gemm_proj.comp`'s STREAMED doc). Same arena-by-address convention as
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
        let name = gemm_proj_kernel(self.tuning(), m, n);
        let (spv, tiles_n) = match name {
            "gemm_proj_warp" => (crate::gemm::gemm_proj_warp_spv(), n / 256),
            "gemm_proj_warp_fa" => (crate::gemm::gemm_proj_warp_fa_spv(), n / 256),
            "gemm_proj" => (crate::gemm::gemm_proj_spv(), n / 64),
            "gemm_proj_fa" => (crate::gemm::gemm_proj_fa_spv(), n / 64),
            other => unreachable!("gemm_proj_kernel named `{other}`"),
        };
        self.label_gemm(name, m, k, n);
        let kern = self.be.kernel_sg(name, spv, 3, 20, 32);
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let groups = (m.div_ceil(64) * tiles_n) as u32; // both kernels use BM=64
        self.math(om::f16_operand(infr_core::DType::F16));
        self.dispatch(
            kern,
            &[Self::vkb(a), Self::vkb(a), Self::vkb(c)],
            1,
            &push,
            groups,
        );
    }

    /// Native-block projection GEMM `c = a · Wᵀ` for prefill: raw GGUF blocks dequantized in-shader
    /// during coopmat tiled staging (decode-once per weight element, reused across the 64-row tile).
    /// `c` is allocated `ceil(m/64)*64` rows. Requires `n%64==0`, `k%32==0`.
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
    #[allow(clippy::too_many_arguments)]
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
        // Large-warptile variant (8-warp BM=64×BN=256): 4× the math per staged A-row / decoded
        // W-column vs the 64×64 tile, and the extra warps hide the dequant latency. Needs k%32;
        // only the hot formats are compiled — everything else stays on the 64×64 kernel.
        // Tile pick: the wide BN=256 tile when its grid fills the device, else the NARROW BN=128
        // tile (same per-thread math, 2× the workgroups) — n=1024/2048 GEMMs underfilled a 96-wg
        // part at 5-9 TFLOPS with the wide tile. INFR_NO_GEMM_WARP forces the 64×64 tile (A/B).
        // Empirically the wide tile only wins once its own grid saturates (~2× device capacity).
        let use_wide = gemm_warp_use_wide_off(self.tuning(), m, n);
        // `Some(bn)` selects a warptile (BN=256 wide or BN=128 narrow) for `dtype`; `None` falls
        // back to the 64×64 kernel. The getters report tile availability only — weights are read by
        // 64-bit address via the `_streamed` twin below, so no resident SPV is loaded here.
        let warp = if k.is_multiple_of(32) && self.vk().gemm_warp {
            if use_wide {
                crate::gemm::native_gemm_warp_kernel_name(dtype).map(|_| 256usize)
            } else if n.is_multiple_of(128) && k.is_multiple_of(64) {
                // The narrow tile's k-stage is 64 wide with no tail guard.
                crate::gemm::native_gemm_warp_n128_kernel_name(dtype).map(|_| 128usize)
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
            (Some(256), infr_core::DType::Q4K) => "native_gemm_warp_q4k",
            (Some(256), infr_core::DType::Q5K) => "native_gemm_warp_q5k",
            (Some(256), infr_core::DType::Q6K) => "native_gemm_warp_q6k",
            (Some(256), infr_core::DType::Q8_0) => "native_gemm_warp_q8_0",
            (Some(_), infr_core::DType::Bf16) => "native_gemm_warp_bf16_n128",
            (Some(_), infr_core::DType::Q3K) => "native_gemm_warp_q3k_n128",
            (Some(_), infr_core::DType::Q5_0) => "native_gemm_warp_q5_0_n128",
            (Some(_), infr_core::DType::Q5_1) => "native_gemm_warp_q5_1_n128",
            (Some(_), infr_core::DType::Iq4Nl) => "native_gemm_warp_iq4nl_n128",
            (Some(_), infr_core::DType::Iq4Xs) => "native_gemm_warp_iq4xs_n128",
            (Some(_), infr_core::DType::Q2K) => "native_gemm_warp_q2k_n128",
            (Some(_), infr_core::DType::Q4_0) => "native_gemm_warp_q4_0_n128",
            (Some(_), infr_core::DType::Q4K) => "native_gemm_warp_q4k_n128",
            (Some(_), infr_core::DType::Q5K) => "native_gemm_warp_q5k_n128",
            (Some(_), infr_core::DType::Q6K) => "native_gemm_warp_q6k_n128",
            (Some(_), infr_core::DType::Q8_0) => "native_gemm_warp_q8_0_n128",
            _ => crate::linear::native_gemm_kernel_name(dtype),
        };
        let name = crate::gemm::native_gemm_routed_name(name, self.tuning().gemm_coopmat_fresh_acc);
        self.label_gemm(name, m, k, n);
        // The weight is read by its 64-bit address (`w_addr`): the SAME tile the name pick chose,
        // arena base appended to the push, `a` bound as the binding-1 filler (the kernel reads the
        // weight by address, never an SSBO — the arena is NEVER bound as a descriptor).
        let (kname, kspv) = crate::gemm::native_gemm_spv(name);
        let push_size: u32 = 24;
        let kern = self.be.kernel_sg(kname, kspv, 3, push_size, 32);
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
        self.math(om::f16_operand(dtype));
        self.dispatch(
            kern,
            &[Self::vkb(a), Self::vkb(a), Self::vkb(c)],
            1,
            &push[..push_size as usize],
            groups,
        );
    }

    /// 8x8x16-fragment coopmat warptile GEMM (`_cm8` builds — Intel Arc/ANV XMX). One fixed tile:
    /// NARROW_N+BM32 (BM=32, BN=128, BK=64) with CM_M=CM_N=8 fragments, 128 threads pinned at
    /// subgroup size 16 (XMX/DPAS is SIMD16-native; 8 subgroups keep the kernel's 8-warp index
    /// math). Caller (the adapter's `cm8_ok` gate) guarantees: the device's selected f16 coopmat
    /// shape is 8x8x16 (`caps.f16_coopmat_8x8()` — never true on RADV), n%128==0, k%64==0, and
    /// the `_cm8` SPIR-V exists for `dtype`. No wide/split-K/A_GLOBAL variants yet — this is the
    /// minimal plumbing-proof tier; widen after the first A770/B580 A/B reports.
    #[allow(clippy::too_many_arguments)]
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
        let (name, spv) = crate::gemm::native_gemm_warp_cm8_build_spv(dtype).expect("cm8 GEMM spv");
        self.label_gemm(name, m, k, n);
        let kern = self.be.kernel_sg(name, spv, 3, 16, 16);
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
        self.dispatch(
            kern,
            &[Self::vkb(a), Self::vkb(w), Self::vkb(c)],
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
    #[allow(clippy::too_many_arguments)]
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
        let bm16 = bm16
            .then(|| crate::gemm::native_gemm_warp_n128_ag_bm16_kernel_name(dtype))
            .flatten();
        let bm32 = small_bm
            .then(|| crate::gemm::native_gemm_warp_n128_ag_bm32_kernel_name(dtype))
            .flatten();
        // Resident A_GLOBAL tile NAME the `_streamed` twin keys off — the weight is read by 64-bit
        // address, so nothing binds a resident SSBO; the getters report the tile name/availability.
        assert!(
            use_wide || k.is_multiple_of(64),
            "matmul_native_f16a: the narrow tile stages k 64 at a time (got k={k})"
        );
        let (name, bn, bm): (&str, usize, usize) = if use_wide {
            (
                crate::gemm::native_gemm_warp_ag_kernel_name(dtype).expect("ag name"),
                256,
                64,
            )
        } else if let Some(name) = bm16 {
            (name, 128, 16)
        } else if let Some(name) = bm32 {
            (name, 128, 32)
        } else {
            (
                crate::gemm::native_gemm_warp_n128_ag_kernel_name(dtype).expect("ag n128 name"),
                128,
                64,
            )
        };
        let name = crate::gemm::native_gemm_routed_name(name, self.tuning().gemm_coopmat_fresh_acc);
        self.label_gemm(name, m, k, n);
        // Weight read by its 64-bit address (`w_addr`): the picked A_GLOBAL tile, arena base
        // appended to the push, `a16` doubles as the binding-1 filler.
        let (kname, kspv) = crate::gemm::native_gemm_spv(name);
        let push_size: u32 = 24;
        let kern = self.be.kernel_sg(kname, kspv, 3, push_size, 32);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(w_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((w_addr >> 32) as u32).to_ne_bytes());
        let groups = (m.div_ceil(bm) * (n / bn)) as u32;
        self.tag_gemm(crate::work::Family::Matrix, m, k, n);
        self.math(om::f16_operand(dtype));
        self.dispatch(
            kern,
            &[Self::vkb(a16), Self::vkb(a16), Self::vkb(c)],
            1,
            &push[..push_size as usize],
            groups,
        );
    }

    /// [`matmul_native_f16a`](Self::matmul_native_f16a) with f32 activations read directly — no
    /// separate `store_f16` pass. The `_direct` kernel variants stage f32→f16 to As shared memory
    /// and coopMatLoad from there. Same tile shapes as the n128_ag family (BM=64/32/16, BN=128,
    /// BK=64). Requires `n%128==0`, `k%64==0`, and that the `_direct` SPIR-V exists for `dtype`
    /// (`native_gemm_warp_n128_direct_kernel_name(dtype).is_some()`). Numerics: the f32→f16 cast
    /// is the same rounding the old `store_f16` pass did, so the GEMM is bit-identical to the
    /// store_f16 + n128_ag path.
    #[allow(clippy::too_many_arguments)]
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
        // Same tile-selection as the A_GLOBAL path: n128 always (wide_grid gate irrelevant here —
        // the _direct variants are only n128, and wide_grid≥128 never fires at the m these hit).
        let (_use_wide, small_bm, bm16) = gemm_warp_tile_choice(self.tuning(), m, n);
        let bm16 = bm16
            .then(|| crate::gemm::native_gemm_warp_n128_direct_bm16_kernel_name(dtype))
            .flatten();
        let bm32 = small_bm
            .then(|| crate::gemm::native_gemm_warp_n128_direct_bm32_kernel_name(dtype))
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
                crate::gemm::native_gemm_warp_n128_direct_kernel_name(dtype)
                    .expect("_direct kernel name"),
                64,
            )
        };
        let name = crate::gemm::native_gemm_routed_name(name, self.tuning().gemm_coopmat_fresh_acc);
        self.label_gemm(name, m, k, n);
        let (kname, kspv) = crate::gemm::native_gemm_spv(name);
        let push_size: u32 = 24;
        let kern = self.be.kernel_sg(kname, kspv, 3, push_size, 32);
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
        self.dispatch(
            kern,
            // Binding 0 is the f32 activation buffer; binding 1 filler bound to a (inert, the
            // weight is read by device address); binding 2 is the output.
            &[Self::vkb(a), Self::vkb(a), Self::vkb(c)],
            1,
            &push[..push_size as usize],
            groups,
        );
    }

    /// SPLIT-K narrow-warptile GEMM: `splits` k-partials into `partials` ([splits, mpad, n] f32),
    /// then the deterministic fixed-order reduce into `c`. The occupancy fix for narrow-n GEMMs
    /// with deep k (o/down projections: n = n_embd, k = 2-3·n_embd — 64 workgroups on a 96-wg
    /// part with the plain tile). Requires n%128==0, k%64==0; caller sizes `partials` to
    /// `splits · ceil(m/64)·64 · n · 4` bytes. `a_is_f16`: A is the caller's f16 cast-copy
    /// (padded rows) and the A_GLOBAL tile is used — see [`matmul_native_f16a`](Self::matmul_native_f16a).
    #[allow(clippy::too_many_arguments)]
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
            crate::gemm::native_gemm_warp_sk_ag_kernel_name(dtype).expect("split-k ag name")
        } else {
            crate::gemm::native_gemm_warp_sk_kernel_name(dtype).expect("split-k name")
        };
        let name = crate::gemm::native_gemm_routed_name(name, self.tuning().gemm_coopmat_fresh_acc);
        self.label_gemm(name, m, k, n);
        // Weight read by its 64-bit address (`w_addr`): the picked split-K tile, arena base
        // appended AFTER the splits/mpad fields, `a` doubles as the binding-1 filler.
        let (kname, kspv) = crate::gemm::native_gemm_spv(name);
        let push_size: u32 = 32;
        let mpad = m.div_ceil(64) * 64;
        let kern = self.be.kernel_sg(kname, kspv, 3, push_size, 32);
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
        self.math(om::f16_operand(dtype));
        self.dispatch(
            kern,
            &[Self::vkb(a), Self::vkb(a), Self::vkb(partials)],
            1,
            &push[..push_size as usize],
            groups,
        );
        // reduce: out[i] = Σ_s partials[s·plane + i]
        self.label_gemm("splitk_reduce", m, k, n);
        let rk = self
            .be
            .kernel("splitk_reduce", crate::gemm::splitk_reduce_spv(), 2, 12);
        let n_elems = mpad * n;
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

    /// Tiled Q4_K dp4a (mmq) GEMM for a stacked expert: `c = qa·W[w_base]ᵀ` using hardware int8
    /// dot-product (activations pre-quantized via `quant_q8`). `c` is `ceil(m/64)*64` rows. Faster
    /// than the coopmat-f16 `matmul_native` for u4 weights (the dense path's default for u4).
    #[allow(clippy::too_many_arguments)]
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
        assert_native_k("matmul_mmq_q4k", k);
        self.label_gemm("native_gemm_mmq_q4k", m, k, n);
        let kern = self.be.kernel(
            "native_gemm_mmq_q4k",
            crate::gemm::native_gemm_mmq_q4k_spv(),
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

    /// Packed-int8-dot prefill GEMM for a K-quant weight (`native_gemm_dp4a_kq.comp`), the
    /// non-coopmat tier's K-quant arm: `c[m, n] = qa·Wᵀ` with `qa`/`dact`/`sact` from
    /// [`Self::quant_q8`] and the weight read by its 64-bit device address `w_addr` from element
    /// `w_base`. Writes only the `m` real rows of `c`; the shape contract is asserted here.
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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

    #[allow(clippy::too_many_arguments)]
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
            None => crate::gemm::native_gemm_dp4a_kq_spv(dtype),
            Some(_) => crate::gemm::native_gemm_dp4a_kq_lo_spv(dtype),
        }
        .unwrap_or_else(|| panic!("matmul_dp4a_kq: no dp4a K-quant build for {dtype:?}"));
        let tile = crate::gemm::DP4A_KQ_TILE;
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
    /// `IQ4_NL`, `IQ4_XS`, `Q8_0`, `Q4_0` or `Q4_1` weight
    /// (`native_gemm_i8cm_kq.comp`): `c[m, n] = qa·Wᵀ` with `qa`/`dact`/`sact` from
    /// [`Self::quant_q8`] and the weight read by its 64-bit device address `w_addr` from element
    /// `w_base`. Writes only the `m` real rows of `c`. The adapter dispatches it only once the
    /// accumulator-layout probe has recognised this device's layout
    /// (`VulkanBackend::i8cm_kq_ready`), which picks the build; the shape contract is asserted
    /// here.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matmul_i8cm_kq(
        &self,
        dtype: infr_core::DType,
        tile: crate::gemm::I8cmTile,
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
        let (name, spv) =
            crate::gemm::native_gemm_i8cm_kq_spv(dtype, tile, self.be.i8cm_build_layout())
                .unwrap_or_else(|| panic!("matmul_i8cm_kq: no int8 coopmat build for {dtype:?}"));
        let block_align = match dtype {
            infr_core::DType::Q8_0
            | infr_core::DType::Q4_0
            | infr_core::DType::Q4_1
            | infr_core::DType::Iq4Nl => 32,
            infr_core::DType::Q2_0 => 64,
            infr_core::DType::Pq2_0 => 128,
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
            crate::gemm::I8cmTile::L => crate::I8cmKqEvent::LargeTile,
            crate::gemm::I8cmTile::M => crate::I8cmKqEvent::MediumTile,
        });
        let kern = self.be.kernel_sg(name, spv, 4, 24, 32);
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
        self.dispatch(
            kern,
            &[
                Self::vkb(qa),
                Self::vkb(dact),
                Self::vkb(sact),
                Self::vkb(c),
            ],
            1,
            &push,
            groups,
        );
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
    #[allow(clippy::too_many_arguments)]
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
        assert_native_k("matmul_i8cm_q8_0", k);
        let (name, spv) = crate::gemm::native_gemm_i8cm_q8_0_spv(self.be.i8cm_build_layout());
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
    #[allow(clippy::too_many_arguments)]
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
        assert_native_k("matmul_i8cm_q8_0_at", k);
        let (name, spv) =
            crate::gemm::native_gemm_i8cm_q8_0_streamed_spv(self.be.i8cm_build_layout());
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
    #[allow(clippy::too_many_arguments)]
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
        assert_native_k("matmul_i8cm_q8_0_rowscale", k);
        let (name, spv) =
            crate::gemm::native_gemm_i8cm_q8_0_rowscale_spv(self.be.i8cm_build_layout());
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
    #[allow(clippy::too_many_arguments)]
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
                crate::gemm::native_gemm_f8cm_cm2_q8_0_spv(),
                256,
            ),
            (true, false) => (
                "native_gemm_f8cm_cm2_q8_0_n128",
                crate::gemm::native_gemm_f8cm_cm2_q8_0_n128_spv(),
                128,
            ),
            (false, true) => (
                "native_gemm_f8cm_q8_0",
                crate::gemm::native_gemm_f8cm_q8_0_spv(),
                256,
            ),
            (false, false) => (
                "native_gemm_f8cm_q8_0_n128",
                crate::gemm::native_gemm_f8cm_q8_0_n128_spv(),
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
    #[allow(clippy::too_many_arguments)]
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
                crate::gemm::native_gemm_warp_bf16cm_spv(),
                256,
            )
        } else {
            (
                "native_gemm_warp_bf16cm_n128",
                crate::gemm::native_gemm_warp_bf16cm_n128_spv(),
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
    #[allow(clippy::too_many_arguments)]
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
                crate::gemm::native_gemm_f8cm_q8_0_prepack_spv(),
                256,
            )
        } else {
            (
                "native_gemm_f8cm_q8_0_prepack_n128",
                crate::gemm::native_gemm_f8cm_q8_0_prepack_n128_spv(),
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
        let kern = self
            .be
            .kernel("repack_q8_to_f8", crate::gemm::repack_q8_to_f8_spv(), 2, 12);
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
    #[allow(clippy::too_many_arguments)]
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
            crate::gemm::repack_q8_to_f8_streamed_spv(),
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
        let kq = self
            .be
            .kernel_sg("quant_f8_row", crate::gemm::quant_f8_row_spv(), 3, 8, 32);
        let mut p = [0u8; 8];
        p[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        p[4..8].copy_from_slice(&(k as u32).to_ne_bytes());
        self.rounds(Rounds::ActFp8);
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
        let (name, spv) = crate::gemm::quant_q8_row_build_spv(self.sg16());
        let kq = self.be.kernel_sg(name, spv, 3, 8, self.sgp());
        let mut p = [0u8; 8];
        p[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        p[4..8].copy_from_slice(&(k as u32).to_ne_bytes());
        self.rounds(Rounds::ActInt8(Q8_ROW));
        self.dispatch(
            kq,
            &[Self::vkb(a), Self::vkb(qa), Self::vkb(dact_row)],
            2,
            &p,
            m as u32,
        );
    }

    /// Tiled Q6_K dp4a (mmq) GEMM for a stacked expert (the MoE down projection): `c = qa·W[w_base]ᵀ`
    /// using hardware int8 dot-product (activations pre-quantized via `quant_q8`; the per-block sum is
    /// unused — Q6_K is symmetric, no min). `c` is `ceil(m/64)*64` rows. Faster than the coopmat-f16
    /// `matmul_native` for u6 weights. Requires `n%64`, and `k%256` so every weight row starts on a
    /// Q6_K superblock (the shader addresses rows by whole 210-byte blocks); `assert_native_k`
    /// enforces only `k%32`, which every Q6_K tensor's `k%256` satisfies.
    #[allow(clippy::too_many_arguments)]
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
        assert_native_k("matmul_mmq_q6k", k);
        self.label_gemm("native_gemm_mmq_q6k", m, k, n);
        let kern = self.be.kernel(
            "native_gemm_mmq_q6k",
            crate::gemm::native_gemm_mmq_q6k_spv(),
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
    /// dtype's `-DACT_LO` tile (`crate::gemm::native_gemm_mmq_lo_spv`), which dots both codes
    /// against each staged weight tile and adds the second code's term after the first's. `lo` is
    /// `[qa, dact, sact, qlo, slo]`.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_mmq_lo_at(
        &self,
        dtype: infr_core::DType,
        lo: [&dyn Buffer; 5],
        arena_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        assert_native_k("matmul_mmq_lo_at", k);
        let (name, spv) = crate::gemm::native_gemm_mmq_lo_spv(dtype)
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
    #[allow(clippy::too_many_arguments)]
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
    /// `infr_core::tensor::MOE_MMQ_DTYPES` member, the weight read by 64-bit address `arena_addr`
    /// (a resident weight's BDA or a streamed pool slot's arena base). The adapter's
    /// `nc_prefill_gemm` dispatches it for the non-coopmat prefill tier (`NcGemm::Mmq`: no usable
    /// f16 coopmat, packed int8 dot present — Intel Arc/ANV, integrated GPUs) and for a streamed
    /// Q4_K Linear on a coopmat device that no warp tile covers. Builds come from
    /// `crate::gemm::native_gemm_mmq_dense_spv`: activations pre-quantized via `quant_q8`, `c` is
    /// `ceil(m/64)*64` rows, requires `n%64`, `k%32`. `sact` (the per-32-block Σx term) is
    /// always passed but bound ONLY for the min-carrying dtypes
    /// (`infr_core::tensor::moe_mmq_needs_sact` — the same SSOT the `_xp` expert dispatch uses;
    /// Q2_K self-computes its narrower Σx in-shader). Same arena-by-address convention as
    /// [`Self::linear_native_at`]: the weight SSBO slot takes a small FILLER (`qa`), since the
    /// arena is never bound as a descriptor.
    #[allow(clippy::too_many_arguments)]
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
            dtype, Q8_PLAIN, qa, dact, sact, arena_addr, w_base, c, m, k, n,
        );
    }

    /// [`Self::matmul_mmq_at`] on codes the quantizer `quant` wrote, which its tag declares: the
    /// plain quantizer's, or one code of the two-code activations, which `gemm.mmq_lo`'s two-pass
    /// arm reads one pass at a time.
    #[allow(clippy::too_many_arguments)]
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
        m: usize,
        k: usize,
        n: usize,
    ) {
        assert_native_k("matmul_mmq_at", k);
        let (name, spv) = crate::gemm::native_gemm_mmq_dense_spv(dtype)
            .expect("matmul_mmq_at: dtype gated by native_gemm_mmq_dense_spv");
        let needs_sact = infr_core::tensor::moe_mmq_needs_sact(dtype);
        self.label_gemm(name, m, k, n);
        let nb = if needs_sact { 5 } else { 4 };
        let kern = self.be.kernel(name, spv, nb, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let groups = nc_gemm_groups(m, n) as u32;
        self.tag_gemm_wide(crate::work::Family::Int8, m, k, n);
        let mut bufs = vec![Self::vkb(qa), Self::vkb(dact)];
        if needs_sact {
            bufs.push(Self::vkb(sact));
        }
        bufs.extend_from_slice(&[Self::vkb(qa), Self::vkb(c)]);
        self.math(om::int8(quant));
        self.dispatch_wide(kern, &bufs, 1, &push, groups);
    }

    /// Wide, low-register non-coopmat dp4a prefill MMQ GEMM (`native_gemm_mmq_wide.comp`):
    /// `c[m, n] = qa·W[w_base]ᵀ` with `tile` in `{Tile128x64, Tile128x128}` and weights read by
    /// 64-bit BDA address `arena_addr`. Writes only the `m` real rows of `c`; activation reads
    /// clamp to `m - 1` so 64-row-padded `mmq_*` scratch stays in bounds.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matmul_mmq_wide_at(
        &self,
        dtype: infr_core::DType,
        tile: crate::gemm::MmqWideTile,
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
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matmul_mmq_wide_lo_at(
        &self,
        dtype: infr_core::DType,
        tile: crate::gemm::MmqWideTile,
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
            Some([qlo, slo]),
            arena_addr,
            w_base,
            c,
            m,
            k,
            n,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn matmul_mmq_wide_codes(
        &self,
        dtype: infr_core::DType,
        tile: crate::gemm::MmqWideTile,
        codes: [&dyn Buffer; 3],
        lo: Option<[&dyn Buffer; 2]>,
        arena_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let (name, spv) = crate::gemm::native_gemm_mmq_wide_spv(dtype, tile, lo.is_some())
            .unwrap_or_else(|| {
                panic!(
                    "matmul_mmq_wide: no build for ({dtype:?}, {tile:?}, lo={})",
                    lo.is_some()
                )
            });
        let bm = tile.bm().expect("enabled tile has bm");
        let bn = tile.bn().expect("enabled tile has bn");
        let w_align = match dtype {
            infr_core::DType::Q4K | infr_core::DType::Q6K => 256,
            infr_core::DType::Pq2_0 => 128,
            infr_core::DType::Q2_0 => 64,
            _ => 32,
        };
        let k_align = if dtype == infr_core::DType::Pq2_0 {
            128
        } else {
            64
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
        let is_q4k = dtype == infr_core::DType::Q4K;
        let mut bufs = Vec::with_capacity(6);
        bufs.push(Self::vkb(qa));
        bufs.push(Self::vkb(dact));
        if is_q4k {
            bufs.push(Self::vkb(sact));
        }
        if let Some([qlo, slo]) = lo {
            bufs.push(Self::vkb(qlo));
            if is_q4k {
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

    /// One dispatch of the fp32 K-quant tile over all `splits` k slices: row tiles × column tiles
    /// × slices workgroups, the slice in the top of the workgroup id. Slice `s` writes its
    /// `ceil(m/64)*64 x n` plane at offset `s * ceil(m/64)*64 * n` of `dst`; with `splits == 1`
    /// that is the direct tile, written straight into `dst`. Bindings: `a` at 0, `a` again at 1
    /// as a filler (the weight is read by its 64-bit address from the push constants), `dst` at 2.
    /// Returns whether the dispatch was recorded: `false` once the grid is past the device's x
    /// limit, which fails the recording by name.
    #[allow(clippy::too_many_arguments)]
    fn kq_fma_slices_at(
        &self,
        dtype: infr_core::DType,
        bn: usize,
        a: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        dst: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
        splits: usize,
    ) -> bool {
        let (name, spv) = crate::gemm::native_gemm_kq_fma_spv(dtype, bn)
            .expect("kq_fma_slices_at: dtype/tile gated by native_gemm_kq_fma_spv");
        debug_assert!(n.is_multiple_of(bn) && k.is_multiple_of(256) && w_base.is_multiple_of(256));
        debug_assert!(splits >= 1 && k.is_multiple_of(256 * splits));
        let max_x = self.be.kernel_limits().workgroup_count_x;
        let groups = match kq_fma_grid_x(m, n, bn, splits, max_x) {
            Ok(gx) => gx,
            Err(gx) => {
                self.fail(be(format!(
                    "vulkan recorder: fp32 K-quant prefill GEMM {name} (m={m}, k={k}, n={n}, \
                     t{bn}, {splits} k-slice(s)) needs {gx} workgroups in one grid dimension, past \
                     this device's maxComputeWorkGroupCount[0] of {max_x} — run prefill in smaller \
                     batches (a smaller INFR_UBATCH)"
                )));
                return false;
            }
        };
        self.label_gemm(name, m, k, n);
        self.tag_gemm(crate::work::Family::FloatTile, m, k, n);
        let kern = self.be.kernel(name, spv, 3, 32);
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&(splits as u32).to_ne_bytes());
        self.math(om::F32_LINEAR);
        self.dispatch(
            kern,
            &[Self::vkb(a), Self::vkb(a), Self::vkb(dst)],
            1,
            &push,
            groups,
        );
        true
    }

    /// Arena-addressed body of [`Self::matmul_kq_fma`]: the direct tile, one dispatch, no
    /// partials. The streamed twin has no separate entry because the adapter always has the
    /// weight's 64-bit address here (resident BDA or pool arena slot).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_kq_fma_at(
        &self,
        dtype: infr_core::DType,
        bn: usize,
        a: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.kq_fma_slices_at(dtype, bn, a, arena_addr, w_base, c, m, k, n, 1);
    }

    /// Split-K twin of [`Self::matmul_kq_fma_at`]: `kq_fma_slices_at` over `splits` k
    /// slices into `partials`, then one `splitk_reduce` pass summing the planes in order. All
    /// slices ride one dispatch (the slice index is the top of the workgroup id), so they stay
    /// co-resident and overlap; a grid that underfills the device therefore still fills it.
    /// Requires `k % (256*splits)` so every slice stays K-block aligned, and `splits > 1`.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_kq_fma_splitk_at(
        &self,
        dtype: infr_core::DType,
        bn: usize,
        a: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        partials: &dyn Buffer,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
        splits: usize,
    ) {
        debug_assert!(splits > 1);
        if !self.kq_fma_slices_at(dtype, bn, a, arena_addr, w_base, partials, m, k, n, splits) {
            return;
        }
        let mpad = m.div_ceil(64) * 64;
        self.label_gemm("splitk_reduce", m, k, n);
        let rk = self
            .be
            .kernel("splitk_reduce", crate::gemm::splitk_reduce_spv(), 2, 12);
        let n_elems = mpad * n;
        let mut rp = [0u8; 12];
        rp[0..4].copy_from_slice(&(n_elems as u32).to_ne_bytes());
        rp[4..8].copy_from_slice(&(splits as u32).to_ne_bytes());
        rp[8..12].copy_from_slice(&(n_elems as u32).to_ne_bytes());
        // One thread per output element: a tall chunk of a wide output passes the guaranteed
        // `maxComputeWorkGroupCount[0]` even where the GEMM's own tile grid stays inside it.
        self.neutral();
        self.dispatch_wide(
            rk,
            &[Self::vkb(partials), Self::vkb(c)],
            1,
            &rp,
            (n_elems as u32).div_ceil(SPLITK_REDUCE_WG as u32),
        );
    }

    /// Arena-addressed body of [`Self::matmul_fma`] (see `crate::gemm::native_gemm_fma_spv`):
    /// the weight read by 64-bit address `arena_addr` (a resident weight's BDA or a streamed pool
    /// slot's arena base). The vacated binding-1 slot takes a FILLER (`a`). The production entry:
    /// the adapter's `nc_prefill_gemm` calls it for the non-coopmat tier's `NcGemm::Fma` arm,
    /// resident and streamed alike.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_fma_at(
        &self,
        dtype: infr_core::DType,
        a: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let (name, spv) = crate::gemm::native_gemm_fma_spv(dtype)
            .expect("matmul_fma_at: dtype gated by native_gemm_fma_spv");
        self.label_gemm(name, m, k, n);
        let kern = self.be.kernel(name, spv, 3, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let groups = nc_gemm_groups(m, n) as u32;
        self.tag_gemm_wide(crate::work::Family::FloatTile, m, k, n);
        self.math(if dtype == infr_core::DType::F32 {
            om::F32_WEIGHT_LINEAR
        } else {
            om::F32_LINEAR
        });
        self.dispatch_wide(
            kern,
            &[Self::vkb(a), Self::vkb(a), Self::vkb(c)],
            1,
            &push,
            groups,
        );
    }

    /// Non-coopmat float-weight prefill GEMM (the "fma-warp" tier): `c = a·W[w_base]ᵀ`, `a` f32
    /// activations, `w` raw f16/bf16/f32 words read NATIVELY (bf16 keeps its full exponent
    /// range — bits shifted `<<16` into f32 registers, never narrowed to f16, and no upconverted
    /// weight copy). Shared-memory fma warptile (BM=64×BN=64×BK=32, 256 threads, TM=TN=4 register
    /// block — see `native_gemm_fma.comp` for the Intel Arc design constraints: no subgroup
    /// ops, no f16 extensions, 16.5 KB LDS, modest registers). Beats the per-row scalar GEMVs by
    /// amortizing each weight element across the 64-row tile, does NOT need to beat coopmat.
    /// `c` is `ceil(m/64)*64` rows (the usual padded-GEMM convention). Requires `n%64`, `k%32`.
    ///
    /// This wrapper reads a bound weight buffer `w` at its own BDA address and has no production
    /// caller: the adapter's non-coopmat tier (`NcGemm::Fma`, `!caps.f16_coopmat`) calls
    /// [`Self::matmul_fma_at`] with the address itself. Kept for the parity tests that hold a
    /// weight buffer rather than an address.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_fma(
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
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: matmul_fma requires a u64 BDA device address");
        self.matmul_fma_at(dtype, a, arena_addr, w_base, c, m, k, n);
    }

    /// fp32 K-quant prefill GEMM for GPUs without fast int8 dot (`native_gemm_kq_fma.comp`):
    /// `c = a·W[w_base]ᵀ`, Q4_K/Q6_K/Q4_0 weights dequantized in-shader, `c` padded to
    /// `ceil(m/64)*64` rows. Requires `n % bn == 0` and `k % 256 == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_kq_fma(
        &self,
        dtype: infr_core::DType,
        bn: usize,
        a: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: matmul_kq_fma requires a u64 BDA device address");
        self.kq_fma_slices_at(dtype, bn, a, arena_addr, w_base, c, m, k, n, 1);
    }

    /// [`Self::matmul_kq_fma`] over `splits` k slices with a reduce pass — see
    /// [`Self::matmul_kq_fma_splitk_at`] for the shape requirements and the reason it exists.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_kq_fma_splitk(
        &self,
        dtype: infr_core::DType,
        bn: usize,
        a: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        partials: &dyn Buffer,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
        splits: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: matmul_kq_fma_splitk requires a u64 BDA device address");
        self.matmul_kq_fma_splitk_at(
            dtype, bn, a, arena_addr, w_base, partials, c, m, k, n, splits,
        );
    }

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
    /// necessary workgroups — caught during the diffusion-gemma perf campaign (slice 5): DG's
    /// caller was passing `n_pairs` (n_used=8 → 8× the row-tile grid) alongside qwen3moe's caller,
    /// which had the same bug. Fixed at both call sites in `adapter/lower/moe.rs`'s `Op::MoeFfn`
    /// lowering.
    ///
    /// `n_used`: NOT read by the shader — used HERE only to pick the row TILE size (BM). The
    /// default kernel tiles M in BM=64 chunks; at small rows-per-expert (Qwen3.6-MoE's 256-expert
    /// pool averages `rows·n_used/n_expert` ≈ 16/expert at pp512) that tile is mostly masked
    /// waste — a full 64-row tile launches, does the full BM×BN×K compute, but only ~16 of the 64
    /// rows are real (the rest are past the expert's segment and their results are discarded at
    /// the store). `rows·n_used/n_expert` (integer division; sum(counts) == rows·n_used == n_pairs
    /// spread evenly is the EXACT mean, not a bound) selects a BM=32 tile
    /// (`native_gemm_mmq_*_xp32`) at or below `moe_mmq.bm32_max_avg_rows` (default 24), halving the average
    /// waste — measured via `moe_expert_grid_bound_bench`'s tile sweep (see its doc): BM=32 wins at
    /// avg~16 (qwen3.6-MoE), BM=64 (unchanged) still wins at avg~32+ (qwen3-30B-A3B, DG) where
    /// tiles are fuller and the smaller tile's extra per-workgroup fixed cost (barrier/staging,
    /// amortized over less work) stops paying for itself. Same K-accumulation order either way —
    /// this is tile GRANULARITY only, so results stay bit-identical to the BM=64 path.
    #[allow(clippy::too_many_arguments)]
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

    /// [`Self::matmul_mmq_experts`], on activations from the outlier quantizer when `hres` is
    /// given ([`Self::quant_q8_gather_with`] / [`Self::quant_q8_with`]): each block whose scale
    /// carries the split mark adds its remainder times the weight element at its lane. Q4_K and
    /// Q6_K only (`moe_mmq_hi_ok`); the tile is picked as the plain GEMM's is. `None` is the
    /// plain GEMM.
    #[allow(clippy::too_many_arguments)]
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
        assert_native_k("matmul_mmq_experts", k);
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
            if small_tile {
                w32w
            } else {
                w128
            }
        } else if small_tile {
            desc.xp32
        } else {
            desc.xp
        };
        // Checked before any label is set, so a refused dispatch leaves none pending.
        let Some(gx) = self.expert_grid_x_or_refuse(name, dtype, rows, bm, n, bn) else {
            return;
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
        let stride_bytes = expert_stride_bytes(dtype, stride);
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

    /// [`Self::matmul_mmq_experts`]'s paged twin: `arena` is a `GpuPager` arena (uniform slots)
    /// and `lut` a buffer of resident SLOT INDICES; the kernel resolves each bucket's arena
    /// address as `arena_base + uint64_t(lut[lut_base + expert]) * slot_bytes` instead of
    /// `w_base + expert·stride` (the shaders' `-DPAGED` build — slot indirection through
    /// `w_addr`/`arena_word()` at the `rb()` chokepoint, replacing the old u32-element-space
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
    #[allow(clippy::too_many_arguments)]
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
        assert_native_k("matmul_mmq_experts_paged", k);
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
}
