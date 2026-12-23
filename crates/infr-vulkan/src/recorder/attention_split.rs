//! The `Recorder`'s split-KV decode attention, its dynamic-position forms and the replay
//! decisions that go with them.

use super::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// Flash-decoding attention (q_len==1): split the KV range into `n_chunks` chunks of `chunk`,
    /// compute per-chunk softmax partials in parallel (`pm`/`pl`/`pacc`), then combine into `o`.
    /// Parallelizes attention across `nh*n_chunks` workgroups so it stays fast at long context.
    /// Bound-SSBO K/V reads (bindings 1/2). See [`Self::attn_kv_split_at`] for the #74-slice-2
    /// pointer-read twin.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_split(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        rows: usize,
        pos: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
        canvas_lo: Option<usize>,
        k_q8: bool,
        v_q8: bool,
        cap: usize,
        batched: bool,
    ) {
        self.attn_kv_split_impl(
            q, kc, vc, o, pm, pl, pacc, rows, pos, kv_len, nh, nkv, hd, chunk, n_chunks, scale,
            window, canvas_lo, k_q8, v_q8, cap, batched, None, None,
        );
    }

    /// `-DKV_BDA` twin of [`Self::attn_kv_split`] (#74 slice 2): the flash-decoding partial pass
    /// reads the K/V cache by 64-bit device address (`k_addr`/`v_addr`, kv_addr.glsl) instead of the
    /// bound SSBOs at slots 1/2. Bit-identical to the bound build (proven by kv_addr_parity.rs). `kc`/
    /// `vc` stay BOUND at 1/2 as INERT descriptors the `-DKV_BDA` shader never reads — solely so
    /// `Recorder::sync`'s hazard tracker still orders this read after the KV store's write (a BDA read
    /// is invisible to the descriptor tracker). The combine pass (pass 2) reads no KV and is unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_split_at(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        k_addr: u64,
        v_addr: u64,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        rows: usize,
        pos: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
        canvas_lo: Option<usize>,
        k_q8: bool,
        v_q8: bool,
        cap: usize,
        batched: bool,
        // Lever 1: `Some(dt)` routes pass 1 through the mainline-INLINE `attn_partial` build for the
        // low-bit block quant `dt` (K and V share the dtype) — the cache is read/dequanted in-kernel,
        // no dequant→f16 prepass. Requires the BDA base (this `_at` method); `None` keeps f16/Q8.
        kv_ml: Option<infr_core::DType>,
    ) {
        self.attn_kv_split_impl(
            q,
            kc,
            vc,
            o,
            pm,
            pl,
            pacc,
            rows,
            pos,
            kv_len,
            nh,
            nkv,
            hd,
            chunk,
            n_chunks,
            scale,
            window,
            canvas_lo,
            k_q8,
            v_q8,
            cap,
            batched,
            Some((k_addr, v_addr)),
            kv_ml,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_kv_split_impl(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        // Small-m generalization: `rows` query rows at absolute positions pos..pos+rows-1 (decode
        // = 1 row at kv_len-1). Row r's causal end is pos+r+1; workgroup y picks the row; the
        // partial scratch and `o` are [rows*nh, ...] row-major — the combine treats (rows*nh) as
        // its head count unchanged, and o IS the [rows, nh, hd] dst.
        rows: usize,
        pos: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
        // DiffusionGemma canvas denoise (docs/models/diffusion-gemma.md, `AttnMask::Canvas`): every row
        // attends the SAME fixed bidirectional `[lo, kv_len)`, overriding BOTH the per-row causal
        // end (`qpos1 = pos+row+1` → `kv_len`) and the sliding-window `lo` formula. Rides the
        // shader's otherwise-dead `rows` push-constant slot (see `attn_partial.comp`: the
        // dispatch grid already encodes the row via `gl_WorkGroupID.y`, so the field was never
        // read) as `lo+1` (0 = disabled) — no push-constant layout change, no effect on any
        // existing (non-canvas) caller.
        canvas_lo: Option<usize>,
        // Per-side planar Q8_0 KV read (K and V independent). Planar `cap` = total cache elements
        // (the scales-region base), unused when both are f16.
        k_q8: bool,
        v_q8: bool,
        cap: usize,
        // Rows-batched pass 1 (attn_partial_mrows_c256, K/V once per 4-row group): the caller
        // gates on rows/kv_len/hd (see the adapter's `batched_attn`); chunk <= ATTN_MROWS_CHUNK.
        // Mutually exclusive with `canvas_lo` (the adapter's `batched_attn` gate excludes Canvas).
        batched: bool,
        // #74 slice 2: Some((k_addr, v_addr)) routes pass 1's K/V reads through the `-DKV_BDA`
        // attn_partial twins (kv_addr.glsl device-address reads); None keeps the bound-SSBO bindings.
        // kc/vc stay bound at slots 1/2 either way for the store→read hazard edge.
        kv_addr: Option<(u64, u64)>,
        // Lever 1: `Some(dt)` → mainline-INLINE decode build (reads the compact block quant directly,
        // no dequant→f16 prepass). Only ever set with `kv_addr` Some (inline decode needs the BDA
        // base) and with `k_q8`/`v_q8`/`batched` false (mainline is a distinct read path).
        kv_ml: Option<infr_core::DType>,
    ) {
        assert_split_limits("attn_kv_split", hd, chunk, n_chunks);
        let bda = kv_addr.is_some();
        let group = nh / nkv;
        let rows_x = self.be.tuning().attn_split_rows_x
            && rows > 1
            && !batched
            && kv_ml.is_none()
            && !k_q8
            && !v_q8
            && rows.saturating_mul(group) <= u16::MAX as usize
            && n_chunks <= u16::MAX as usize
            && nkv <= u16::MAX as usize;
        // pass 1: per-chunk partials (subgroup-reduction QK; needs requiredSubgroupSize=32). Each
        // f16 variant has a `_bda` twin selected when `kv_addr` is Some (device-address K/V reads)
        // and a `-DROWS_X` (`_rx`) twin when `attn_split.rows_x` is enabled on a static rows > 1
        // dispatch (grid `(rows * group, n_chunks, nkv)`).
        let (p1name, p1spv) = if let Some(dt) = kv_ml {
            // Lever 1: mainline low-bit KV decode reads the cache INLINE (per-format FMT build).
            debug_assert!(bda && !k_q8 && !v_q8 && !batched);
            crate::kernels::attn_partial_ml_kernel(
                dt,
                crate::kernels::attn_hd_spec_disabled(self.vk()),
            )
        } else {
            match (k_q8, v_q8) {
                (false, false) if crate::kernels::attn_hd_spec_disabled(self.vk()) => {
                    match (bda, rows_x) {
                        (true, true) => (
                            "attn_partial_nohd_bda_rx",
                            crate::kernels::attn_partial_nohd_bda_rx_spv(),
                        ),
                        (true, false) => (
                            "attn_partial_nohd_bda",
                            crate::kernels::attn_partial_nohd_bda_spv(),
                        ),
                        (false, true) => (
                            "attn_partial_nohd_rx",
                            crate::kernels::attn_partial_nohd_rx_spv(),
                        ),
                        (false, false) => {
                            ("attn_partial_nohd", crate::kernels::attn_partial_nohd_spv())
                        }
                    }
                }
                (false, false) if bda && rows_x => (
                    "attn_partial_bda_rx",
                    crate::kernels::attn_partial_bda_rx_spv(),
                ),
                (false, false) if bda => {
                    ("attn_partial_bda", crate::kernels::attn_partial_bda_spv())
                }
                (false, false) if rows_x => {
                    ("attn_partial_rx", crate::kernels::attn_partial_rx_spv())
                }
                (false, false) => ("attn_partial", crate::kernels::attn_partial_spv()),
                (true, false) if bda => (
                    "attn_partial_kq8_bda",
                    crate::kernels::attn_partial_kq8_bda_spv(),
                ),
                (true, false) => ("attn_partial_kq8", crate::kernels::attn_partial_kq8_spv()),
                (false, true) if bda => (
                    "attn_partial_vq8_bda",
                    crate::kernels::attn_partial_vq8_bda_spv(),
                ),
                (false, true) => ("attn_partial_vq8", crate::kernels::attn_partial_vq8_spv()),
                (true, true) if bda => (
                    "attn_partial_q8_bda",
                    crate::kernels::attn_partial_q8_bda_spv(),
                ),
                (true, true) => ("attn_partial_q8", crate::kernels::attn_partial_q8_spv()),
            }
        };
        // Rows-BATCHED pass 1 (`attn_mrows.mode`, see the adapter's `batched_attn_ok`): one
        // workgroup per (head, chunk) — or per `attn_mrows.gqa_heads` heads of one kv head and
        // chunk — streams K/V ONCE for a 4-row group — one subgroupAdd(vec4) per key (per head),
        // scores staged in LDS. The occupancy sweep on a 7900 XTX (pp4@d16384) was
        // monotone in LDS — 22KB (RB=8) 188 t/s, 11KB (RB=4) 325, 7KB (RB=4 + c256) 456, vs the
        // per-row grid's 548 — but even at 7KB the design beats per-row only in a NARROW band:
        // rows >= ~12 AND deep kv (pp16@d16384 832 -> 925, pp32 963 -> 1123; pp4-8 lose or wash,
        // pp16@d4096 loses). On RDNA3 the per-row grid's rows-x extra workgroups fill the DRAM
        // queue better than the batched form's rows-/ bandwidth saving, so the spec-verify band
        // (m <= 8) keeps per-row. If the m >= 12-at-depth band ever matters, route here on
        // (rows, kv_len) — or better, build the LDS-staged K-TILE kernel (per-thread full dots,
        // no cross-lane reductions), which is how llama.cpp wins that cell (1056 t/s).
        // The batched kernel is built `attn_partial_mrows_c256` (-DSC_MAX=ATTN_MROWS_CHUNK): its
        // `sc[NS*SC]` score slab holds SC_MAX = ATTN_MROWS_CHUNK keys per (head, row) slot, and
        // nothing clamps the `sc[k*SC + (j-j0)]` write index in-shader. Its V partials take a lane
        // per four head dims, so a head past ATTN_MROWS_MAX_HD has dims no lane sums.
        if batched {
            assert_shared_limit("attn_partial_mrows", "chunk", chunk, ATTN_MROWS_CHUNK);
            assert_shared_limit("attn_partial_mrows", "hd", hd, ATTN_MROWS_MAX_HD);
        }
        debug_assert!(!batched || (!k_q8 && !v_q8 && rows >= 2));
        // The lanes of the subgroup the batched kernel is pinned to (`attn_mrows.subgroup`, already
        // 32 where the device cannot pin 16); decode and the per-row grid keep `ATTN_DECODE_DSW`.
        let mrows_sg = self.tuning().attn_mrows_subgroup;
        // Query heads of one kv head a rows-batched workgroup takes (`attn_mrows.gqa_heads`): the
        // `-DGQA_G` builds, whose grid has nh/mrows_gqa workgroups per chunk.
        let mrows_gqa = if batched {
            crate::kernels::attn_mrows_gqa_heads(
                self.tuning().attn_mrows_gqa_heads,
                nh,
                nkv,
                self.be.max_shared_memory_bytes(),
                mrows_sg,
            )
        } else {
            1
        };
        let (p1name, p1spv) = if batched {
            crate::kernels::attn_mrows_kernel(mrows_gqa, bda, mrows_sg)
                .expect("attn_mrows_gqa_heads returns a built count")
        } else {
            (p1name, p1spv)
        };
        // B7 slice 3a — DECODE-ONLY pass 1 (`attn_decode.comp`). Same chunk policy, same pm/pl/pacc
        // layout, same 60-byte BDA push, same 6 bindings, so this is a kernel swap; pass 2 below is
        // untouched. The grid is attn_partial's unless a `-DGQA_G` build takes several heads per
        // workgroup (`gqa` below), which divides its head count. It is `attn_partial_bda`'s hd=128
        // f16 inner loop with every other arm deleted, which is worth 120 → 96 VGPRs and 4.75 →
        // 2.75 KB LDS (occupancy 12 → 16 waves/SIMD). The reduction is the same plain
        // `subgroupAdd`, so the output is BIT-identical — `tests/attn_decode_parity.rs` asserts
        // that on raw bits.
        //
        // Every condition below is an arm no member of the specialized family has. Two axes ARE
        // covered (slice 3b): the head dim, via the `hd` argument to `attn_decode_kernel` (128 /
        // 256 / 512 have their own builds, anything else falls back), and sliding-window, via the
        // `-DSWA -DRING` builds.
        //
        // The ring-cache condition is the subtle one: `attn_partial` maps position j to cache row
        // `j % (cap/(nkv*hd))` whenever `cap` is nonzero, and the NON-`SWA` builds assume the
        // identity. `window == 0` already implies a full-context (non-ring) cache — only
        // sliding-window layers are allocated as rings (`seam::kv_size`'s `window + ubatch` sizing) —
        // but the row bound is checked rather than inferred, since a wrong answer here is silent
        // garbage rather than a crash. `window > 0` needs no such check: those builds carry the
        // modulo, which is the identity when the cache happens to be full-context.
        let ring_safe = window > 0 || cap == 0 || pos < cap / (nkv * hd);
        let decode_only = !batched
            && self.be.tuning().attn_decode_enabled
            && bda
            && kv_ml.is_none()
            && !k_q8
            && !v_q8
            && rows == 1
            && canvas_lo.is_none()
            && chunk <= crate::attn_chunk::ATTN_DECODE_MAX_CHUNK
            && ring_safe
            // INFR_NO_ATTN_HD=1 exists to A/B the hd 256/512 specialization against the general
            // runtime-hd4 loops; the family's hd256/hd512 builds ARE that specialization, so honor
            // the knob by falling back to `attn_partial_nohd_bda` for those dims. hd == 128 is
            // unaffected by NO_HD_SPEC either way.
            && (hd == 128 || !crate::kernels::attn_hd_spec_disabled(self.vk()));
        // Query heads per workgroup: the `-DGQA_G` builds take several heads of one kv head, so
        // the grid below has nh/gqa workgroups per chunk.
        let gqa = if decode_only {
            let schedule = &self.tuning().attn_decode_gqa_heads;
            let size =
                crate::kernels::decode_kv_bytes(kv_len, nkv, hd, if k_q8 || v_q8 { 1 } else { 2 });
            // A fixed value needs no figure; reading it here is what can run the cache sweep, so
            // `execute` settles it before recording (plan 26's quiet point).
            let llc = if schedule.is_fixed() {
                0
            } else {
                self.be.llc().bytes.unwrap_or(0)
            };
            crate::kernels::attn_decode_gqa_heads(schedule, nh, nkv, hd, window, size, llc)
        } else {
            1
        };
        let fast = if decode_only {
            crate::kernels::attn_decode_kernel(hd, window > 0, false, gqa)
        } else {
            None
        };
        let gqa = if fast.is_some() { gqa } else { mrows_gqa };
        let (p1name, p1spv) = fast.unwrap_or((p1name, p1spv));
        // The -DKV_BDA push grows by k_lo/k_hi/v_lo/v_hi (uvec2 splits) → 60 bytes; the bound push is
        // the base 44. n_buf stays 6 (q, kc, vc, pm, pl, pacc): kc/vc are inert-but-bound under BDA.
        let plen: usize = if bda { 60 } else { 44 };
        let p1_sg = if batched {
            mrows_sg
        } else {
            crate::kernels::ATTN_DECODE_DSW
        };
        let k1 = self.be.kernel_sg(p1name, p1spv, 6, plen as u32, p1_sg);
        let mut p1 = [0u8; 60];
        p1[0..4].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        p1[4..8].copy_from_slice(&(nh as u32).to_ne_bytes());
        p1[8..12].copy_from_slice(&(nkv as u32).to_ne_bytes());
        p1[12..16].copy_from_slice(&(hd as u32).to_ne_bytes());
        p1[16..20].copy_from_slice(&(chunk as u32).to_ne_bytes());
        p1[20..24].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p1[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        p1[28..32].copy_from_slice(&scale.to_ne_bytes());
        p1[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        p1[36..40].copy_from_slice(&(pos as u32).to_ne_bytes());
        // `rows` is dead in `attn_partial.comp` (this slot carries `canvas_lo+1`, 0 = disabled,
        // instead — see `canvas_lo`'s doc above) but `attn_partial_mrows.comp` (the `batched`
        // kernel) genuinely reads it (`rb = min(RB, pc.rows - row0)`, the short-last-row-group
        // clamp) — canvas is never batched (the adapter's `batched_attn` gate excludes Canvas),
        // so keep sending the real row count there.
        debug_assert!(!batched || canvas_lo.is_none());
        let rows_field = if batched {
            rows as u32
        } else {
            canvas_lo.map(|lo| lo as u32 + 1).unwrap_or(0)
        };
        p1[40..44].copy_from_slice(&rows_field.to_ne_bytes());
        if let Some((k_addr, v_addr)) = kv_addr {
            p1[44..48].copy_from_slice(&(k_addr as u32).to_ne_bytes());
            p1[48..52].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
            p1[52..56].copy_from_slice(&(v_addr as u32).to_ne_bytes());
            p1[56..60].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        }
        // Row-major grid (`attn_split.rows_x`): `(rows * group, n_chunks, nkv)`.
        // Default grid: batched `y = 4-row group`; per-row `y = row`.
        let (gx, gy, gz) = if rows_x {
            ((rows * group) as u32, n_chunks as u32, nkv as u32)
        } else {
            (
                (nh / gqa * n_chunks) as u32,
                (if batched { rows.div_ceil(4) } else { rows }) as u32,
                1,
            )
        };
        self.math(om::attn_f32(om::kv_inline(kv_ml), om::kv_inline(kv_ml)));
        self.dispatch3(
            k1,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(pm),
                Self::vkb(pl),
                Self::vkb(pacc),
            ],
            3,
            &p1[..plen],
            gx,
            gy,
            gz,
        );
        // pass 2: combine — split each (row, head)'s hd outputs across `ntile` workgroups for
        // occupancy. The combine is row-agnostic: rows*nh independent [n_chunks] partial sets.
        let k2 = self
            .be
            .kernel("attn_combine", crate::kernels::attn_combine_spv(), 4, 16);
        let ntile = if hd.is_multiple_of(4) { 4u32 } else { 1u32 };
        // attn_combine.comp splits hd as `hdt = hd/ntile`; a non-divisor ntile drops the top
        // hd-ntile*hdt dims (left uninitialized). ntile is 4 only when hd%4==0, else 1, so hd%ntile==0
        // always holds — this pins that invariant at the call site (never fires for shipped hd).
        debug_assert!(
            hd.is_multiple_of(ntile as usize),
            "attn_combine: hd ({hd}) must be a multiple of ntile ({ntile}); hdt=hd/ntile would drop dims"
        );
        let mut p2 = [0u8; 16];
        p2[0..4].copy_from_slice(&((rows * nh) as u32).to_ne_bytes());
        p2[4..8].copy_from_slice(&(hd as u32).to_ne_bytes());
        p2[8..12].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p2[12..16].copy_from_slice(&ntile.to_ne_bytes());
        self.neutral();
        self.dispatch(
            k2,
            &[Self::vkb(pm), Self::vkb(pl), Self::vkb(pacc), Self::vkb(o)],
            1,
            &p2,
            (rows * nh) as u32 * ntile,
        );
    }

    /// PROBE (B7 slice 1) — LDS-staged **K-tile** flash-decoding pass 1 + the stock `attn_combine`.
    ///
    /// Measurement-only alternative to [`Self::attn_kv_split_at`]'s pass 1: `attn_ktile.comp`
    /// stages a tile of K in shared memory with coalesced global reads and gives each THREAD a
    /// whole 128-dim dot, so `attn_partial`'s per-key cross-lane `subgroupAdd` — 59% of decode GPU
    /// time at d32768 — disappears. It writes `pm`/`pl`/`pacc` in exactly `attn_partial`'s layout,
    /// so pass 2 is the same `attn_combine` dispatch byte for byte.
    ///
    /// **Nothing in production calls this**, and nothing should until the probe shows a win: the
    /// only caller is `tests/attn_ktile_probe.rs`. `cfg` picks the tile configuration (0 = 64-key
    /// tile, 1 = 64-key unpadded LDS rows [bank-conflict A/B], 2 = 128-key tile, 3 = 64-key tile
    /// staging half the head dim per pass).
    ///
    /// Specialization asserted below (the kernel handles nothing else — `attn_kv_split_at`
    /// remains the general path): `hd == 128`, `rows == 1`, f16 K/V by device address, causal,
    /// `window == 0`, no canvas, no Q8, no ring cache, `chunk <= 512`.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_split_ktile_at(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        k_addr: u64,
        v_addr: u64,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        pos: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        cfg: u32,
    ) {
        assert_shared_limit(
            "attn_kv_split_ktile_at",
            "n_chunks",
            n_chunks,
            ATTN_MAX_CHUNKS,
        );
        assert_eq!(hd, 128, "attn_ktile probe is hd=128 only");
        assert!(chunk <= 512, "attn_ktile probe: sc[] holds 512 keys");
        assert!(nh.is_multiple_of(nkv), "attn_ktile probe: nh % nkv != 0");
        let (p1name, p1spv) = match cfg {
            0 => ("attn_ktile_w64", crate::kernels::attn_ktile_w64_spv()),
            1 => (
                "attn_ktile_w64_nopad",
                crate::kernels::attn_ktile_w64_nopad_spv(),
            ),
            2 => ("attn_ktile_w128", crate::kernels::attn_ktile_w128_spv()),
            3 => (
                "attn_ktile_w64_dw32",
                crate::kernels::attn_ktile_w64_dw32_spv(),
            ),
            _ => panic!("attn_ktile probe: unknown cfg {cfg}"),
        };
        // Same 60-byte `-DKV_BDA` push block attn_partial uses, packed identically (the shader
        // reuses that layout verbatim); `window`/`cap`/`rows` stay 0 — the probe's specialization.
        let k1 = self.be.kernel_sg(p1name, p1spv, 6, 60, 32);
        let mut p1 = [0u8; 60];
        p1[0..4].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        p1[4..8].copy_from_slice(&(nh as u32).to_ne_bytes());
        p1[8..12].copy_from_slice(&(nkv as u32).to_ne_bytes());
        p1[12..16].copy_from_slice(&(hd as u32).to_ne_bytes());
        p1[16..20].copy_from_slice(&(chunk as u32).to_ne_bytes());
        p1[20..24].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p1[28..32].copy_from_slice(&scale.to_ne_bytes());
        p1[36..40].copy_from_slice(&(pos as u32).to_ne_bytes());
        p1[44..48].copy_from_slice(&(k_addr as u32).to_ne_bytes());
        p1[48..52].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
        p1[52..56].copy_from_slice(&(v_addr as u32).to_ne_bytes());
        p1[56..60].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        self.math(om::ATTN_F32);
        self.dispatch3(
            k1,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(pm),
                Self::vkb(pl),
                Self::vkb(pacc),
            ],
            3,
            &p1,
            (nh * n_chunks) as u32,
            1,
            1,
        );
        // pass 2: the STOCK combine, unchanged (rows == 1).
        let k2 = self
            .be
            .kernel("attn_combine", crate::kernels::attn_combine_spv(), 4, 16);
        let ntile = 4u32;
        let mut p2 = [0u8; 16];
        p2[0..4].copy_from_slice(&(nh as u32).to_ne_bytes());
        p2[4..8].copy_from_slice(&(hd as u32).to_ne_bytes());
        p2[8..12].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p2[12..16].copy_from_slice(&ntile.to_ne_bytes());
        self.neutral();
        self.dispatch(
            k2,
            &[Self::vkb(pm), Self::vkb(pl), Self::vkb(pacc), Self::vkb(o)],
            1,
            &p2,
            nh as u32 * ntile,
        );
    }

    /// PROBE (B7 slice 2) — `attn_partial`'s hd==128 QK loop at a PARAMETERIZED reduction width,
    /// plus the stock `attn_combine`.
    ///
    /// The shipped pass 1 gives all 32 lanes of a wave one key and reduces its 128-dim dot with a
    /// full `subgroupAdd` (reduction width 32, one key in flight per wave); the declined k-tile
    /// probe was width 1. `attn_partial_dsplit.comp` makes the width a build-time constant, so
    /// `width` lanes cooperate on one key (`subgroupClusteredAdd(., width)`) and `32/width` keys
    /// are in flight. Grid, chunk policy and the pm/pl/pacc layout are `attn_partial`'s exactly —
    /// pass 2 is the same `attn_combine` dispatch — so this A/Bs directly against
    /// [`Self::attn_kv_split_at`]. `wg` picks the workgroup size (64 = shipped 2 waves,
    /// 128 = llama.cpp's 4).
    ///
    /// **Nothing in production calls this**, and nothing should until the probe shows a win: the
    /// only caller is `tests/attn_dsplit_probe.rs`.
    ///
    /// Specialization asserted below (identical to the k-tile probe's): `hd == 128`, `rows == 1`,
    /// f16 K/V by device address, causal, `window == 0`, no canvas, no Q8, no ring cache,
    /// `chunk <= 512`.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_split_dsplit_at(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        k_addr: u64,
        v_addr: u64,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        pos: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        width: u32,
        wg: u32,
    ) {
        assert_shared_limit(
            "attn_kv_split_dsplit_at",
            "n_chunks",
            n_chunks,
            ATTN_MAX_CHUNKS,
        );
        assert_eq!(hd, 128, "attn_dsplit probe is hd=128 only");
        assert!(chunk <= 512, "attn_dsplit probe: sc[] holds 512 keys");
        assert!(nh.is_multiple_of(nkv), "attn_dsplit probe: nh % nkv != 0");
        let (p1name, p1spv) = match (width, wg) {
            (1, 64) => ("attn_dsplit_w1", crate::kernels::attn_dsplit_w1_spv()),
            (2, 64) => ("attn_dsplit_w2", crate::kernels::attn_dsplit_w2_spv()),
            (4, 64) => ("attn_dsplit_w4", crate::kernels::attn_dsplit_w4_spv()),
            (8, 64) => ("attn_dsplit_w8", crate::kernels::attn_dsplit_w8_spv()),
            (16, 64) => ("attn_dsplit_w16", crate::kernels::attn_dsplit_w16_spv()),
            (32, 64) => ("attn_dsplit_w32", crate::kernels::attn_dsplit_w32_spv()),
            (1, 128) => (
                "attn_dsplit_w1_wg128",
                crate::kernels::attn_dsplit_w1_wg128_spv(),
            ),
            (2, 128) => (
                "attn_dsplit_w2_wg128",
                crate::kernels::attn_dsplit_w2_wg128_spv(),
            ),
            (4, 128) => (
                "attn_dsplit_w4_wg128",
                crate::kernels::attn_dsplit_w4_wg128_spv(),
            ),
            (8, 128) => (
                "attn_dsplit_w8_wg128",
                crate::kernels::attn_dsplit_w8_wg128_spv(),
            ),
            (16, 128) => (
                "attn_dsplit_w16_wg128",
                crate::kernels::attn_dsplit_w16_wg128_spv(),
            ),
            (32, 128) => (
                "attn_dsplit_w32_wg128",
                crate::kernels::attn_dsplit_w32_wg128_spv(),
            ),
            _ => panic!("attn_dsplit probe: unknown (width {width}, wg {wg})"),
        };
        // Same 60-byte `-DKV_BDA` push block attn_partial uses, packed identically (the shader
        // reuses that layout verbatim); `window`/`cap`/`rows` stay 0 — the probe's specialization.
        let k1 = self.be.kernel_sg(p1name, p1spv, 6, 60, 32);
        let mut p1 = [0u8; 60];
        p1[0..4].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        p1[4..8].copy_from_slice(&(nh as u32).to_ne_bytes());
        p1[8..12].copy_from_slice(&(nkv as u32).to_ne_bytes());
        p1[12..16].copy_from_slice(&(hd as u32).to_ne_bytes());
        p1[16..20].copy_from_slice(&(chunk as u32).to_ne_bytes());
        p1[20..24].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p1[28..32].copy_from_slice(&scale.to_ne_bytes());
        p1[36..40].copy_from_slice(&(pos as u32).to_ne_bytes());
        p1[44..48].copy_from_slice(&(k_addr as u32).to_ne_bytes());
        p1[48..52].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
        p1[52..56].copy_from_slice(&(v_addr as u32).to_ne_bytes());
        p1[56..60].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        self.math(om::ATTN_F32);
        self.dispatch3(
            k1,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(pm),
                Self::vkb(pl),
                Self::vkb(pacc),
            ],
            3,
            &p1,
            (nh * n_chunks) as u32,
            1,
            1,
        );
        // pass 2: the STOCK combine, unchanged (rows == 1).
        let k2 = self
            .be
            .kernel("attn_combine", crate::kernels::attn_combine_spv(), 4, 16);
        let ntile = 4u32;
        let mut p2 = [0u8; 16];
        p2[0..4].copy_from_slice(&(nh as u32).to_ne_bytes());
        p2[4..8].copy_from_slice(&(hd as u32).to_ne_bytes());
        p2[8..12].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p2[12..16].copy_from_slice(&ntile.to_ne_bytes());
        self.neutral();
        self.dispatch(
            k2,
            &[Self::vkb(pm), Self::vkb(pl), Self::vkb(pacc), Self::vkb(o)],
            1,
            &p2,
            nh as u32 * ntile,
        );
    }

    /// Split-K decode attention, kv_len from `params`. `chunk`/`n_chunks` stay push constants (they
    /// define the dispatch structure; the caller re-records when they change).
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_split_dyn(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        params: &dyn Buffer,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
    ) {
        self.attn_kv_split_dyn_inner(
            q, kc, vc, o, pm, pl, pacc, params, nh, nkv, hd, chunk, n_chunks, scale, window, None,
        )
    }

    /// `-DKV_BDA` twin of [`Self::attn_kv_split_dyn`] (#74 slice 2): the plain record-once
    /// split-K partial pass reading K/V by 64-bit device address. Bit-identical to the bound build;
    /// `kc`/`vc` stay bound at slots 1/2 as inert descriptors for the store→read hazard edge.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_split_dyn_at(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        k_addr: u64,
        v_addr: u64,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        params: &dyn Buffer,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
    ) {
        self.attn_kv_split_dyn_inner(
            q,
            kc,
            vc,
            o,
            pm,
            pl,
            pacc,
            params,
            nh,
            nkv,
            hd,
            chunk,
            n_chunks,
            scale,
            window,
            Some((k_addr, v_addr)),
        )
    }

    /// Record the split-K replay prologue ONCE per execute: derives the live chunk count from the
    /// params SSBO's kv_len and writes `args = [wg_per_chunk·live, 1, 1, live]` — the indirect
    /// dispatch args and combine loop bound that every subsequent
    /// [`Self::attn_kv_split_dynac`] in the same execute shares (kv_len is the same for every
    /// layer of a token). `wg_per_chunk` is the pass-1 workgroups per chunk: the query heads
    /// divided by [`Self::attn_split_replay_gqa_heads`] for those passes.
    pub fn attn_live_prologue(
        &self,
        params: &dyn Buffer,
        args: &dyn Buffer,
        wg_per_chunk: usize,
        chunk: usize,
        window: usize,
    ) {
        let kl = self
            .be
            .kernel("attn_live", crate::kernels::attn_live_spv(), 2, 12);
        let mut p0 = [0u8; 12];
        p0[0..4].copy_from_slice(&(wg_per_chunk as u32).to_ne_bytes());
        p0[4..8].copy_from_slice(&(chunk as u32).to_ne_bytes());
        p0[8..12].copy_from_slice(&(window as u32).to_ne_bytes());
        self.neutral();
        self.dispatch(kl, &[Self::vkb(params), Self::vkb(args)], 1, &p0, 1);
    }

    /// SELF-CHUNKING variant for record-once REPLAY over a growing kv_len. A one-thread prologue
    /// (`attn_live`) derives the adaptive chunk (~32 chunks/head, 64..512, floored by the baked
    /// minimum `chunk`) from the LIVE kv_len and writes the partial pass's INDIRECT dispatch args
    /// (`args`, ≥16 bytes: \[gx,gy,gz,live\]) — so one recorded plan launches exactly one
    /// workgroup per live chunk and per pass-1 head group at every depth (no dead workgroups
    /// shallow, no re-record deep). The combine
    /// loops the prologue's live count. `n_chunks` is only the pm/pl/pacc scratch STRIDE/capacity
    /// (cap.div_ceil(chunk), ≤1024).
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_split_dynac(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        params: &dyn Buffer,
        args: &dyn Buffer,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
        q8: bool,
        cap: usize,
    ) {
        self.attn_kv_split_dynac_impl(
            q, kc, vc, o, pm, pl, pacc, params, args, kv_len, nh, nkv, hd, chunk, n_chunks, scale,
            window, q8, cap, None,
        );
    }

    /// `-DKV_BDA` twin of [`Self::attn_kv_split_dynac`] (#74 slice 2) — the HOTTEST decode read
    /// path (record-once replay). Pass 1 reads K/V by 64-bit device address (`k_addr`/`v_addr`);
    /// `kc`/`vc` stay bound at slots 1/2 as inert descriptors purely for the store→read hazard edge.
    /// Bit-identical to the bound build. The caches persist across replay, so their addresses are
    /// stable in the baked push.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_split_dynac_at(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        k_addr: u64,
        v_addr: u64,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        params: &dyn Buffer,
        args: &dyn Buffer,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
        q8: bool,
        cap: usize,
    ) {
        self.attn_kv_split_dynac_impl(
            q,
            kc,
            vc,
            o,
            pm,
            pl,
            pacc,
            params,
            args,
            kv_len,
            nh,
            nkv,
            hd,
            chunk,
            n_chunks,
            scale,
            window,
            q8,
            cap,
            Some((k_addr, v_addr)),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_kv_split_dynac_impl(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        params: &dyn Buffer,
        args: &dyn Buffer,
        // The layer's live depth, for a ladder-valued `attn_split.decode_gqa_heads`; 0 when the
        // caller does not know it (auto then keeps one head).
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
        // Q8_0 KV cache (K==V==q8): coalesced planar Q8 read variant. `false` = f16 cache.
        q8: bool,
        // Planar Q8 scales region base = total cache elements (`cap`). Unused when `q8` is false.
        cap: usize,
        // #74 slice 2: Some((k_addr, v_addr)) selects the `-DKV_BDA` twins; None keeps bound SSBOs.
        kv_addr: Option<(u64, u64)>,
    ) {
        assert_split_limits("attn_kv_split_dynac", hd, chunk, n_chunks);
        let bda = kv_addr.is_some();
        // pass 1: self-chunking partials, workgroup count from `args` (the caller records ONE
        // `attn_live_prologue` per (nh, chunk, window, gqa) key — kv_len is identical for every
        // layer of a token, so the args buffer is shared across same-key attention ops instead of
        // re-derived per layer). Each f16 variant has a `_bda` device-address twin.
        let (p1name, p1spv) = match (q8, crate::kernels::attn_hd_spec_disabled(self.vk()), bda) {
            (true, _, false) => (
                "attn_partial_dynac_q8",
                crate::kernels::attn_partial_dynac_q8_spv(),
            ),
            (true, _, true) => (
                "attn_partial_dynac_q8_bda",
                crate::kernels::attn_partial_dynac_q8_bda_spv(),
            ),
            (false, true, false) => (
                "attn_partial_dynac_nohd",
                crate::kernels::attn_partial_dynac_nohd_spv(),
            ),
            (false, true, true) => (
                "attn_partial_dynac_nohd_bda",
                crate::kernels::attn_partial_dynac_nohd_bda_spv(),
            ),
            (false, false, false) => (
                "attn_partial_dynac",
                crate::kernels::attn_partial_dynac_spv(),
            ),
            (false, false, true) => (
                "attn_partial_dynac_bda",
                crate::kernels::attn_partial_dynac_bda_spv(),
            ),
        };
        // B7 slice 3a — DECODE-ONLY pass 1 on the REPLAY path (`attn_decode.comp -DUSE_PARAMS
        // -DSELF_CHUNK`). This is the one that matters end-to-end: real decode replays a recorded
        // tape, so a specialization wired only into the static path above measures as zero gain.
        // Its SELF_CHUNK arm re-derives the identical adaptive chunk (`max(pc.chunk,
        // min(max(span/32,64),512))`) from the live kv_len, so the `attn_live` prologue's indirect
        // grid — one workgroup per (query head, chunk), or per (GQA_G heads, chunk) for the
        // `-DGQA_G` builds, whose prologue gets nh/GQA_G — matches the kernel's decomposition.
        // `chunk <= 512` keeps the derived chunk inside the kernel's `sc[512]` slab (the policy's
        // own `min(.., 512)` only binds above the baked floor).
        //
        // Slice 3b widens this to `window > 0` (the `-DSWA -DRING` builds: the window mask floor
        // AND the ring row modulo an SWA layer's `window + ubatch`-row cache needs — this path
        // cannot check the row bound the static gate does, because the replayed kv_len is not known
        // at record time, so covering the ring is a precondition for covering SWA at all) and to
        // hd 256/512 (the `-DDHD4=64/128` builds). Anything else still falls back.
        let fast = self.attn_decode_replay_kernel(kv_len, nh, nkv, hd, chunk, window, q8, bda);
        let (p1name, p1spv) = fast.map_or((p1name, p1spv), |(name, spv, _)| (name, spv));
        // attn_partial.comp's `layout(push_constant) uniform PC {...}` block is declared
        // UNCONDITIONALLY (11 x 4-byte members = 44 bytes) — `pos`/`rows` (offsets 36..44) are
        // dead code under `-DUSE_PARAMS` (never read in the compiled SPIR-V for this variant, see
        // the shader's `#ifdef USE_PARAMS` guard), so a range of 36 looked sufficient. It isn't:
        // vkCreateComputePipelines validates the pipeline layout's range against the shader's
        // declared Block SIZE, not per-member static use (VUID-VkComputePipelineCreateInfo-layout-
        // 10069 — confirmed firing on the 7900 XTX under validation layers: "push constant buffer
        // Block with range [0, 44] which is outside the VkPushConstantRange of [0, 36]"). The
        // range must cover the full declared block; the trailing 8 bytes stay zero and unread.
        // BDA push grows to 60 (k_lo/k_hi/v_lo/v_hi at 44..60); bound stays 44. n_buf stays 7.
        let plen: usize = if bda { 60 } else { 44 };
        let k1 = self.be.kernel_sg(
            p1name,
            p1spv,
            7,
            plen as u32,
            crate::kernels::ATTN_DECODE_DSW,
        );
        let mut p1 = [0u8; 60];
        p1[4..8].copy_from_slice(&(nh as u32).to_ne_bytes());
        p1[8..12].copy_from_slice(&(nkv as u32).to_ne_bytes());
        p1[12..16].copy_from_slice(&(hd as u32).to_ne_bytes());
        p1[16..20].copy_from_slice(&(chunk as u32).to_ne_bytes());
        p1[20..24].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p1[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        p1[28..32].copy_from_slice(&scale.to_ne_bytes());
        p1[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        if let Some((k_addr, v_addr)) = kv_addr {
            p1[44..48].copy_from_slice(&(k_addr as u32).to_ne_bytes());
            p1[48..52].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
            p1[52..56].copy_from_slice(&(v_addr as u32).to_ne_bytes());
            p1[56..60].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        }
        self.math(om::ATTN_F32);
        self.dispatch_indirect(
            k1,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(params),
                Self::vkb(pm),
                Self::vkb(pl),
                Self::vkb(pacc),
            ],
            3,
            &p1[..plen],
            Self::vk_handle(args),
            0,
        );

        // pass 2: combine over the live chunks
        let k2 = self.be.kernel(
            "attn_combine_live",
            crate::kernels::attn_combine_live_spv(),
            5,
            16,
        );
        let ntile = if hd.is_multiple_of(4) { 4u32 } else { 1u32 };
        // attn_combine.comp splits hd as `hdt = hd/ntile`; a non-divisor ntile drops the top
        // hd-ntile*hdt dims (left uninitialized). ntile is 4 only when hd%4==0, else 1, so hd%ntile==0
        // always holds — this pins that invariant at the call site (never fires for shipped hd).
        debug_assert!(
            hd.is_multiple_of(ntile as usize),
            "attn_combine: hd ({hd}) must be a multiple of ntile ({ntile}); hdt=hd/ntile would drop dims"
        );
        let mut p2 = [0u8; 16];
        p2[0..4].copy_from_slice(&(nh as u32).to_ne_bytes());
        p2[4..8].copy_from_slice(&(hd as u32).to_ne_bytes());
        p2[8..12].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p2[12..16].copy_from_slice(&ntile.to_ne_bytes());
        self.neutral();
        self.dispatch(
            k2,
            &[
                Self::vkb(pm),
                Self::vkb(pl),
                Self::vkb(pacc),
                Self::vkb(args),
                Self::vkb(o),
            ],
            1,
            &p2,
            nh as u32 * ntile,
        );
    }

    /// The replay pass 1's decode-only `attn_decode` build and the query heads each of its
    /// workgroups takes, or `None` when the shape keeps the general `attn_partial` builds. The one
    /// place that decision is made, so the kernel [`Self::attn_kv_split_dynac_impl`] records
    /// and the grid [`Self::attn_live_prologue`] writes for it cannot disagree. It records nothing
    /// itself: [`Self::attn_decode_replay_kernel`] wraps it for the lowering call.
    #[allow(clippy::too_many_arguments)]
    fn attn_decode_replay_decision(
        &self,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        window: usize,
        q8: bool,
        bda: bool,
    ) -> Option<(&'static str, &'static [u32], usize)> {
        if !self.be.tuning().attn_decode_enabled
            || !bda
            || q8
            || chunk > crate::attn_chunk::ATTN_DECODE_MAX_CHUNK
            // INFR_NO_ATTN_HD=1 A/Bs the hd 256/512 specialization; the family's hd256/hd512
            // builds ARE it, so leave those dims on `attn_partial_dynac_nohd_bda` when it is set.
            || (hd != 128 && crate::kernels::attn_hd_spec_disabled(self.vk()))
        {
            return None;
        }
        let schedule = &self.tuning().attn_decode_gqa_heads;
        let size = crate::kernels::decode_kv_bytes(kv_len, nkv, hd, if q8 { 1 } else { 2 });
        // A fixed value needs no figure; a ladder without one keeps one head. `execute` settles
        // the figure before recording (plan 26's quiet point).
        let llc = if schedule.is_fixed() {
            0
        } else {
            self.be.llc().bytes.unwrap_or(0)
        };
        let gqa = crate::kernels::attn_decode_gqa_heads(schedule, nh, nkv, hd, window, size, llc);

        let build = crate::kernels::attn_decode_kernel(hd, window > 0, true, gqa);
        build.map(|(n, s)| (n, s, gqa))
    }

    /// [`Self::attn_decode_replay_decision`], recording the group decision this decode tape keeps
    /// ([`Self::take_gqa_decisions`]). Only the lowering call records, so each grouped decode op
    /// adds one entry: [`Self::attn_split_replay_gqa_heads`] asks for the decision without it.
    #[allow(clippy::too_many_arguments)]
    fn attn_decode_replay_kernel(
        &self,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        window: usize,
        q8: bool,
        bda: bool,
    ) -> Option<(&'static str, &'static [u32], usize)> {
        let decision =
            self.attn_decode_replay_decision(kv_len, nh, nkv, hd, chunk, window, q8, bda);
        if let Some((_, _, gqa)) = decision {
            self.gqa.borrow_mut().push(crate::kernels::DecodeGqa {
                nh,
                nkv,
                hd,
                window,
                element: if q8 { 1 } else { 2 },
                heads: gqa,
            });
        }
        decision
    }

    /// The query heads one replay split-K pass-1 workgroup takes for this shape (1 unless the
    /// `attn_split.decode_gqa_heads` builds serve it): the prologue recorded for those passes
    /// ([`Self::attn_live_prologue`]) gets `nh` divided by it. `q8` is a Q8_0 KV cache, `bda`
    /// whether the pass reads K/V by device address ([`Self::attn_kv_split_dynac_at`]).
    #[allow(clippy::too_many_arguments)]
    pub fn attn_split_replay_gqa_heads(
        &self,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        window: usize,
        q8: bool,
        bda: bool,
    ) -> usize {
        self.attn_decode_replay_decision(kv_len, nh, nkv, hd, chunk, window, q8, bda)
            .map_or(1, |(_, _, gqa)| gqa)
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_kv_split_dyn_inner(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        params: &dyn Buffer,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
        // #74 slice 2: Some((k_addr, v_addr)) selects the `-DKV_BDA` twins; None keeps bound SSBOs.
        kv_addr: Option<(u64, u64)>,
    ) {
        assert_split_limits("attn_kv_split_dyn", hd, chunk, n_chunks);
        let bda = kv_addr.is_some();
        let (p1name, p1spv) = match (crate::kernels::attn_hd_spec_disabled(self.vk()), bda) {
            (true, false) => (
                "attn_partial_dyn_nohd",
                crate::kernels::attn_partial_dyn_nohd_spv(),
            ),
            (true, true) => (
                "attn_partial_dyn_nohd_bda",
                crate::kernels::attn_partial_dyn_nohd_bda_spv(),
            ),
            (false, false) => ("attn_partial_dyn", crate::kernels::attn_partial_dyn_spv()),
            (false, true) => (
                "attn_partial_dyn_bda",
                crate::kernels::attn_partial_dyn_bda_spv(),
            ),
        };
        // Same fix as `attn_kv_split_dynac` above: attn_partial.comp's PC block is always 44
        // bytes (60 under -DKV_BDA); a shorter declared range fails
        // VUID-VkComputePipelineCreateInfo-layout-10069 even though `cap`/`pos`/`rows` are dead
        // code in this (`-DUSE_PARAMS`, no `-DSELF_CHUNK`) variant.
        let plen: usize = if bda { 60 } else { 44 };
        let k1 = self.be.kernel_sg(p1name, p1spv, 7, plen as u32, 32);
        let mut p1 = [0u8; 60];
        // [0..4] kv_len: unused (from params)
        p1[4..8].copy_from_slice(&(nh as u32).to_ne_bytes());
        p1[8..12].copy_from_slice(&(nkv as u32).to_ne_bytes());
        p1[12..16].copy_from_slice(&(hd as u32).to_ne_bytes());
        p1[16..20].copy_from_slice(&(chunk as u32).to_ne_bytes());
        p1[20..24].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p1[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        p1[28..32].copy_from_slice(&scale.to_ne_bytes());
        if let Some((k_addr, v_addr)) = kv_addr {
            p1[44..48].copy_from_slice(&(k_addr as u32).to_ne_bytes());
            p1[48..52].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
            p1[52..56].copy_from_slice(&(v_addr as u32).to_ne_bytes());
            p1[56..60].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        }
        self.math(om::ATTN_F32);
        self.dispatch(
            k1,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(params),
                Self::vkb(pm),
                Self::vkb(pl),
                Self::vkb(pacc),
            ],
            3,
            &p1[..plen],
            (nh * n_chunks) as u32,
        );
        // pass 2: combine (structure-only, unchanged from the push-constant path)
        let k2 = self
            .be
            .kernel("attn_combine", crate::kernels::attn_combine_spv(), 4, 16);
        let ntile = if hd.is_multiple_of(4) { 4u32 } else { 1u32 };
        // attn_combine.comp splits hd as `hdt = hd/ntile`; a non-divisor ntile drops the top
        // hd-ntile*hdt dims (left uninitialized). ntile is 4 only when hd%4==0, else 1, so hd%ntile==0
        // always holds — this pins that invariant at the call site (never fires for shipped hd).
        debug_assert!(
            hd.is_multiple_of(ntile as usize),
            "attn_combine: hd ({hd}) must be a multiple of ntile ({ntile}); hdt=hd/ntile would drop dims"
        );
        let mut p2 = [0u8; 16];
        p2[0..4].copy_from_slice(&(nh as u32).to_ne_bytes());
        p2[4..8].copy_from_slice(&(hd as u32).to_ne_bytes());
        p2[8..12].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p2[12..16].copy_from_slice(&ntile.to_ne_bytes());
        self.neutral();
        self.dispatch(
            k2,
            &[Self::vkb(pm), Self::vkb(pl), Self::vkb(pacc), Self::vkb(o)],
            1,
            &p2,
            nh as u32 * ntile,
        );
    }
}
