//! The `Recorder`'s split-KV decode attention at a known depth.

use super::*;

/// What [`Recorder::attn_split_decode_build`] decides from: the arguments of
/// `attn_kv_split_impl` of the same names, and `bda`, whether K and V are read by address.
struct SplitDecode {
    batched: bool,
    bda: bool,
    kv_ml: Option<infr_core::DType>,
    k_q8: bool,
    v_q8: bool,
    rows: usize,
    canvas_lo: Option<usize>,
    kv_len: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    chunk: usize,
    window: usize,
    cap: usize,
    pos: usize,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// Flash-decoding attention (q_len==1): split the KV range into `n_chunks` chunks of `chunk`,
    /// compute per-chunk softmax partials in parallel (`pm`/`pl`/`pacc`), then combine into `o`.
    /// Parallelizes attention across `nh*n_chunks` workgroups so it stays fast at long context.
    /// Bound-SSBO K/V reads (bindings 1/2). See [`Self::attn_kv_split_at`] for the #74-slice-2
    /// pointer-read twin.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
            window, canvas_lo, k_q8, v_q8, cap, batched, None, None, None, None,
        );
    }

    /// Fused `-DQ8` twin of [`Self::attn_kv_split`]: pass 2 runs `attn_combine_q8`, writing `o`
    /// AND the Q8 activation blocks `(qa, dact, sact)` in one dispatch.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn attn_kv_split_q8(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        o: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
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
            None,
            None,
            Some([qa, dact, sact]),
            None,
        );
    }

    /// `-DKV_BDA` twin of [`Self::attn_kv_split`] (#74 slice 2): the flash-decoding partial pass
    /// reads the K/V cache by 64-bit device address (`k_addr`/`v_addr`, kv_addr.glsl) instead of the
    /// bound SSBOs at slots 1/2. Bit-identical to the bound build (proven by kv_addr_parity.rs). `kc`/
    /// `vc` stay BOUND at 1/2 as INERT descriptors the `-DKV_BDA` shader never reads — solely so
    /// `Recorder::sync`'s hazard tracker still orders this read after the KV store's write (a BDA read
    /// is invisible to the descriptor tracker). The combine pass (pass 2) reads no KV and is unchanged.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
            None,
            None,
        );
    }

    /// Fused `-DQ8` twin of [`Self::attn_kv_split_at`]: pass 2 runs `attn_combine_q8`, writing
    /// `o` AND the Q8 activation blocks `(qa, dact, sact)` in one dispatch.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn attn_kv_split_at_q8(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        k_addr: u64,
        v_addr: u64,
        o: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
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
            Some([qa, dact, sact]),
            None,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub(crate) fn attn_kv_split_impl(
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
        // Fused `-DQ8` pass-2 output `(qa, dact, sact)`; None keeps plain `attn_combine`.
        q8_out: Option<[&dyn Buffer; 3]>,
        // Optional per-head attention sinks `[nh]` folded in pass 2 (`attn_combine -DSINKS`).
        sinks: Option<&dyn Buffer>,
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
                crate::kernels::attn_hd_spec_disabled(self.tuning()),
            )
        } else {
            match (k_q8, v_q8) {
                (false, false) if crate::kernels::attn_hd_spec_disabled(self.tuning()) => {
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
        let (mrows_sg, mrows_gqa, p1name, p1spv) =
            self.attn_split_batched_build(batched, bda, nh, nkv, hd, (p1name, p1spv));
        let (fast, gqa) = self.attn_split_decode_build(SplitDecode {
            batched,
            bda,
            kv_ml,
            k_q8,
            v_q8,
            rows,
            canvas_lo,
            kv_len,
            nh,
            nkv,
            hd,
            chunk,
            window,
            cap,
            pos,
        });
        let gqa = if fast.is_some() { gqa } else { mrows_gqa };
        let (p1name, p1spv) = fast.unwrap_or((p1name, p1spv));
        // The -DKV_BDA push grows by k_lo/k_hi/v_lo/v_hi (uvec2 splits) → 60 bytes; the bound push is
        // the base 44. n_buf stays 6 (q, kc, vc, pm, pl, pacc): kc/vc are inert-but-bound under BDA.
        let plen: usize = if bda { 60 } else { 44 };
        let p1_sg = if batched { mrows_sg } else { self.native_sg() };
        let p1_params = crate::kernels::attn_decode_kernel_params(
            p1name,
            p1_sg,
            self.capped_warps(p1_sg, crate::kernels::ATTN_DECODE_WG),
        );
        let k1 = self
            .be
            .kernel_params(p1name, p1spv, 6, plen as u32, p1_params);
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
            canvas_lo.map_or(0, |lo| lo as u32 + 1)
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
        self.attn_split_combine([pm, pl, pacc], o, rows, nh, hd, n_chunks, q8_out, sinks);
    }

    /// The rows-batched side of [`Self::attn_kv_split_impl`]: the subgroup width its kernel is
    /// pinned to, the query heads a workgroup takes, and the pass-1 build, which is `per_row`
    /// unless `batched`.
    fn attn_split_batched_build(
        &self,
        batched: bool,
        bda: bool,
        nh: usize,
        nkv: usize,
        hd: usize,
        per_row: (&'static str, &'static [u32]),
    ) -> (u32, usize, &'static str, &'static [u32]) {
        let (p1name, p1spv) = per_row;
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
                hd,
            )
        } else {
            1
        };
        let (p1name, p1spv) = if batched {
            crate::kernels::attn_mrows_kernel(mrows_gqa, bda, mrows_sg, hd)
                .expect("attn_mrows_gqa_heads returns a built count")
        } else {
            (p1name, p1spv)
        };
        (mrows_sg, mrows_gqa, p1name, p1spv)
    }

    /// The decode-only pass-1 build [`Self::attn_kv_split_impl`] takes in place of the
    /// per-row one, or `None`, and the query heads each of its workgroups takes (1 when this
    /// is not a decode-only call).
    fn attn_split_decode_build(
        &self,
        call: SplitDecode,
    ) -> (Option<(&'static str, &'static [u32])>, usize) {
        let SplitDecode {
            batched,
            bda,
            kv_ml,
            k_q8,
            v_q8,
            rows,
            canvas_lo,
            kv_len,
            nh,
            nkv,
            hd,
            chunk,
            window,
            cap,
            pos,
        } = call;
        // docs/backlog/decode-at-depth-workgroup-width.md slice 3a — DECODE-ONLY pass 1
        // (`attn_decode.comp`). Same chunk policy, same pm/pl/pacc layout, same 60-byte BDA push,
        // same 6 bindings, so this is a kernel swap; pass 2 (`attn_split_combine`) is untouched.
        // The grid is attn_partial's unless a `-DGQA_G` build takes several heads per workgroup
        // (`gqa` below), which divides its head count. It is `attn_partial_bda`'s hd=128 f16 inner
        // loop with every other arm deleted, which is worth 120 → 96 VGPRs and 4.75 → 2.75 KB LDS
        // (occupancy 12 → 16 waves/SIMD). The reduction is the same plain `subgroupAdd`; nothing
        // pins the driver's rounding, so both are held to the reference within its bound
        // (`kernel_precision/attention/decode.rs`).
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
            // attn_split.hd_spec=false exists to A/B the hd 256/512 specialization against the
            // general runtime-hd4 loops; the family's hd256/hd512 builds ARE that specialization,
            // so honor the parameter by falling back to `attn_partial_nohd_bda` for those dims.
            // hd == 128 is unaffected by NO_HD_SPEC either way.
            && (hd == 128 || !crate::kernels::attn_hd_spec_disabled(self.tuning()));
        // Query heads per workgroup: the `-DGQA_G` builds take several heads of one kv head, so
        // the caller's grid has nh/gqa workgroups per chunk.
        let gqa = if decode_only {
            let schedule = &self.tuning().attn_decode_gqa_heads;
            let size =
                crate::kernels::decode_kv_bytes(kv_len, nkv, hd, if k_q8 || v_q8 { 1 } else { 2 });
            // A fixed value needs no figure; reading it here is what can run the cache sweep, so
            // `execute` settles it before recording (its quiet point: nothing is in flight).
            let llc = if schedule.is_fixed() {
                0
            } else {
                self.be.llc().bytes.unwrap_or(0)
            };
            crate::kernels::attn_decode_gqa_heads(
                schedule,
                nh,
                nkv,
                hd,
                window,
                size,
                llc,
                self.be.tuning().attn_decode_g4_rowsplit,
            )
        } else {
            1
        };
        let fast = if decode_only {
            crate::kernels::attn_decode_kernel(
                hd,
                window > 0,
                false,
                gqa,
                self.be.tuning().attn_decode_short_pipeline.covers(hd),
                self.be.tuning().attn_decode_g4_rowsplit,
            )
        } else {
            None
        };
        (fast, gqa)
    }

    /// Pass 2 of [`Self::attn_kv_split_impl`]: merges each (row, head)'s `n_chunks` partials
    /// into `o` (and, when `q8_out` is `Some`, quantizes `o` into `(qa, dact, sact)` in place).
    #[expect(
        clippy::too_many_arguments,
        reason = "partials, output, shape, and optional fused Q8 output triple"
    )]
    pub(super) fn attn_split_combine(
        &self,
        [pm, pl, pacc]: [&dyn Buffer; 3],
        o: &dyn Buffer,
        rows: usize,
        nh: usize,
        hd: usize,
        n_chunks: usize,
        q8_out: Option<[&dyn Buffer; 3]>,
        sinks: Option<&dyn Buffer>,
    ) {
        // pass 2: combine — split each (row, head)'s hd outputs across `ntile` workgroups for
        // occupancy. The combine is row-agnostic: rows*nh independent [n_chunks] partial sets.
        let ntile = attn_combine_ntile(hd, q8_out.is_some());
        // attn_combine.comp splits hd as `hdt = hd/ntile`; a non-divisor ntile drops the top
        // hd-ntile*hdt dims (left uninitialized). ntile is 4 only when hd%4==0 (or 4/2/1 with
        // hdt%32==0 for `-DQ8`), else 1, so hd%ntile==0 always holds — this pins that invariant
        // at the call site (never fires for shipped hd).
        debug_assert!(
            hd.is_multiple_of(ntile as usize),
            "attn_combine: hd ({hd}) must be a multiple of ntile ({ntile}); hdt=hd/ntile would drop dims"
        );
        let mut p2 = [0u8; 20];
        p2[0..4].copy_from_slice(&((rows * nh) as u32).to_ne_bytes());
        p2[4..8].copy_from_slice(&(hd as u32).to_ne_bytes());
        p2[8..12].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p2[12..16].copy_from_slice(&ntile.to_ne_bytes());
        p2[16..20].copy_from_slice(&(nh as u32).to_ne_bytes());
        let p2_len = if sinks.is_some() { 20 } else { 16 };
        if let Some([qa, dact, sact]) = q8_out {
            self.attn_combine_q8(
                [pm, pl, pacc],
                sinks,
                [o, qa, dact, sact],
                rows * nh,
                hd,
                ntile,
                &p2[..p2_len],
            );
        } else if let Some(sk) = sinks {
            let k2 = self.be.kernel(
                "attn_combine_sinks",
                crate::kernels::attn_combine_sinks_spv(),
                5,
                20,
            );
            self.neutral();
            self.dispatch_wide(
                k2,
                &[
                    Self::vkb(pm),
                    Self::vkb(pl),
                    Self::vkb(pacc),
                    Self::vkb(sk),
                    Self::vkb(o),
                ],
                1,
                &p2[..20],
                (rows * nh) as u32 * ntile,
            );
        } else {
            let k2 = self
                .be
                .kernel("attn_combine", crate::kernels::attn_combine_spv(), 4, 16);
            self.neutral();
            self.dispatch_wide(
                k2,
                &[Self::vkb(pm), Self::vkb(pl), Self::vkb(pacc), Self::vkb(o)],
                1,
                &p2[..16],
                (rows * nh) as u32 * ntile,
            );
        }
    }

    /// Fused `-DQ8` pass 2 of [`Self::attn_split_combine`]: merges partials into `o` and quantizes
    /// `o` into `(qa, dact, sact)` in one wave32 dispatch.
    #[expect(
        clippy::too_many_arguments,
        reason = "partials, optional sinks, fused Q8 outputs, shape, and push bytes"
    )]
    fn attn_combine_q8(
        &self,
        [pm, pl, pacc]: [&dyn Buffer; 3],
        sinks: Option<&dyn Buffer>,
        [o, qa, dact, sact]: [&dyn Buffer; 4],
        rows_nh: usize,
        hd: usize,
        ntile: u32,
        p2: &[u8],
    ) {
        assert!(
            hd > 0 && (hd / ntile as usize).is_multiple_of(32),
            "attn_combine_q8: tile width hd/ntile ({hd}/{ntile}) must be a positive multiple of 32"
        );
        if let Some(sk) = sinks {
            let k2 = self.be.kernel_params(
                "attn_combine_q8_sinks",
                crate::kernels::attn_combine_q8_sinks_spv(),
                8,
                20,
                crate::spec::KernelParams::single(self.native_sg(), 1),
            );
            self.rounds_tail(Rounds::ActInt8(Q8_PLAIN), Outputs::RESULT_THEN_Q8);
            self.dispatch_wide(
                k2,
                &[
                    Self::vkb(pm),
                    Self::vkb(pl),
                    Self::vkb(pacc),
                    Self::vkb(sk),
                    Self::vkb(o),
                    Self::vkb(qa),
                    Self::vkb(dact),
                    Self::vkb(sact),
                ],
                4,
                p2,
                rows_nh as u32 * ntile,
            );
        } else {
            let k2 = self.be.kernel_params(
                "attn_combine_q8",
                crate::kernels::attn_combine_q8_spv(),
                7,
                16,
                crate::spec::KernelParams::single(self.native_sg(), 1),
            );
            self.rounds_tail(Rounds::ActInt8(Q8_PLAIN), Outputs::RESULT_THEN_Q8);
            self.dispatch_wide(
                k2,
                &[
                    Self::vkb(pm),
                    Self::vkb(pl),
                    Self::vkb(pacc),
                    Self::vkb(o),
                    Self::vkb(qa),
                    Self::vkb(dact),
                    Self::vkb(sact),
                ],
                4,
                p2,
                rows_nh as u32 * ntile,
            );
        }
    }
}
