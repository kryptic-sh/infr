//! Which kernel serves one attention op: the record-once decode's and the static recording's
//! choice. Nothing here records; [`Recording`] does.

use super::*;

/// Device/config/tuning inputs for attention route selection, usable both with a live
/// [`VulkanBackend`] and in CPU-only scratch planning tests.
#[derive(Clone, Copy)]
pub(in crate::adapter) struct AttnRouteEnv<'a> {
    pub(in crate::adapter) caps: &'a infr_core::backend::Capabilities,
    pub(in crate::adapter) vk: &'a infr_core::config::VulkanCfg,
    pub(in crate::adapter) kv_inline_decode: bool,
    pub(in crate::adapter) tuning: &'a crate::tuning::Tuning,
    pub(in crate::adapter) max_shared: u32,
}

impl<'a> AttnRouteEnv<'a> {
    pub(in crate::adapter) fn of(be_: &'a VulkanBackend) -> Self {
        Self {
            caps: be_.caps(),
            vk: &be_.cfg().kernels.vulkan,
            kv_inline_decode: be_.cfg().kv.inline_decode,
            tuning: be_.tuning(),
            max_shared: be_.max_shared_memory_bytes(),
        }
    }
}

/// The record-once decode's split-K sizing and which of its two kernels serves it.
pub(in crate::adapter) struct ReplayRoute {
    pub(super) window: usize,
    /// The score scale as pushed: 0.0 stands for the kernel's default `1/√hd`.
    pub(super) pscale: f32,
    pub(super) chunk: usize,
    pub(super) n_chunks: usize,
    /// Coupled KV cache dtype (`F16`, `Q8_0`, `F32`, `Bf16`, or inline low-bit `Q4_0`..`Iq4Nl`).
    pub(super) kv_dt: infr_core::DType,
    /// Split-K, else the scalar decode.
    pub(in crate::adapter) split: bool,
}

/// What a static recording of one attention op does.
pub(in crate::adapter) struct StaticRoute {
    pub(super) kdt: infr_core::DType,
    pub(super) vdt: infr_core::DType,
    /// Whether the K side is first expanded into an f16 scratch.
    pub(in crate::adapter) deq_k: bool,
    /// Whether the V side is first expanded into an f16 scratch.
    pub(in crate::adapter) deq_v: bool,
    /// Elements each expanded side holds.
    pub(in crate::adapter) ne: usize,
    /// Whether the tier's K read is native Q8.
    pub(super) k_q8_eff: bool,
    /// Whether the tier's V read is native Q8.
    pub(super) v_q8_eff: bool,
    pub(in crate::adapter) tier: Tier,
}

/// The kernel tier of a static recording, with what only its recording reads.
pub(in crate::adapter) enum Tier {
    /// No tier takes the shape: the recording fails, after the prepass.
    Unserved,
    Flash(FlashTier),
    Nonfa {
        nonfa_f16: bool,
    },
    NcFa,
    SplitK(SplitTier),
    Scalar,
}

/// The coopmat flash prefill's variant.
#[derive(Clone, Copy)]
pub(in crate::adapter) struct FlashTier {
    pub(in crate::adapter) flash_fold: Option<(u32, u32)>,
    pub(in crate::adapter) flash_stage: crate::recorder::FlashStage,
    pub(in crate::adapter) kv_coopmat_bda: bool,
    pub(super) flash_scale: f32,
}

/// The static split-K tier's sizing and variant.
#[derive(Clone, Copy)]
pub(in crate::adapter) struct SplitTier {
    pub(in crate::adapter) chunk: usize,
    pub(in crate::adapter) span: usize,
    pub(super) canvas_lo: Option<usize>,
    pub(super) batched_attn: bool,
    pub(super) decode_inline: bool,
}

/// What the coopmat flash prefill would do with this op.
struct FlashGate {
    /// The flash geometry holds, whatever the KV formats are.
    geom: bool,
    /// The block format the flash kernel decodes itself, skipping the prepass.
    deq_fmt: Option<infr_core::DType>,
    tier: FlashTier,
}

/// How each KV side is read by the static tiers.
#[derive(Clone, Copy)]
struct KvSides {
    deq_k: bool,
    deq_v: bool,
    k_q8_eff: bool,
    v_q8_eff: bool,
}

/// The keys a static split-K reads and which of its builds takes them.
struct KeySpan {
    canvas_lo: Option<usize>,
    batched_attn: bool,
    swa_window: usize,
    span: usize,
}

/// The non-FA coopmat tier's answer for this op.
struct NonfaGate {
    /// `None` where the shape does not reach the tier.
    route: Option<NonfaRoute>,
    /// The bytes one storage binding spans.
    bind_range: u64,
    /// The tier refused its score tile for that range.
    nonfa_too_big: bool,
}

/// The record-once decode's route.
pub(super) fn replay(be_: &VulkanBackend, graph: &Graph, a: &AttnCall<'_>) -> ReplayRoute {
    replay_with(AttnRouteEnv::of(be_), graph, a)
}

/// Pure version of [`replay`] taking [`AttnRouteEnv`].
pub(in crate::adapter) fn replay_with(
    env: AttnRouteEnv<'_>,
    graph: &Graph,
    a: &AttnCall<'_>,
) -> ReplayRoute {
    let AttnCall {
        k_cache,
        v_cache,
        nkv,
        hd,
        scale,
        mask,
        ..
    } = *a;
    let kdt = graph.desc(*k_cache).dtype;
    let vdt = graph.desc(*v_cache).dtype;
    let kv_ml = (kdt == vdt && is_kv_inline_replay(kdt)).then_some(kdt);
    let kv_dt = if kdt == vdt {
        kdt
    } else {
        infr_core::DType::F16
    };
    // Eligibility guarantees rows==1. Scale rides a push constant (gemma4 uses 1.0;
    // 0.0 → kernel default 1/√hd) and SWA windows ride the window-aware prologue +
    // partial kernel, so gemma-family decode replays too.
    let window = match mask {
        AttnMask::Causal => 0usize,
        AttnMask::SlidingWindow(w) => *w,
        // Record-once decode replay is rows==1 causal-only (DiffusionGemma canvas
        // denoise and bidirectional masks never reach this path) — 0 is a placeholder.
        AttnMask::Canvas { .. }
        | AttnMask::BidirectionalSwa(_)
        | AttnMask::BidirectionalLeftWindow(_)
        | AttnMask::BidirectionalAlibi { .. } => 0usize,
    };
    let def_scale = (*scale - 1.0 / (hd as f32).sqrt()).abs() < 1e-6;
    let pscale = if def_scale { 0.0 } else { *scale };
    // Flash-decoding split-K: the scalar attn_kv_dyn launches only nh workgroups
    // and rescans the whole cache per token — decode slowed ~4x from kv 100→600 on the
    // seam replay path. `chunk`/`n_chunks` are push constants (dispatch structure), so
    // bake the WORST CASE from the bound cache's capacity: chunks past the live kv_len
    // (read from `params` at replay) produce zero-weight partials (m=-3e38, l=0) the
    // combine ignores. attn_combine's shared array caps n_chunks at 512 → scale chunk
    // with capacity. Scratch is plan-held (`transient`), so replay reuses it.
    // NOTE `cap_rows` (row capacity, chunk sizing) vs `cap` (ELEMENT capacity, the
    // planar-Q8 scales-region base push constant): shadowing the latter with the
    // former here is exactly the bug that garbled Q8 KV under record-once replay.
    let cap_rows = graph.desc(*k_cache).numel() / (nkv * hd);
    // Baked MIN chunk, rising only when the capacity would exceed the
    // ATTN_MAX_CHUNKS scratch/combine cap; the kernel derives the effective adaptive
    // chunk from the live kv_len each token, so one recorded plan serves every depth.
    let chunk = crate::attn_chunk::baked_min_chunk(cap_rows, env.tuning.attn_decode_min_chunk);
    let n_chunks = infr_core::tier::n_chunks(cap_rows, chunk);
    // A cache past `ATTN_PARTIAL_MAX_CHUNK * ATTN_MAX_CHUNKS` rows bakes a chunk the
    // partial kernel cannot stage; it takes the scalar decode instead. Inline low-bit replay
    // (`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`IQ4_NL`) always takes split-K (even at `n_chunks == 1`)
    // because only `attn_partial_dynac_ml_*` carries its inline decoder.
    let split = hd % 4 == 0
        && hd <= 512
        && (n_chunks > 1 || kv_ml.is_some())
        && chunk <= ATTN_PARTIAL_MAX_CHUNK;
    ReplayRoute {
        window,
        pscale,
        chunk,
        n_chunks,
        kv_dt,
        split,
    }
}

/// The static recording's route: how each KV side is read, then the first tier that takes the
/// shape of flash, non-FA coopmat, non-coopmat flash, split-K and the scalar `attn_kv`.
pub(super) fn static_route(be_: &VulkanBackend, graph: &Graph, a: &AttnCall<'_>) -> StaticRoute {
    static_route_with(AttnRouteEnv::of(be_), graph, a)
}

/// Pure version of [`static_route`] taking [`AttnRouteEnv`].
pub(in crate::adapter) fn static_route_with(
    env: AttnRouteEnv<'_>,
    graph: &Graph,
    a: &AttnCall<'_>,
) -> StaticRoute {
    let AttnCall {
        k_cache,
        v_cache,
        rows,
        kv_len,
        nkv,
        hd,
        att_cap_rows,
        ..
    } = *a;
    let kdt = graph.desc(*k_cache).dtype;
    let vdt = graph.desc(*v_cache).dtype;
    let decode_inline = decode_inline(env, a, kdt, vdt);
    // How far past kv_len each coopmat prefill tier reads K/V: shared by its gate below
    // and by the dequant scratch sizing, so the two cannot disagree.
    let flash_read_rows = kv_len.div_ceil(FLASH_KV_TILE) * FLASH_KV_TILE;
    let nonfa_read_rows = kv_len.div_ceil(NONFA_KV_TILE) * NONFA_KV_TILE;
    let flash = flash_gate(env, graph, a, kdt, vdt, flash_read_rows);
    let sides = kv_sides(a, kdt, vdt, decode_inline, flash.deq_fmt);
    let KvSides {
        deq_k,
        deq_v,
        k_q8_eff,
        v_q8_eff,
    } = sides;
    // Prefill, causal, hd <= 128 (multiple of 16) or hd == 256 (see `flash_gate`):
    // FlashAttention-2 (split-K online softmax, no materialized [m,kv] scores), at any
    // score scale (a push constant). The flash kernel reads/writes ceil(rows/64)*64
    // q/dst rows, so require 64-row-padded buffers (Internal). Flash IS the K-tile shape — K/V
    // streamed once per row-tile, padded rows only waste ALU — so at depth it beats
    // the per-row split kernel well below a full 64-row tile. Measured crossover
    // (0.6B, 7900 XTX): flash wins from rows>=24 at kv>=8192 (pp24@8k +13%,
    // pp32@16k +55%) but LOSES to split at kv=4096 up through rows=32 — hence the
    // two-tier floor (`flash_prefill_covers`); `nc_fa_ok` below shares it with its own
    // head-rows floor.
    // attn_flash*/attn_qk*/attn_pv* are ALL coopmat SPIR-V (see the module doc / audit
    // for this fallback ladder) — `flash_ok`/`nonfa_ok` additionally require
    // `caps.f16_coopmat` so a device without the feature never gets one
    // dispatched (RADV silently executes coopmat SPIR-V even with the feature bit
    // off, so "it ran" isn't proof; other drivers fault). Gated false, both fall
    // through to `split_ok`/the final `else` — `attn_kv_split`/`attn_kv`,
    // already the scalar decode/short-prefill path, dispatch with no coopmat and no
    // row-count ceiling, so they're a correct (if slower) fallback for ANY `rows`.
    let flash_ok = flash.geom && !(k_q8_eff || v_q8_eff);
    let keys = key_span(env, graph, a, sides);
    let KeySpan {
        canvas_lo,
        batched_attn,
        swa_window,
        span,
    } = keys;
    let nonfa = nonfa_gate(env, graph, a, flash_ok, sides, &keys, nonfa_read_rows);
    let NonfaGate {
        route,
        nonfa_too_big,
        ..
    } = nonfa;
    let nonfa_f16 = route == Some(NonfaRoute::NonfaF16);
    let nonfa_ok = matches!(route, Some(NonfaRoute::Nonfa)) || nonfa_f16;
    // Ring cache: only att_cap_rows rows exist — dequant the WHOLE ring (element i →
    // element i keeps the ring layout, so the f16 scratch is read with the same
    // row-modulo mapping as the cache itself). Identity on full-context caches.
    // The coopmat tier picked above reads K in whole tiles past kv_len (its gate bounds
    // that padded read by att_cap_rows; softmax masks those scores), so the scratch
    // covers exactly that padded read, filled from the cache's own rows past kv_len
    // (zero from allocation, or stale store output). Its V reads stop at kv_len (the
    // flash kernels stage V past it as zeros, attn_pv neither reads nor sums it); the
    // V scratch is sized the same. Every other tier reads only up to kv_len.
    let deq_rows = if flash_ok {
        flash_read_rows
    } else if nonfa_ok {
        nonfa_read_rows
    } else {
        kv_len
    };
    let ne = deq_rows.min(att_cap_rows) * nkv * hd;
    // NON-COOPMAT flash tier (`attn_nc_fa.comp`, the attention companion of the
    // `nc_mmq`/`nc_fma` GEMM tier): flash/nonfa above are coopmat SPIR-V, so a device
    // without the feature (Intel Arc/ANV) previously ran ALL prefill attention on the
    // scalar per-row `attn_kv` (31% of knob pp512 on Qwen3-14B) or, for rows<64 /
    // ring-past shapes, the split-K path. This shared-memory fma tile (no subgroup ops,
    // shared memory within `NC_FA_ROWS64_SHARED_BYTES`) takes the flash tier's row
    // floor with its own head-rows floor (`nc_fa_admits`); unlike flash/nonfa it
    // handles SWA windows AND ring caches (attn_partial's `cap` row-modulo mapping), so
    // ring-past prefill rides it too. f16 KV only — quantized KV was already dequanted
    // to the f16 ring-layout scratch by the prepass at rows>1 (`k/v_q8_eff` false by
    // construction), and the gate keeps the exclusion explicit. No Internal-buffer
    // requirement: the kernel guards pad-row reads/writes itself. Exercisable on
    // coopmat hardware via INFR_COOPMAT=0; INFR_NC_FA=0 disables the arm (A/B
    // against the scalar/split floor).
    let bidir = matches!(
        a.mask,
        AttnMask::Canvas { .. }
            | AttnMask::BidirectionalSwa(_)
            | AttnMask::BidirectionalLeftWindow(_)
            | AttnMask::BidirectionalAlibi { .. }
    );
    let nc_fa_bidir_ok = bidir
        && a.sinks.is_none()
        && a.key_bias.is_none()
        && hd > 0
        && hd <= 512
        && hd.is_multiple_of(4)
        && !(k_q8_eff || v_q8_eff)
        && env.vk.nc_fa;
    let nc_fa_ok = nc_fa_bidir_ok
        || (!flash_ok
            && !nonfa_ok
            && !bidir
            && nc_fa_admits(
                rows,
                nkv,
                hd,
                kv_len,
                env.caps.f16_coopmat(),
                false,
                k_q8_eff || v_q8_eff,
                env.vk.nc_fa,
                graph.mtp_verify,
                env.tuning,
            ));
    // SWA ring layer past its wrap (kv_len outran the ring's rows): the coopmat
    // prefill tiers were gated off above (no ring row mapping in their tile loads),
    // so the split-K path must take EVERY row count here — the scalar attn_kv
    // fallback at prefill row counts (1024 rows x deep kv) is a guaranteed TDR.
    let ring_past = swa_window > 0 && kv_len > att_cap_rows;
    // Capacity-limited prefill on a FULL-CONTEXT (non-ring) cache: `nonfa_ok` above
    // pads its K-tile read up to a whole 256-row tile (`kv_len.div_ceil(256)*256`),
    // masked in softmax but still a real read — unsafe once that padded width exceeds
    // the cache's declared row capacity, exactly like `ring_past` but without an SWA
    // window. A session's `max_ctx` is sized with only a small slack above the actual
    // prompt length (room for generation, not for 256-row alignment), and the ordinary
    // chunked dense-prefill loop (ubatch-sized chunks) rarely lands a chunk boundary
    // there — but MTP's single un-chunked whole-prompt VERIFY (`generate_mtp_spec_core`'s
    // prime step) is ONE dispatch at rows == kv_len == the whole prompt, so it can park
    // kv_len within one tile-pad of `max_ctx`'s slack (observed: Qwen3.5-4B-MTP bench at
    // d>=3584, kv_len=3591 padding to 3840 against a 3637-row cache — device-lost TDR
    // when this fell through to the scalar `attn_kv` fallback below). Route it to
    // the split-K path instead: `attn_partial`'s `cap` push constant already carries a
    // correct (identity, since kv_len < att_cap_rows always holds) row mapping.
    let cap_short = nonfa_read_rows > att_cap_rows;
    let chunk = split_chunk(env, graph, a, &keys, ring_past, cap_short, &nonfa);
    // ...and the chunk SIZE: a span past both caps (more than a million keys) would
    // need a chunk the partial kernel cannot stage, so it does not take split-K.
    let chunk_max = if batched_attn {
        ATTN_MROWS_CHUNK
    } else {
        ATTN_PARTIAL_MAX_CHUNK
    };
    // Canvas forces the split-K tier regardless of row count (see `canvas_lo` above) —
    // `attn_partial` carries the fixed `lo` override this mask needs; flash/nonfa don't.
    let split_ok = !matches!(
        a.mask,
        AttnMask::BidirectionalSwa(_)
            | AttnMask::BidirectionalLeftWindow(_)
            | AttnMask::BidirectionalAlibi { .. }
    ) && !(bidir && (a.sinks.is_some() || a.key_bias.is_some()))
        && split_k_forced(
            rows,
            canvas_lo.is_some(),
            ring_past,
            cap_short,
            nonfa_too_big,
        )
        && chunk <= chunk_max
        && span > chunk
        && hd % 4 == 0
        && hd <= 512
        && (rows == 1 || !(k_q8_eff || v_q8_eff));
    let tier = if nonfa_unserved(route, chunk, chunk_max) {
        Tier::Unserved
    } else if flash_ok {
        Tier::Flash(flash.tier)
    } else if nonfa_ok {
        Tier::Nonfa { nonfa_f16 }
    } else if nc_fa_ok {
        Tier::NcFa
    } else if split_ok {
        Tier::SplitK(SplitTier {
            chunk,
            span,
            canvas_lo,
            batched_attn,
            decode_inline,
        })
    } else {
        Tier::Scalar
    };
    StaticRoute {
        kdt,
        vdt,
        deq_k,
        deq_v,
        ne,
        k_q8_eff,
        v_q8_eff,
        tier,
    }
}

/// Whether a decode reads a low-bit block cache inline in `attn_partial`, with no prepass.
fn decode_inline(
    env: AttnRouteEnv<'_>,
    a: &AttnCall<'_>,
    kdt: infr_core::DType,
    vdt: infr_core::DType,
) -> bool {
    let AttnCall {
        rows,
        kv_len,
        hd,
        pos,
        mask,
        att_cap_rows,
        ..
    } = *a;
    // Lever 1 (kv-decode-perf-levers #1): DECODE (rows==1) of a mainline low-bit KV cache
    // reads the compact block format INLINE in `attn_partial` (no dequant→f16 prepass,
    // no f16 scratch — the ¼-traffic win at long context). Gate it to the case the
    // split-K decode path definitely handles inline: rows==1, K==V one inline-decode
    // format, hd%4≤512, and the split-K tier is the one that fires. `dec_chunk` below
    // is the chunk the static decode arm computes for the same span, from the same
    // function and floor (`attn_chunk::static_chunk`), so `dec_span > dec_chunk` is
    // that arm's `span > chunk` before its chunk-count cap.
    // Conservatively keep the prepass for ring / capacity-limited caches (`ring_past` /
    // `cap_short`) and for `hd` the split path rejects — those still run correctly (if
    // slower) through the f16 scratch. PREFILL (rows>1) always keeps the prepass (coopmat
    // needs f16; small-m suffix split reads the f16 scratch) — this only touches decode.
    let dec_swa_window = match mask {
        AttnMask::SlidingWindow(w) => *w,
        _ => 0usize,
    };
    let dec_swa_base = if dec_swa_window > 0 {
        (pos + 1).saturating_sub(dec_swa_window)
    } else {
        0
    };
    let dec_span = kv_len - dec_swa_base;
    let dec_chunk = crate::attn_chunk::static_chunk(dec_span, env.tuning.attn_decode_min_chunk);
    // Only exclude a RING cache (SWA past its wrap) — its RROW-wrapped inline read is
    // correct but out of the kv_addr_parity coverage, so keep the prepass there for now.
    // (`cap_short` — the nonfa 256-row PREFILL tile-pad guard — is irrelevant to the
    // rows==1 split-K decode read, which reads exactly kv_len keys ≤ att_cap_rows; gating
    // on it here just disabled inline whenever the cache was sized tightly.)
    let dec_ring_past = dec_swa_window > 0 && kv_len > att_cap_rows;
    rows == 1
        && hd % 4 == 0
        && hd <= 512
        && !dec_ring_past
        && dec_span > dec_chunk
        && kdt == vdt
        && is_kv_inline_decode(kdt)
        // OPT-IN (default OFF): the inline block decode does not beat the
        // dequant→f16 prepass, so it stays behind `kv.inline_decode` for A/B runs.
        && env.kv_inline_decode
}

/// Whether `tid` is an `Internal` tensor whose padded byte allocation covers at least
/// `min_bytes` (so kernels that read/write `ceil(rows/64)*64` rows never overrun a 1-D buffer
/// whose element count happened to be 64-aligned without leading-dim padding).
fn internal_padded_ok(graph: &Graph, tid: TensorId, min_bytes: usize) -> bool {
    matches!(graph.tensors[tid.0 as usize].kind, TensorKind::Internal)
        && crate::adapter::alloc_scratch_bytes(&graph.tensors[tid.0 as usize].desc)
            .is_ok_and(|bytes| bytes >= min_bytes)
}

/// The coopmat flash prefill's geometry and variant, KV formats aside.
fn flash_gate(
    env: AttnRouteEnv<'_>,
    graph: &Graph,
    a: &AttnCall<'_>,
    kdt: infr_core::DType,
    vdt: infr_core::DType,
    flash_read_rows: usize,
) -> FlashGate {
    let AttnCall {
        q,
        dst,
        rows,
        kv_len,
        nh,
        nkv,
        hd,
        scale,
        mask,
        att_cap_rows,
        ..
    } = *a;
    // Lever 2 (`attn_flash.dequant`, kv-decode-perf-levers):
    // dequant-in-flash. When the coopmat flash-prefill geometry holds AND the KV cache
    // is a GGUF block format `flash_dequant_fmt` takes (K==V ∈ {Q4_0,Q4_1,Q5_0,Q5_1}),
    // SKIP the dequant_kv_f16 prepass and let the flash kernel decode the block cache
    // in its QK/PV stage (`attn_flash_warp_deq_*` on the warp path, else
    // `attn_flash_partial`'s staged builds; native_decode `dqblk`, coalesced
    // scale-once). `flash_geom` is exactly flash_ok's geometry minus the quant-eff
    // check; with the prepass skipped and q8-eff forced off in `kv_sides`, flash_ok reduces to
    // `flash_geom`, so the flash arm is guaranteed taken.
    // The GQA fold takes flash-admitted small-m GQA prefills (`rows * nkv
    // >= attn_flash.min_head_rows`, rows below `SPLIT_K_END_ROWS`, `kv_len >=
    // attn_flash.min_kv_deep`)
    // and folds the query-head group into the tile's rows, raising the split count up
    // to `attn_flash.fold_max_splits` to refill the shrunken grid. Shapes below
    // `flash_row_gate` stay on `attn_partial` (measured faster there on 8B pp2@32k and
    // 30B pp8@16k). Planned here so `partials` sizes `flash_po`/`pm`/`pl` for the
    // resolved split count whenever the fold runs.
    let max_shared = env.max_shared;
    let hd256_flash = hd == crate::recorder::ATTN_FLASH_HD256_MAX_HD && env.tuning.flash_hd256;
    let flash_fold = if (hd == 64 || hd == crate::recorder::ATTN_FLASH_MAX_HD || hd256_flash)
        && crate::recorder::flash_warp_on(env.tuning)
    {
        crate::recorder::flash_fold_plan(
            env.tuning,
            max_shared,
            env.caps.compute_units,
            rows,
            nh,
            nkv,
            kv_len,
        )
    } else {
        None
    };
    let mpad = rows.div_ceil(64) * 64;
    let hd64_fold_admit = hd == 64
        && flash_fold.is_some()
        && !keeps_decode_split(rows, graph.mtp_verify)
        && rows.saturating_mul(nkv) >= env.tuning.flash_min_head_rows;
    let flash_row_gate =
        flash_prefill_admits(rows, nkv, kv_len, graph.mtp_verify, env.tuning) || hd64_fold_admit;
    let flash_geom = flash_row_gate
            && ((hd > 0 && hd <= crate::recorder::ATTN_FLASH_MAX_HD && hd.is_multiple_of(16))
                || (hd == crate::recorder::ATTN_FLASH_HD256_MAX_HD && env.tuning.flash_hd256))
            // The flash kernels read K in BN=64 column tiles, so the last tile over-reads up
            // to kv_len.div_ceil(64)*64 rows (masked in softmax, but a real global read the
            // direct coopMatLoad arm can't guard; V past kv_len is staged as zeros
            // instead). Require the PADDED read width to fit the cache's row capacity —
            // the flash analogue of `static_route`'s `cap_short` (nonfa's 256-row guard).
            // Byte-identical to the old `kv_len <= att_cap_rows` whenever att_cap_rows is
            // 64-aligned / has >=64 slack (the golden ctx sizes); only a tightly-sized,
            // non-64-aligned cache (e.g. MTP whole-prompt verify) reroutes to the safe
            // split-K path instead of over-reading past the allocation.
            && flash_read_rows <= att_cap_rows
            && matches!(mask, AttnMask::Causal)
            && env.caps.f16_coopmat()
            && flash_shared_admits(hd, max_shared)
            && internal_padded_ok(graph, *q, mpad * nh * hd * 2)
            && internal_padded_ok(graph, *dst, mpad * nh * hd * 4);
    // The default scale rides as 0.0, which the flash kernels resolve to their own
    // `1/√hd`: that expression is the identity guarantee, since a host-computed value
    // may differ from it in the last bit where the GPU's `sqrt` and divide round
    // their own way.
    let flash_scale = if (*scale - 1.0 / (hd as f32).sqrt()).abs() < 1e-6 {
        0.0
    } else {
        *scale
    };
    // hd=128 has staged/dequant-in-flash/BDA builds; hd=256 has dequant-in-flash builds
    // (`attn_flash_own_bm16_hd256_deq_*`) and bound direct-read (`Off`).
    let hd128 = hd == crate::recorder::ATTN_FLASH_MAX_HD;
    let flash_deq_fmt = if hd128 || hd256_flash {
        flash_dequant_fmt(env.tuning, flash_geom, max_shared, hd, kdt, vdt)
    } else {
        None
    };
    // Coopmat prefill shmem-staging mode (Levers 2 & 5). Dequant wins over the pure-f16
    // stage; f16 `Stage` exists only for hd=128.
    let flash_stage = if let Some(dt) = flash_deq_fmt {
        crate::recorder::FlashStage::Dequant(dt)
    } else if hd128 {
        flash_stage_mode(env.tuning, flash_geom, max_shared, None)
    } else {
        crate::recorder::FlashStage::Off
    };
    // #74 slice 4 resurrection (`attn_flash.kv_bda`, opt-in,
    // default OFF): read the KV cache in the coopmat flash prefill by 64-bit device
    // address instead of bound SSBOs.
    // Only meaningful on the Off (f16) path — the Stage/Dequant builds have no BDA arm — so
    // gate it there. On RADV/RDNA3 this REGRESSES prefill (~0.8x, no saddr from a
    // buffer_reference coopmat base), so it stays off by default; kept for other silicon.
    let kv_coopmat_bda = hd128 && flash_kv_bda(env.tuning, flash_stage);
    FlashGate {
        geom: flash_geom,
        deq_fmt: flash_deq_fmt,
        tier: FlashTier {
            flash_fold,
            flash_stage,
            kv_coopmat_bda,
            flash_scale,
        },
    }
}

/// Which sides take the f16 prepass, and which the tier reads as native Q8.
fn kv_sides(
    a: &AttnCall<'_>,
    kdt: infr_core::DType,
    vdt: infr_core::DType,
    decode_inline: bool,
    flash_deq_fmt: Option<infr_core::DType>,
) -> KvSides {
    let AttnCall {
        rows,
        k_q8,
        v_q8,
        mask,
        ..
    } = *a;
    let bidir = matches!(
        mask,
        AttnMask::Canvas { .. }
            | AttnMask::BidirectionalSwa(_)
            | AttnMask::BidirectionalLeftWindow(_)
            | AttnMask::BidirectionalAlibi { .. }
    );
    // Dequant a quantized KV side → a transient f16 scratch, then run the f16 attention on
    // it. Q8 only dequants on PREFILL (rows>1; decode reads Q8 natively via the coalesced
    // split/scalar kernels — the scalar O(kv²) path TDR-hangs at depth) and for bidirectional
    // encoder masks (whose FlashAttention/scalar builds read f16). The mainline low-bit quants
    // (q4_0/…/iq4_nl) have no native read, so they dequant on EVERY pass (prefill + decode).
    // The persistent cache stays quantized (footprint preserved).
    let deq_k = flash_deq_fmt.is_none()
        && ((k_q8 && (rows > 1 || bidir)) || (is_kv_prepass(kdt) && !decode_inline));
    let deq_v = flash_deq_fmt.is_none()
        && ((v_q8 && (rows > 1 || bidir)) || (is_kv_prepass(vdt) && !decode_inline));
    // A dequanted side reads the f16 scratch; native Q8 read only when not dequanted.
    // Dequant-in-flash reads the quant cache DIRECTLY (neither f16 scratch nor native-Q8
    // planar read), so force q8-eff off — flash_ok then reduces to `flash_geom`.
    let k_q8_eff = flash_deq_fmt.is_none() && k_q8 && !deq_k;
    let v_q8_eff = flash_deq_fmt.is_none() && v_q8 && !deq_v;
    KvSides {
        deq_k,
        deq_v,
        k_q8_eff,
        v_q8_eff,
    }
}

/// The split-K tier's key span, and whether the rows-batched build takes it.
fn key_span(env: AttnRouteEnv<'_>, graph: &Graph, a: &AttnCall<'_>, sides: KvSides) -> KeySpan {
    let AttnCall {
        rows,
        kv_len,
        nkv,
        hd,
        pos,
        mask,
        att_cap_rows,
        ..
    } = *a;
    let KvSides {
        k_q8_eff, v_q8_eff, ..
    } = sides;
    let canvas_lo = match mask {
        AttnMask::Canvas { lo } => Some(*lo),
        _ => None,
    };
    // Settled before the non-FA route, which sizes split-K by the span.
    let batched_attn = batched_attn_ok(
        rows,
        nkv,
        hd,
        kv_len,
        att_cap_rows,
        canvas_lo.is_some(),
        k_q8_eff || v_q8_eff,
        graph.mtp_verify,
        env.tuning,
    );
    // The span the split-K tier reads (window-bounded; see the comment in `split_chunk`, which
    // sizes it).
    let swa_window = match mask {
        AttnMask::SlidingWindow(w) => *w,
        _ => 0,
    };
    let swa_base = if swa_window > 0 && !batched_attn && canvas_lo.is_none() {
        (pos + 1).saturating_sub(swa_window)
    } else {
        0
    };
    let span = kv_len - swa_base;
    KeySpan {
        canvas_lo,
        batched_attn,
        swa_window,
        span,
    }
}

/// The non-FA coopmat prefill's gate and, for a shape that passes it, its route.
fn nonfa_gate(
    env: AttnRouteEnv<'_>,
    graph: &Graph,
    a: &AttnCall<'_>,
    flash_ok: bool,
    sides: KvSides,
    keys: &KeySpan,
    nonfa_read_rows: usize,
) -> NonfaGate {
    let AttnCall {
        q,
        dst,
        rows,
        kv_len,
        nh,
        hd,
        att_cap_rows,
        ..
    } = *a;
    let KvSides {
        k_q8_eff, v_q8_eff, ..
    } = sides;
    let KeySpan {
        batched_attn, span, ..
    } = *keys;
    // Prefill at hd≠128 (qwen35/gemma hd=256): the non-FA coopmat pipeline
    // (attn_qk → softmax → attn_pv) is hd-general and ~an order faster than the scalar
    // attn_kv. Needs 64-row-padded q/dst (Internal buffers are row-padded), so
    // require both to be Internal.
    // DiffusionGemma canvas denoise (docs/models/diffusion-gemma.md): bidirectional, fixed
    // `[lo, kv_len)` reach per row — neither the flash kernel (Causal-only, excluded by its
    // gate) nor `attention_prefill_nonfa`'s per-row causal-end window understand that shape, so
    // gate BOTH off it and force the split-K path in `static_route` (which DOES carry a `lo`
    // override) even though rows=C(=256) would otherwise pick one of these tiers. Perf pass
    // deferred (Phase 4).
    let mpad = rows.div_ceil(64) * 64;
    let nonfa_shape_ok = !flash_ok
            && !matches!(
                a.mask,
                AttnMask::Canvas { .. }
                    | AttnMask::BidirectionalSwa(_)
                    | AttnMask::BidirectionalLeftWindow(_)
                    | AttnMask::BidirectionalAlibi { .. }
            )
            && rows >= SPLIT_K_END_ROWS
            // attn_qk reads K tiles up to ceil(kv_len/256)*256 rows (masked in softmax) —
            // a ring cache past its wrap has neither those rows nor a direct position →
            // row mapping the tile loads could use, so fall to the split path (which has
            // the row-modulo mapping). Full-context caches only hit this within 256 rows
            // of their very end, where the split path is equally correct.
            && nonfa_read_rows <= att_cap_rows
            && hd % 64 == 0
            && hd <= 512
            && !(k_q8_eff || v_q8_eff)
            && env.caps.f16_coopmat()
            && internal_padded_ok(graph, *q, mpad * nh * hd * 2)
            && internal_padded_ok(graph, *dst, mpad * nh * hd * 4);
    // Its score tile grows with the depth and is bound whole: past one binding's
    // range `nonfa_route` takes split-K (which keeps no score matrix, at every row
    // count: `nonfa_too_big` in `static_route`'s `split_ok`) where its partials bind, else the
    // f16-score build of the tier (half the tile).
    let bind_range = u64::from(crate::max_storage_buffer_range());
    let route =
        nonfa_shape_ok.then(|| nonfa_route(nh, rows, kv_len, hd, span, batched_attn, bind_range));
    let nonfa_too_big = matches!(route, Some(NonfaRoute::SplitK | NonfaRoute::AttnKv));
    NonfaGate {
        route,
        bind_range,
        nonfa_too_big,
    }
}

/// The static split-K tier's chunk, bounded in count.
fn split_chunk(
    env: AttnRouteEnv<'_>,
    graph: &Graph,
    a: &AttnCall<'_>,
    keys: &KeySpan,
    ring_past: bool,
    cap_short: bool,
    nonfa: &NonfaGate,
) -> usize {
    let AttnCall {
        rows,
        kv_len,
        nh,
        hd,
        ..
    } = *a;
    let KeySpan {
        canvas_lo,
        batched_attn,
        span,
        ..
    } = *keys;
    let NonfaGate {
        bind_range,
        nonfa_too_big,
        ..
    } = *nonfa;
    // Decode (rows==1) AND small-m suffix prefill (rows 2..63, below the flash/nonfa
    // floor): flash-decoding split-K — each (row, head)'s KV range splits across ~32
    // chunks of workgroups instead of the scalar attn_kv's rows*nh (= nh at
    // decode, ~16 workgroups on a 96-CU GPU; the SHORT TURN suffix shape measured
    // ~2.5ms/layer scalar = 97% of the forward at d4096). attn_partial handles any
    // hd%4==0 ≤ 512 (hd=128 fast path, general path above), any scale (push constant;
    // gemma4 uses 1.0), SWA windows, and per-row causal ends (row r attends
    // ≤ pos + r). Native Q8 reads are decode-only (rows>1 already dequanted to the
    // f16 scratch by the prepass, so k/v_q8_eff are false there by construction).
    // Rows-BATCHED split tier (rows 12..flash-floor at deep kv): one workgroup per
    // (head, chunk) streams K/V once per 4-row group through attn_partial_mrows_c256
    // (7KB LDS). Measured wins over the per-row grid: pp12/16/20@d16384
    // 741->799/822->924/882->1012 t/s, pp16@8k a wash — below rows=12 or kv=8192
    // the per-row grid's extra workgroups fill the DRAM queue better than the
    // bandwidth saving pays. hd<=128 (one q vec4 per lane per row); q8 never reaches
    // rows>1 (the prepass dequants them). `attn_mrows.mode = force` forces the batched tier on
    // (tests / A/B), `off` forces it off.
    // The batched kernel stages chunk scores in 4KB of LDS → chunk 256; the per-row
    // grid keeps the adaptive ~32-chunks policy.
    //
    // Canvas (DiffusionGemma denoise, slice 7 comparative-attribution against the
    // fork's fused flash-attn oracle): the ordinary `kv_len/32` policy is tuned for
    // DEEP decode contexts (splitting a multi-thousand kv_len across ~32 workgroups
    // keeps each one short); at canvas's shallow kv_len (prompt + canvas, a few
    // hundred) it still floors to 64, forcing 5 chunks at kv_len=283 —
    // `attn_kv_split`'s `pm`/`pl`/`pacc` partials are [rows(=canvas), nh,
    // n_chunks, hd], so every extra chunk is 256(canvas)×nh more partial-softmax
    // writes AND combine-side reads, pure overhead vs. a genuine single-pass flash
    // kernel (which the canvas mask shape can't use — see `nonfa_gate`).
    //
    // Probed the chunk COUNT directly (`INFR_CANVAS_CHUNK_N`, kv_len=283, Vulkan0):
    // n=2 (the `split_ok`-minimum, `kv_len>chunk` strictly) REGRESSED — attn_partial
    // 11.7k->13.8us (occupancy loss: workgroups halve from 5 to 2, so each one's
    // longer serial K/V loop outweighs the partial-buffer saving) even though
    // attn_combine dropped (1.36k->0.84k). n=3 was the sweet spot: attn_partial
    // ~11.2k (flat vs baseline) + attn_combine ~1.0k (-27%) = net -6% on the
    // attn_partial+combine pair vs the old 64-floor's n=5. n=4 landed between the two
    // (small net win, less than n=3). Default 3; overridable for future re-tuning at
    // other canvas lengths.
    // SWA chunk-grid base: a sliding-window layer's rows attend only the union span
    // `[max(0, pos+1-window), kv_len)` (row r's window start only moves UP with r), so
    // chunk THAT span instead of `[0, kv_len)` — at pp4@d4096 a gemma SWA layer
    // (window 512) drops from 33 chunks (28 of them empty: launched, barriered,
    // zero-partial-written, combine-read) to ~9. The split-K partial pass is
    // fixed-cost-per-workgroup bound at small m (E2B attn_partial scaled exactly with
    // nh·n_chunks·rows across depths), so empty chunks cost like full ones.
    // `attn_partial.comp`'s static branch derives the SAME base from its existing
    // pos/window push constants (no layout change); the rows-batched mrows kernel and
    // Canvas don't, so they keep the full-range grid (base 0).
    let chunk = if canvas_lo.is_some() && kv_len >= 2 {
        canvas_chunk(kv_len, env.tuning.canvas_chunks)
    } else if batched_attn {
        ATTN_MROWS_CHUNK
    } else if split_k_fixed_chunk(rows, ring_past, cap_short, nonfa_too_big)
        && (nonfa_too_big || span > 512)
    {
        // Large-rows ring/capacity-limited prefill, or one whose non-FA score tile is
        // too big to bind: the pm/pl/pacc partials are [rows, nh, n_chunks, hd] — the
        // ordinary ~32-chunk policy would balloon them (1024 rows x 32 chunks x hd 256
        // ≈ 1 GB), and the span is already bounded (window + rows for a ring, kv_len
        // itself otherwise), so a few big chunks keep the scratch ~100s of MB with
        // plenty of workgroups (nh * n_chunks * rows). When `span <= 512` (e.g. an SWA
        // layer on a tight `cap < 256` context with 64..512 rows), fall through to
        // `adaptive_chunk` below instead of forcing chunk=512, which would fail
        // `span > chunk` and drop into the scalar `attn_kv` fallback. A non-FA-refused
        // chunk is deep enough that 512 can overflow the partials' binding: it takes
        // the smallest larger chunk that fits.
        if nonfa_too_big {
            nonfa_refused_split_chunk(span, rows, nh, hd, bind_range)
        } else {
            512
        }
    } else if crate::attn_chunk::uses_decode_floor(rows, graph.mtp_verify) {
        // Decode, and an MTP verify batch: the floor is the tuning parameter
        // `attn_split.decode_min_chunk`. The verify rows share it because a chunk
        // boundary moves the result's last bits, and a verify row has to score its
        // position as the decode step would.
        crate::attn_chunk::static_chunk(span, env.tuning.attn_decode_min_chunk)
    } else {
        infr_core::tier::adaptive_chunk(span, &ATTN_SPLIT)
    };
    // Bound the chunk COUNT, not just its size: attn_combine.comp indexes its
    // `shared float wexp[1024]` by chunk, so n_chunks (= span.div_ceil(chunk), computed
    // in `Recording::split_k`) must stay <= 1024. Raising the chunk floor to
    // span.div_ceil(1024) caps n_chunks at 1024. This only bites above ~524k keys
    // (span > 512*1024, reachable under INFR_KV_OVERFLOW huge ctx); for every realistic
    // span span.div_ceil(1024) <= the branch value above, so `chunk` — and the recorded
    // dispatch — is byte-identical. (The Dynamic path caps count the same way, ~2531.)
    split_k_chunk_count_cap(span, chunk)
}
