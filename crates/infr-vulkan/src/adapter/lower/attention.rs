//! `lower_op`'s arms for attention, the KV-cache write, MLA and the compressor ops.

use super::*;

/// Lever 1 (kv-decode-perf-levers #1): mainline low-bit block quants the DECODE split-K kernel can
/// dequant INLINE via a coalesced block-amortized decoder (`attn_partial`'s `dqv4`,
/// `attn_partial_ml_kernel`) — so decode reads the compact cache directly instead of a dequant→f16
/// prepass. A strict subset of the `is_kv_quant` prepass set: exactly the formats with an inline
/// decoder. iq4_nl (codebook gather, awkward to coalesce), bf16/f32/turbo keep the prepass.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn is_kv_inline_decode(dt: infr_core::DType) -> bool {
    use infr_core::DType::*;
    matches!(dt, Q4_0 | Q4_1 | Q5_0 | Q5_1)
}

/// Capacity of `mla.comp`'s `shared float sq[]` — the absorbed+roped query, `kv_lora_rank +
/// qk_rope_dim` wide.
///
/// MIRRORS `#define MLA_MAX_KEY_LEN` in `shaders/mla.comp`. The shader cannot reject a dispatch
/// that does not fit, so the `Op::Mla` arm ([`mla`]) checks it here; `mla_shader_bounds_match_host`
/// parses the shader source and fails if the two ever drift.
pub(in crate::adapter) const MLA_MAX_KEY_LEN: u32 = 576;

/// Capacity of `mla.comp`'s `shared float sv[]` — the V accumulator, `kv_lora_rank` wide.
/// MIRRORS `#define MLA_MAX_KV_LORA_RANK` in `shaders/mla.comp`; see [`MLA_MAX_KEY_LEN`].
pub(in crate::adapter) const MLA_MAX_KV_LORA_RANK: u32 = 512;

/// Widest head the scalar `attn_kv.comp` family serves: its `q_sh` shared array, and the
/// `acc` dims its 64 threads each own. MIRRORS its `#define ATTN_KV_MAX_HD`; the `Op::Attention`
/// arm ([`attention()`]) refuses a wider head on the compressed-segment route, and
/// `attn_kv_bound_matches_host` fails if the two drift.
pub(in crate::adapter) const ATTN_KV_MAX_HD: usize = 512;

pub(in crate::adapter) fn attn_temp(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::AttnTemp {
        x,
        dst,
        rows,
        n,
        pos,
        floor_scale,
        scale,
        offset,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::AttnTemp` here");
    };
    if *floor_scale == 0 {
        return Err(be("vulkan Op::AttnTemp: floor_scale 0".to_string()));
    }
    rec.attn_temp(
        r(*x)?,
        r(*dst)?,
        *rows as usize,
        *n as usize,
        *pos,
        *floor_scale,
        *scale,
        *offset,
    )?;
    Ok(())
}

/// Append a row into the persistent KV cache at row `pos`. store_f16 casts f32→f16 (the
/// common case: V / f32 K); an already-f16 source is a straight copy. In Dynamic mode the
/// write offset (pos*n) comes from `params` instead of the baked `pos`.
pub(in crate::adapter) fn write_kv(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        graph, rec, mode, ..
    } = cx;
    let Op::WriteKv {
        src,
        cache,
        rows,
        row_stride,
        pos,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::WriteKv` here");
    };
    let (rows, rs, pos) = (*rows as usize, *row_stride as usize, *pos as usize);
    let n = rows * rs;
    let (s, c) = (r(*src)?, r(*cache)?);
    // Q8_0 cache: quantize the row(s) into 34 B/32-elem blocks. For a Q8 cache the K-rope
    // peephole is disabled, so the K WriteKv (f16 staging) reaches here alongside the f32 V.
    let cache_dt = graph.desc(*cache).dtype;
    let cache_q8 = matches!(cache_dt, infr_core::DType::Q8_0);
    let src_f16 = matches!(graph.desc(*src).dtype, infr_core::DType::F16);
    // Planar scales region begins at byte `cap` = total cache elements.
    let cap = graph.desc(*cache).numel();
    // SWA ring cache: the write for position p lands at row p % cap_rows — the ring only
    // recycles rows whose positions the window mask already excludes (see the runner's
    // ring sizing). A batched prefill write crossing the wrap splits into two contiguous
    // segments `(src_row, dst_row, n_rows)`; a full-context cache never wraps (pos <
    // cap_rows), so segment 0 is exactly the old single write there. Only the f16 and Q8
    // cache formats can be ring-sized (the runner's gate); the low-bit/dense-alt/turbo
    // arms below keep the plain `pos * rs` offset, which is identical for their always-
    // full-context caches.
    let cap_rows = cap / rs.max(1);
    let pos_r = if cap_rows > 0 { pos % cap_rows } else { pos };
    let segs: [(usize, usize, usize); 2] = if cap_rows > 0 && pos_r + rows > cap_rows {
        let r1 = cap_rows - pos_r;
        [(0, pos_r, r1), (r1, 0, rows - r1)]
    } else {
        [(0, pos_r, rows), (0, 0, 0)]
    };
    // #74: the store kernels write the DEST cache `c` (always a KvCache, so it always exposes
    // a device address) by pointer. store_q8/quant_kv/store_kv_dense are BDA-only (slice 5) —
    // they read `c.device_addr()` internally; `c` still stays bound at its write slot so the
    // store→(later attention)read barrier survives. store_f16 keeps its bound/BDA fork below
    // (it also has a non-KV scratch caller), so `c_addr` is still computed for it.
    let c_addr = c.device_addr();
    // `store_q8` quantizes one Q8_0 block per workgroup from a block-aligned offset, so a
    // row that is not a whole number of blocks would straddle them.
    let q8_block = infr_core::decode_spec::block_layout(infr_core::DType::Q8_0).0;
    if cache_q8 && !rs.is_multiple_of(q8_block) {
        return Err(be(format!(
            "vulkan adapter: Op::WriteKv into a Q8_0 cache needs a row width that is a \
             multiple of the {q8_block}-element block, got {rs}"
        )));
    }
    match mode {
        RopeMode::Static(_) if cache_q8 => {
            for &(sr, dr, nr) in segs.iter().filter(|&&(_, _, nr)| nr > 0) {
                rec.store_q8(s, c, nr * rs, dr * rs, cap, src_f16, sr * rs);
            }
        }
        RopeMode::Dynamic(params) if cache_q8 => rec.store_q8_dyn(s, *params, c, n, cap, src_f16),
        // Mainline low-bit KV quants: quantize into standard GGUF blocks (static only — a
        // quantized KV cache forces static decode, so a Dynamic WriteKv never reaches here).
        RopeMode::Static(_) if is_kv_quant(cache_dt) => {
            rec.quant_kv(cache_dt, s, c, n, pos * rs, src_f16)
        }
        // Dense f32/bf16 cache: cast-store the row (also static-only).
        RopeMode::Static(_) if is_kv_dense_alt(cache_dt) => {
            rec.store_kv_dense(cache_dt, s, c, n, pos * rs, src_f16)
        }
        // TurboQuant cache: WHT-quantize the row (static-only). NOT BDA-migrated (#74 slice 3
        // deferred turbo — its dequant read is byte-granular, outside the u32-word/f16 read
        // family; experimental, not in the gate suite).
        RopeMode::Static(_) if is_turbo(cache_dt) => {
            rec.quant_turbo(cache_dt, s, c, n, pos * rs, src_f16)
        }
        RopeMode::Static(_) => {
            for &(sr, dr, nr) in segs.iter().filter(|&&(_, _, nr)| nr > 0) {
                match graph.desc(*src).dtype {
                    infr_core::DType::F16 => rec.copy(s, sr * rs * 2, c, dr * rs * 2, nr * rs * 2),
                    _ => match c_addr {
                        Some(a) => rec.store_f16_off_at(s, c, a, nr * rs, dr * rs, sr * rs),
                        None => rec.store_f16_off(s, c, nr * rs, dr * rs, sr * rs),
                    },
                }
            }
        }
        RopeMode::Dynamic(params) => match graph.desc(*src).dtype {
            // The only f16 WriteKv (K) is always fused into the QkNormRope and skipped, so a
            // standalone f16 WriteKv shouldn't reach the record-once path.
            infr_core::DType::F16 => {
                return Err(be("vulkan adapter: dynamic decode f16 WriteKv unexpected"))
            }
            _ => match c_addr {
                Some(a) => rec.store_f16_dyn_at(s, *params, c, a, n, cap_rows),
                None => rec.store_f16_dyn(s, *params, c, n, cap_rows),
            },
        },
    }
    Ok(())
}

/// GQA scaled-dot-product attention over the f16 KV cache. Dynamic mode (decode, rows==1,
/// causal, 1/√hd) uses `attn_kv_dyn` (pos_offset + kv_len from `params`). Static mode
/// keeps the full lowering: FlashAttention-2 for prefill, `attn_kv` otherwise.
pub(in crate::adapter) fn attention(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        be_,
        graph,
        rec,
        mode,
        live_kv_len,
        dyn_args,
        pool,
        ..
    } = cx;
    let Op::Attention {
        q,
        k_cache,
        v_cache,
        dst,
        rows,
        kv_len,
        n_head,
        n_kv,
        head_dim,
        scale,
        mask,
        pos,
        sinks,
        key_bias,
        comp,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::Attention` here");
    };
    let (rows, kv_len, nh, nkv, hd, pos) = (
        *rows as usize,
        *kv_len as usize,
        *n_head as usize,
        *n_kv as usize,
        *head_dim as usize,
        *pos as usize,
    );
    // Planar Q8_0 KV cache, chosen PER-SIDE (K and V independent). The coalesced f16
    // flash/split kernels can't read Q8, so a Q8 side routes decode through the native-Q8
    // split (attn_partial_{k,v}q8) and prefill through a dequant→f16 prepass. A DECOUPLED
    // Q8 side forces STATIC decode (see decode_eligible); the Dynamic branch below sees
    // only coupled K==V==Q8 (or no Q8 at all).
    let k_q8 = matches!(graph.desc(*k_cache).dtype, infr_core::DType::Q8_0);
    let v_q8 = matches!(graph.desc(*v_cache).dtype, infr_core::DType::Q8_0);
    let kv_q8 = k_q8 && v_q8; // coupled (the Dynamic-branch kernels' q8 variant)
                              // Planar Q8 scales region base = total cache elements (K and V caches share numel).
    let cap = graph.desc(*k_cache).numel();
    // Row capacity of the bound cache. An SWA layer's cache may be a RING of fewer rows
    // than the live kv_len (window + ubatch, see the runner's ring sizing): position j
    // then lives at row j % att_cap_rows — the scalar/split kernels derive the same
    // mapping from their `cap` push constant; the coopmat tile kernels (flash/nonfa) and
    // the rows-batched mrows tier don't, so they're gated back to the split path once
    // kv_len (padded, for nonfa's 256-row tiles) outruns the rows actually present. On a
    // full-context cache kv_len <= att_cap_rows always, so none of these gates move.
    let att_cap_rows = cap / (nkv * hd).max(1);
    infr_core::graph::check_attention(graph, op).map_err(be)?;
    // DeepSeek V4's compressed key segment (`Op::Attention::comp`) is served by the
    // `-DCOMP` builds of the same scalar kernel the sinks route below takes, and nothing
    // else: no tier of the ladder knows the segment, and one that ignored it would be a
    // plausible softmax over half the keys.
    if let Some(c) = comp {
        let f16 =
            |t: infr_core::tensor::TensorId| matches!(graph.desc(t).dtype, infr_core::DType::F16);
        if !f16(*k_cache) || !f16(*v_cache) || !f16(c.cache) {
            return Err(be(
                "vulkan adapter: Op::Attention with comp needs f16 raw and compressed \
                 caches — that build has no quant read and no dequant prepass",
            ));
        }
        // The kernel's per-thread accumulator covers this many output dims, the same
        // bound every `attn_kv` build has.
        if hd > ATTN_KV_MAX_HD {
            return Err(be(format!(
                "vulkan adapter: Op::Attention with comp: head_dim {hd} exceeds the \
                 attn_kv bound {ATTN_KV_MAX_HD}"
            )));
        }
        let window = match mask {
            AttnMask::SlidingWindow(w) => *w,
            // `check_attention` refused a canvas mask.
            AttnMask::Causal | AttnMask::Canvas { .. } => 0,
        };
        let sk = sinks.map(r).transpose()?;
        let cb = c.bias.map(r).transpose()?;
        rec.attn_kv_comp(
            r(*q)?,
            r(*k_cache)?,
            r(*v_cache)?,
            sk,
            r(c.cache)?,
            cb,
            r(*dst)?,
            rows,
            kv_len,
            nh,
            nkv,
            hd,
            pos,
            window,
            *scale,
            cap,
            c.len,
            c.ratio,
        );
        return Ok(());
    }
    // Per-head attention sinks (deepseek4, `Op::Attention::sinks`) and the CSA top-k score
    // bias (`Op::Attention::key_bias`) live in exactly ONE kernel family —
    // `attn_kv.comp`'s -DSINKS/-DBIAS builds, combinable (deepseek4 CSA layers carry
    // both). Nothing else in the tier ladder below (flash, non-FA coopmat, split-K, the
    // Q8/BDA/params twins) knows about either, and a tier that quietly ignored one would
    // produce a correct-looking softmax over the wrong denominator/scores. So either op
    // takes the scalar path unconditionally, and the shapes that path cannot serve are
    // refused here rather than silently mis-served. `decode_eligible` already forces
    // sinks/key_bias graphs off the record-once replay tape.
    if sinks.is_some() || key_bias.is_some() {
        // The scalar sinks/bias builds read `q` and both caches as f16 (the seam's own
        // producer→consumer dtype flow). Every other KV dtype reaches the tier ladder
        // through the dequant→f16 prepass below, which this early return skips — so
        // require f16 outright rather than hand the kernel bytes it will misread.
        let f16 =
            |t: infr_core::tensor::TensorId| matches!(graph.desc(t).dtype, infr_core::DType::F16);
        if !f16(*k_cache) || !f16(*v_cache) {
            return Err(be(
                "vulkan adapter: Op::Attention with sinks/key_bias needs an f16 K/V cache \
                 — that build has no quant read and no dequant prepass",
            ));
        }
        let window = match mask {
            AttnMask::Causal => 0,
            AttnMask::SlidingWindow(w) => *w,
            AttnMask::Canvas { .. } => {
                return Err(be(
                    "vulkan adapter: Op::Attention with sinks/key_bias under \
                     AttnMask::Canvas has no kernel — the scalar path carries no \
                     bidirectional `lo`",
                ));
            }
        };
        match (sinks, key_bias) {
            (Some(sk), Some(kb)) => rec.attn_kv_sinks_bias(
                r(*q)?,
                r(*k_cache)?,
                r(*v_cache)?,
                r(*sk)?,
                r(*kb)?,
                r(*dst)?,
                rows,
                kv_len,
                nh,
                nkv,
                hd,
                pos,
                window,
                *scale,
                cap,
            ),
            (Some(sk), None) => rec.attn_kv_sinks(
                r(*q)?,
                r(*k_cache)?,
                r(*v_cache)?,
                r(*sk)?,
                r(*dst)?,
                rows,
                kv_len,
                nh,
                nkv,
                hd,
                pos,
                window,
                *scale,
                cap,
            ),
            (None, Some(kb)) => rec.attn_kv_bias(
                r(*q)?,
                r(*k_cache)?,
                r(*v_cache)?,
                r(*kb)?,
                r(*dst)?,
                rows,
                kv_len,
                nh,
                nkv,
                hd,
                pos,
                window,
                *scale,
                cap,
            ),
            (None, None) => unreachable!("guarded by the outer sinks/key_bias check"),
        }
        return Ok(());
    }
    if let RopeMode::Dynamic(params) = mode {
        // Eligibility guarantees rows==1. Scale rides a push constant (gemma4 uses 1.0;
        // 0.0 → kernel default 1/√hd) and SWA windows ride the window-aware prologue +
        // partial kernel, so gemma-family decode replays too.
        let window = match mask {
            AttnMask::Causal => 0usize,
            AttnMask::SlidingWindow(w) => *w,
            // Record-once decode replay is rows==1 causal-only (DiffusionGemma canvas
            // denoise is a rows=C static forward, never eligible for this path) — never
            // actually reached with Canvas; 0 is an arbitrary but harmless placeholder.
            AttnMask::Canvas { .. } => 0usize,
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
        let chunk =
            crate::attn_chunk::baked_min_chunk(cap_rows, be_.tuning().attn_decode_min_chunk);
        let n_chunks = infr_core::tier::n_chunks(cap_rows, chunk);
        // A cache past `ATTN_PARTIAL_MAX_CHUNK * ATTN_MAX_CHUNKS` rows bakes a chunk the
        // partial kernel cannot stage; it takes the scalar decode instead.
        if hd % 4 == 0 && hd <= 512 && n_chunks > 1 && chunk <= ATTN_PARTIAL_MAX_CHUNK {
            let kb = r(*k_cache)?;
            let vb = r(*v_cache)?;
            let kv_addrs = kb.device_addr().zip(vb.device_addr());
            let gqa = rec.attn_split_replay_gqa_heads(
                live_kv_len,
                nh,
                nkv,
                hd,
                chunk,
                window,
                kv_q8,
                kv_addrs.is_some(),
            );
            // ONE prologue + ONE scratch set per (nh, hd, chunk, n_chunks, window, gqa) key:
            // the first Dynamic attention op of a shape records/allocates; every later
            // same-shape layer reuses (kv_len is per-token, and the layers' attention ops
            // are serialized by dataflow — pm/pl/pacc hazards are ordinary RAW/WAW
            // barriers). Gemma alternates SWA/global (and gemma4-12b hd 256/512), so a
            // handful of keys coexist per execute.
            let key = |c: &DynAttnCtx| {
                c.nh == nh
                    && c.chunk == chunk
                    && c.n_chunks == n_chunks
                    && c.hd == hd
                    && c.window == window
                    && c.gqa == gqa
            };
            if !dyn_args.iter().any(key) {
                let args = be_.alloc_uninit(16, BufferUsage::Activations)?;
                rec.attn_live_prologue(*params, args.as_ref(), nh / gqa, chunk, window);
                dyn_args.push(DynAttnCtx {
                    nh,
                    chunk,
                    n_chunks,
                    hd,
                    window,
                    gqa,
                    args,
                    pm: be_.alloc_uninit(nh * n_chunks * 4, BufferUsage::Activations)?,
                    pl: be_.alloc_uninit(nh * n_chunks * 4, BufferUsage::Activations)?,
                    pacc: be_.alloc_uninit(nh * n_chunks * hd * 4, BufferUsage::Activations)?,
                });
            }
            let ctx = dyn_args.iter().find(|c| key(c)).unwrap();
            // KV u64/BDA (#74): fork the HOT record-once decode split-K read to the pointer
            // twin when both KV caches expose a device address (they always do — this is the
            // resident decode path, KV is never the dequant scratch here). The caches persist
            // across replay, so their addresses are stable in the baked push. Bit-identical to
            // the bound dispatch (kept dual-arm: attn_partial's .comp also serves prefill).
            match kv_addrs {
                Some((ka, va)) => rec.attn_kv_split_dynac_at(
                    r(*q)?,
                    kb,
                    vb,
                    ka,
                    va,
                    r(*dst)?,
                    ctx.pm.as_ref(),
                    ctx.pl.as_ref(),
                    ctx.pacc.as_ref(),
                    *params,
                    ctx.args.as_ref(),
                    live_kv_len,
                    nh,
                    nkv,
                    hd,
                    chunk,
                    n_chunks,
                    pscale,
                    window,
                    kv_q8,
                    cap,
                ),
                _ => rec.attn_kv_split_dynac(
                    r(*q)?,
                    kb,
                    vb,
                    r(*dst)?,
                    ctx.pm.as_ref(),
                    ctx.pl.as_ref(),
                    ctx.pacc.as_ref(),
                    *params,
                    ctx.args.as_ref(),
                    live_kv_len,
                    nh,
                    nkv,
                    hd,
                    chunk,
                    n_chunks,
                    pscale,
                    window,
                    kv_q8,
                    cap,
                ),
            }
        } else {
            // KV u64/BDA (#74): fork the record-once decode read to the pointer twin when both
            // KV buffers expose a device address (they always do on decode). The caches persist
            // across the replay, so their addresses are stable in the push. Kept dual-arm.
            let kb = r(*k_cache)?;
            let vb = r(*v_cache)?;
            match (kb.device_addr(), vb.device_addr()) {
                (Some(ka), Some(va)) => rec.attn_kv_dyn_at(
                    r(*q)?,
                    kb,
                    vb,
                    ka,
                    va,
                    *params,
                    r(*dst)?,
                    1,
                    nh,
                    nkv,
                    hd,
                    pscale,
                    window,
                    kv_q8,
                    cap,
                ),
                _ => rec.attn_kv_dyn(
                    r(*q)?,
                    kb,
                    vb,
                    *params,
                    r(*dst)?,
                    1,
                    nh,
                    nkv,
                    hd,
                    pscale,
                    window,
                    kv_q8,
                    cap,
                ),
            }
        }
    } else {
        // Dequant a quantized KV side → a transient f16 scratch, then run the f16 attention on
        // it. Q8 only dequants on PREFILL (rows>1; decode reads Q8 natively via the coalesced
        // split/scalar kernels — the scalar O(kv²) path TDR-hangs at depth). The mainline
        // low-bit quants (q4_0/…/iq4_nl) have no native read, so they dequant on EVERY pass
        // (prefill + decode). The persistent cache stays quantized (footprint preserved).
        let kdt = graph.desc(*k_cache).dtype;
        let vdt = graph.desc(*v_cache).dtype;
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
        let dec_chunk =
            crate::attn_chunk::static_chunk(dec_span, be_.tuning().attn_decode_min_chunk);
        // Only exclude a RING cache (SWA past its wrap) — its RROW-wrapped inline read is
        // correct but out of the kv_addr_parity coverage, so keep the prepass there for now.
        // (`cap_short` — the nonfa 256-row PREFILL tile-pad guard — is irrelevant to the
        // rows==1 split-K decode read, which reads exactly kv_len keys ≤ att_cap_rows; gating
        // on it here just disabled inline whenever the cache was sized tightly.)
        let dec_ring_past = dec_swa_window > 0 && kv_len > att_cap_rows;
        let decode_inline = rows == 1
            && hd % 4 == 0
            && hd <= 512
            && !dec_ring_past
            && dec_span > dec_chunk
            && kdt == vdt
            && is_kv_inline_decode(kdt)
            // OPT-IN (default OFF): the inline block decode does not beat the
            // dequant→f16 prepass, so it stays behind `kv.inline_decode` for A/B runs.
            && be_.cfg().kv.inline_decode;
        // Lever 2 (`attn_flash.dequant`, kv-decode-perf-levers):
        // dequant-in-flash. When the coopmat flash-prefill geometry holds AND the KV cache
        // is a GGUF block format `flash_dequant_fmt` takes (K==V ∈ {Q4_0,Q4_1,Q5_0,Q5_1}),
        // SKIP the dequant_kv_f16 prepass and let the flash kernel decode the block cache
        // in its QK/PV stage (`attn_flash_warp_deq_*` on the warp path, else
        // `attn_flash_partial`'s staged builds; native_decode `dqblk`, coalesced
        // scale-once). `flash_geom` is exactly flash_ok's geometry minus the quant-eff
        // check; with the prepass skipped and q8-eff forced off below, flash_ok reduces to
        // `flash_geom`, so the flash arm is guaranteed taken.
        // How far past kv_len each coopmat prefill tier reads K/V: shared by its gate below
        // and by the dequant scratch sizing, so the two cannot disagree.
        let flash_read_rows = kv_len.div_ceil(FLASH_KV_TILE) * FLASH_KV_TILE;
        let nonfa_read_rows = kv_len.div_ceil(NONFA_KV_TILE) * NONFA_KV_TILE;
        // Plan 27 S5: the GQA fold takes flash-admitted small-m GQA prefills (`rows * nkv
        // >= attn_flash.min_head_rows`, rows below `SPLIT_K_ROW_LIMIT`, `kv_len >=
        // attn_flash.min_kv_deep`)
        // and folds the query-head group into the tile's rows, raising the split count up
        // to `attn_flash.fold_max_splits` to refill the shrunken grid. Shapes below
        // `flash_row_gate` stay on `attn_partial` (measured faster there on 8B pp2@32k and
        // 30B pp8@16k). Planned here so `partials` sizes `flash_po`/`pm`/`pl` for the
        // resolved split count whenever the fold runs.
        let flash_fold = if crate::recorder::flash_warp_on(be_.tuning()) {
            crate::recorder::flash_fold_plan(
                be_.tuning(),
                be_.max_shared_memory_bytes(),
                be_.caps().compute_units,
                rows,
                nh,
                nkv,
                kv_len,
            )
        } else {
            None
        };
        let flash_row_gate =
            flash_prefill_admits(rows, nkv, kv_len, graph.mtp_verify, be_.tuning());
        let flash_geom = flash_row_gate
            && hd == 128
            // The flash kernels read K in BN=64 column tiles, so the last tile over-reads up
            // to kv_len.div_ceil(64)*64 rows (masked in softmax, but a real global read the
            // direct coopMatLoad arm can't guard; V past kv_len is staged as zeros
            // instead). Require the PADDED read width to fit the cache's row capacity —
            // the flash analogue of `cap_short` below (nonfa's 256-row guard).
            // Byte-identical to the old `kv_len <= att_cap_rows` whenever att_cap_rows is
            // 64-aligned / has >=64 slack (the golden ctx sizes); only a tightly-sized,
            // non-64-aligned cache (e.g. MTP whole-prompt verify) reroutes to the safe
            // split-K path instead of over-reading past the allocation.
            && flash_read_rows <= att_cap_rows
            && matches!(mask, AttnMask::Causal)
            && be_.caps().f16_coopmat()
            && matches!(graph.tensors[q.0 as usize].kind, TensorKind::Internal)
            && matches!(graph.tensors[dst.0 as usize].kind, TensorKind::Internal);
        // The default scale rides as 0.0, which the flash kernels resolve to their own
        // `1/√hd`: that expression is the identity guarantee, since a host-computed value
        // may differ from it in the last bit where the GPU's `sqrt` and divide round
        // their own way.
        let flash_scale = if (*scale - 1.0 / (hd as f32).sqrt()).abs() < 1e-6 {
            0.0
        } else {
            *scale
        };
        let flash_deq_fmt = flash_dequant_fmt(be_.tuning(), flash_geom, kdt, vdt);
        let deq_k = flash_deq_fmt.is_none()
            && ((k_q8 && rows > 1) || (is_kv_prepass(kdt) && !decode_inline));
        let deq_v = flash_deq_fmt.is_none()
            && ((v_q8 && rows > 1) || (is_kv_prepass(vdt) && !decode_inline));
        // A dequanted side reads the f16 scratch; native Q8 read only when not dequanted.
        // Dequant-in-flash reads the quant cache DIRECTLY (neither f16 scratch nor native-Q8
        // planar read), so force q8-eff off — flash_ok then reduces to `flash_geom`.
        let k_q8_eff = flash_deq_fmt.is_none() && k_q8 && !deq_k;
        let v_q8_eff = flash_deq_fmt.is_none() && v_q8 && !deq_v;
        // Prefill, causal, hd==128: FlashAttention-2 (split-K online softmax, no
        // materialized [m,kv] scores), at any score scale (a push constant). The flash
        // kernel reads/writes ceil(rows/64)*64 q/dst rows, so require 64-row-padded
        // buffers (Internal). Flash IS the K-tile shape — K/V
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
        let flash_ok = flash_geom && !(k_q8_eff || v_q8_eff);
        // Coopmat prefill shmem-staging mode (Levers 2 & 5). Dequant wins over the pure-f16
        // stage; both need the flash geometry. `attn_flash.stage`
        // stages the f16 KV (cache, or the prepass f16 scratch on a quant model) into
        // shmem — the reuse experiment.
        let flash_stage = flash_stage_mode(be_.tuning(), flash_geom, flash_deq_fmt);
        // #74 slice 4 resurrection (`attn_flash.kv_bda`, opt-in,
        // default OFF): read the KV cache in the coopmat flash prefill by 64-bit device
        // address instead of bound SSBOs.
        // Only meaningful on the Off (f16) path — the Stage/Dequant builds have no BDA arm — so
        // gate it there. On RADV/RDNA3 this REGRESSES prefill (~0.8x, no saddr from a
        // buffer_reference coopmat base), so it stays off by default; kept for other silicon.
        let kv_coopmat_bda = flash_kv_bda(be_.tuning(), flash_stage);
        // Prefill at hd≠128 (qwen35/gemma hd=256): the non-FA coopmat pipeline
        // (attn_qk → softmax → attn_pv) is hd-general and ~an order faster than the scalar
        // attn_kv. Needs 64-row-padded q/dst (Internal buffers are row-padded), so
        // require both to be Internal.
        // DiffusionGemma canvas denoise (docs/models/diffusion-gemma.md): bidirectional, fixed
        // `[lo, kv_len)` reach per row — neither the flash kernel (Causal-only, already
        // excluded above) nor `attention_prefill_nonfa`'s per-row causal-end window
        // understand that shape, so gate BOTH off it and force the split-K path below
        // (which DOES carry a `lo` override) even though rows=C(=256) would otherwise
        // pick one of these tiers. Perf pass deferred (Phase 4).
        let canvas_lo = match mask {
            AttnMask::Canvas { lo } => Some(*lo),
            _ => None,
        };
        // Hoisted above the non-FA route, which sizes split-K by the span.
        let batched_attn = batched_attn_ok(
            rows,
            nkv,
            hd,
            kv_len,
            att_cap_rows,
            canvas_lo.is_some(),
            k_q8_eff || v_q8_eff,
            graph.mtp_verify,
            be_.tuning(),
        );
        // The span the split-K tier reads (window-bounded; see the comment where it sizes
        // its chunk below).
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
        let nonfa_shape_ok = !flash_ok
            && canvas_lo.is_none()
            && rows >= SPLIT_K_ROW_LIMIT
            // attn_qk reads K tiles up to ceil(kv_len/256)*256 rows (masked in softmax) —
            // a ring cache past its wrap has neither those rows nor a direct position →
            // row mapping the tile loads could use, so fall to the split path (which has
            // the row-modulo mapping). Full-context caches only hit this within 256 rows
            // of their very end, where the split path is equally correct.
            && nonfa_read_rows <= att_cap_rows
            && hd % 64 == 0
            && hd <= 512
            && !(k_q8_eff || v_q8_eff)
            && be_.caps().f16_coopmat()
            && matches!(graph.tensors[q.0 as usize].kind, TensorKind::Internal)
            && matches!(graph.tensors[dst.0 as usize].kind, TensorKind::Internal);
        // Its score tile grows with the depth and is bound whole: past one binding's
        // range `nonfa_route` takes split-K (which keeps no score matrix, at every row
        // count: `nonfa_too_big` in `split_ok` below) where its partials bind, else the
        // f16-score build of the tier (half the tile).
        let bind_range = u64::from(crate::max_storage_buffer_range());
        let route = nonfa_shape_ok
            .then(|| nonfa_route(nh, rows, kv_len, hd, span, batched_attn, bind_range));
        let nonfa_f16 = route == Some(NonfaRoute::NonfaF16);
        let nonfa_ok = matches!(route, Some(NonfaRoute::Nonfa)) || nonfa_f16;
        let nonfa_too_big = matches!(route, Some(NonfaRoute::SplitK | NonfaRoute::AttnKv));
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
        // Expand a KV side into the f16 scratch: native Q8 (planar), f32 cast (store_f16),
        // else the shared quant/bf16 dequant (dequant_kv_f16).
        // #74: the dequant READERS read the SOURCE cache (`r(*k_cache)?`/`r(*v_cache)?`, always
        // a KvCache with a device address) by pointer. dequant_q8_f16/dequant_kv_f16 are BDA-only
        // (slice 5) — they read `src.device_addr()` internally; `src` still stays bound at the
        // read slot so the store→dequant-read barrier survives. The f32 cast (store_f16) writes
        // the f16 SCRATCH `sc` (Activations, no address) → bound; turbo dequant is deferred/bound.
        let kc_key = if deq_k {
            let k = pooled(pool, be_, "kvdeq_k", ne * 2)?;
            let sc = pool[&k].as_ref();
            let src = r(*k_cache)?;
            if k_q8 {
                rec.dequant_q8_f16(src, sc, ne, cap);
            } else if matches!(kdt, infr_core::DType::F32) {
                rec.store_f16(src, sc, ne, 0);
            } else if is_turbo(kdt) {
                rec.dequant_turbo_f16(kdt, src, sc, ne);
            } else {
                rec.dequant_kv_f16(kdt, src, sc, ne);
            }
            Some(k)
        } else {
            None
        };
        // A cache serving as both K and V (deepseek4) has one dtype and was just expanded
        // into the K scratch, which then serves as V too.
        let vc_key = if deq_v && k_cache == v_cache && kc_key.is_some() {
            kc_key
        } else if deq_v {
            let k = pooled(pool, be_, "kvdeq_v", ne * 2)?;
            let sc = pool[&k].as_ref();
            let src = r(*v_cache)?;
            if v_q8 {
                rec.dequant_q8_f16(src, sc, ne, cap);
            } else if matches!(vdt, infr_core::DType::F32) {
                rec.store_f16(src, sc, ne, 0);
            } else if is_turbo(vdt) {
                rec.dequant_turbo_f16(vdt, src, sc, ne);
            } else {
                rec.dequant_kv_f16(vdt, src, sc, ne);
            }
            Some(k)
        } else {
            None
        };
        // NON-COOPMAT flash tier (`attn_nc_fa.comp`, the attention companion of the
        // `nc_mmq`/`nc_fma` GEMM tier): flash/nonfa above are coopmat SPIR-V, so a device
        // without the feature (Intel Arc/ANV) previously ran ALL prefill attention on the
        // scalar per-row `attn_kv` (31% of knob pp512 on Qwen3-14B) or, for rows<64 /
        // ring-past shapes, the split-K path. This shared-memory fma tile (no subgroup ops,
        // shared memory within `NC_FA_ROWS64_SHARED_BYTES`) takes the flash tier's row
        // floor with its own head-rows floor (`nc_fa_admits`); unlike flash/nonfa it
        // handles SWA windows AND ring caches (attn_partial's `cap` row-modulo mapping), so
        // ring-past prefill rides it too. f16 KV only — quantized KV was already dequanted
        // to the f16 ring-layout scratch above at rows>1 (`k/v_q8_eff` false by
        // construction), and the gate keeps the exclusion explicit. No Internal-buffer
        // requirement: the kernel guards pad-row reads/writes itself. Exercisable on
        // coopmat hardware via INFR_NO_COOPMAT=1; INFR_NO_NC_FA=1 disables the arm (A/B
        // against the scalar/split floor).
        let nc_fa_ok = !flash_ok
            && !nonfa_ok
            && nc_fa_admits(
                rows,
                nkv,
                hd,
                kv_len,
                be_.caps().f16_coopmat(),
                canvas_lo.is_some(),
                k_q8_eff || v_q8_eff,
                be_.cfg().kernels.vulkan.nc_fa,
                graph.mtp_verify,
                be_.tuning(),
            );
        // Decode (rows==1) AND small-m suffix prefill (rows 2..63, below the flash/nonfa
        // floor): flash-decoding split-K — each (row, head)'s KV range splits across ~32
        // chunks of workgroups instead of the scalar attn_kv's rows*nh (= nh at
        // decode, ~16 workgroups on a 96-CU GPU; the SHORT TURN suffix shape measured
        // ~2.5ms/layer scalar = 97% of the forward at d4096). attn_partial handles any
        // hd%4==0 ≤ 512 (hd=128 fast path, general path above), any scale (push constant;
        // gemma4 uses 1.0), SWA windows, and per-row causal ends (row r attends
        // ≤ pos + r). Native Q8 reads are decode-only (rows>1 already dequanted to the
        // f16 scratch above, so k/v_q8_eff are false there by construction).
        // Rows-BATCHED split tier (rows 12..flash-floor at deep kv): one workgroup per
        // (head, chunk) streams K/V once per 4-row group through attn_partial_mrows_c256
        // (7KB LDS). Measured wins over the per-row grid: pp12/16/20@d16384
        // 741->799/822->924/882->1012 t/s, pp16@8k a wash — below rows=12 or kv=8192
        // the per-row grid's extra workgroups fill the DRAM queue better than the
        // bandwidth saving pays. hd<=128 (one q vec4 per lane per row); q8 never reaches
        // rows>1 (dequanted above). `attn_mrows.mode = force` forces the batched tier on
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
        // kernel (which the canvas mask shape can't use — see `canvas_lo` above).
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
        let chunk = if canvas_lo.is_some() && kv_len >= 2 {
            canvas_chunk(kv_len, be_.tuning().canvas_chunks)
        } else if batched_attn {
            ATTN_MROWS_CHUNK
        } else if split_k_fixed_chunk(rows, ring_past, cap_short, nonfa_too_big) {
            // Large-rows ring/capacity-limited prefill, or one whose non-FA score tile is
            // too big to bind: the pm/pl/pacc partials are [rows, nh, n_chunks, hd] — the
            // ordinary ~32-chunk policy would balloon them (1024 rows x 32 chunks x hd 256
            // ≈ 1 GB), and the span is already bounded (window + rows for a ring, kv_len
            // itself otherwise), so a few big chunks keep the scratch ~100s of MB with
            // plenty of workgroups (nh * n_chunks * rows). A non-FA-refused chunk is deep
            // enough that 512 can overflow the partials' binding: it takes the smallest
            // larger chunk that fits.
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
            crate::attn_chunk::static_chunk(span, be_.tuning().attn_decode_min_chunk)
        } else {
            infr_core::tier::adaptive_chunk(span, &ATTN_SPLIT)
        };
        // Bound the chunk COUNT, not just its size: attn_combine.comp indexes its
        // `shared float wexp[1024]` by chunk, so n_chunks (= span.div_ceil(chunk), computed
        // in the `split_ok` arm below) must stay <= 1024. Raising the chunk floor to
        // span.div_ceil(1024) caps n_chunks at 1024. This only bites above ~524k keys
        // (span > 512*1024, reachable under INFR_KV_OVERFLOW huge ctx); for every realistic
        // span span.div_ceil(1024) <= the branch value above, so `chunk` — and the recorded
        // dispatch — is byte-identical. (The Dynamic path caps count the same way, ~2531.)
        let chunk = split_k_chunk_count_cap(span, chunk);
        // ...and the chunk SIZE: a span past both caps (more than a million keys) would
        // need a chunk the partial kernel cannot stage, so it does not take split-K.
        let chunk_max = if batched_attn {
            ATTN_MROWS_CHUNK
        } else {
            ATTN_PARTIAL_MAX_CHUNK
        };
        // Canvas forces the split-K tier regardless of row count (see `canvas_lo` above) —
        // `attn_partial` carries the fixed `lo` override this mask needs; flash/nonfa don't.
        let split_ok = split_k_forced(
            rows,
            canvas_lo.is_some(),
            ring_past,
            cap_short,
            nonfa_too_big,
        ) && chunk <= chunk_max
            && span > chunk
            && hd % 4 == 0
            && hd <= 512
            && (rows == 1 || !(k_q8_eff || v_q8_eff));
        if nonfa_unserved(route, chunk, chunk_max) {
            return Err(be(format!(
                "vulkan adapter: attention of {rows} rows over {kv_len} keys ({nh} heads, \
                 head dim {hd}) needs a score tile past maxStorageBufferRange at two bytes \
                 a score, and no other prefill tier takes it"
            )));
        }
        if flash_ok {
            let mpad = rows.div_ceil(64) * 64;
            // Opt-in coopmat-prefill BDA (`attn_flash.kv_bda`): fork to the `_bda` builds
            // only when the flag is set AND both KV buffers carry a device address (KvCache
            // always does since #74). kc/vc stay bound (inert) so the store→read hazard
            // edge holds.
            let kv_addr = {
                let kcb = match &kc_key {
                    Some(k) => pool[k].as_ref(),
                    None => r(*k_cache)?,
                };
                let vcb = match &vc_key {
                    Some(k) => pool[k].as_ref(),
                    None => r(*v_cache)?,
                };
                match (kv_coopmat_bda, kcb.device_addr(), vcb.device_addr()) {
                    (true, Some(ka), Some(va)) => Some((ka, va)),
                    _ => None,
                }
            };
            // The fold raises the split count past the unfolded ceiling to refill its
            // shrunken grid, so size the scratch from the count it resolved when the fold
            // actually runs (the unfolded arm keeps the historic ceiling).
            let partials = flash_fold
                .filter(|_| {
                    matches!(flash_stage, crate::recorder::FlashStage::Off) && kv_addr.is_none()
                })
                .map_or(
                    crate::tuning::ATTN_PREFILL_MAX_SPLITS as usize,
                    |(_, n_splits)| n_splits as usize,
                );
            // Pooled split partials (fully written before the combine reads them) — one
            // set serves every layer instead of n_layer live copies (~1GB each at 8B p8k).
            let po = pooled(pool, be_, "flash_po", partials * mpad * nh * hd * 4)?;
            let pm = pooled(pool, be_, "flash_pm", partials * mpad * nh * 4)?;
            let pl = pooled(pool, be_, "flash_pl", partials * mpad * nh * 4)?;
            let kcb = match &kc_key {
                Some(k) => pool[k].as_ref(),
                None => r(*k_cache)?,
            };
            let vcb = match &vc_key {
                Some(k) => pool[k].as_ref(),
                None => r(*v_cache)?,
            };
            rec.attention_prefill_flash(
                r(*q)?,
                kcb,
                vcb,
                r(*dst)?,
                pool[&po].as_ref(),
                pool[&pm].as_ref(),
                pool[&pl].as_ref(),
                rows,
                kv_len,
                nh,
                nkv,
                hd,
                pos,
                flash_stage,
                kv_addr,
                flash_scale,
            );
        } else if nonfa_ok {
            let window = match mask {
                AttnMask::Causal => 0,
                AttnMask::SlidingWindow(w) => *w,
                AttnMask::Canvas { .. } => unreachable!("nonfa_ok excludes Canvas"),
            };
            // Pooled scores scratch [nh, mpad, kv_pad], f32 (f16 on the `nonfa_f16` route;
            // the softmax overwrites it with f16 P) + split-K PV partials (≤8 splits) f32
            // — fully written before read (attn_qk fills every [mpad, kv_pad] row; PV
            // partials are written per split before the reduce), and one set serves every
            // same-shape layer.
            let score_bytes = if nonfa_f16 { 2 } else { 4 };
            let (s_bytes, pv_bytes) = nonfa_scratch_bytes(nh, rows, kv_len, hd, score_bytes);
            let s = pooled(pool, be_, "nonfa_s", s_bytes)?;
            let pv = pooled(pool, be_, "nonfa_pv", pv_bytes)?;
            let kcb = match &kc_key {
                Some(k) => pool[k].as_ref(),
                None => r(*k_cache)?,
            };
            let vcb = match &vc_key {
                Some(k) => pool[k].as_ref(),
                None => r(*v_cache)?,
            };
            rec.attention_prefill_nonfa(
                r(*q)?,
                kcb,
                vcb,
                r(*dst)?,
                pool[&s].as_ref(),
                pool[&pv].as_ref(),
                rows,
                kv_len,
                nh,
                nkv,
                hd,
                pos,
                window,
                *scale,
                nonfa_f16,
            );
        } else if nc_fa_ok {
            let window = match mask {
                AttnMask::Causal => 0,
                AttnMask::SlidingWindow(w) => *w,
                AttnMask::Canvas { .. } => unreachable!("nc_fa_ok excludes Canvas"),
            };
            let kcb = match &kc_key {
                Some(k) => pool[k].as_ref(),
                None => r(*k_cache)?,
            };
            let vcb = match &vc_key {
                Some(k) => pool[k].as_ref(),
                None => r(*v_cache)?,
            };
            rec.attention_prefill_nc_fa(
                r(*q)?,
                kcb,
                vcb,
                r(*dst)?,
                rows,
                kv_len,
                nh,
                nkv,
                hd,
                pos,
                window,
                *scale,
                cap,
            );
        } else if split_ok {
            // `canvas_lo` (computed above) rides a SEPARATE param into
            // `attn_kv_split` — `window` stays the ordinary causal/SWA value (0 for
            // Canvas; unused by the shader when `canvas_lo` is set).
            let window = match mask {
                AttnMask::Causal => 0,
                AttnMask::SlidingWindow(w) => *w,
                AttnMask::Canvas { .. } => 0,
            };
            let n_chunks = span.div_ceil(chunk);
            // Scratch scales with rows (rows*nh partial planes); rows==1 keeps the old
            // decode sizes, so the hot decode pool entries are unchanged.
            let pm = pooled(pool, be_, "split_pm", rows * nh * n_chunks * 4)?;
            let pl = pooled(pool, be_, "split_pl", rows * nh * n_chunks * 4)?;
            let pacc = pooled(pool, be_, "split_pacc", rows * nh * n_chunks * hd * 4)?;
            let kcb = match &kc_key {
                Some(k) => pool[k].as_ref(),
                None => r(*k_cache)?,
            };
            let vcb = match &vc_key {
                Some(k) => pool[k].as_ref(),
                None => r(*v_cache)?,
            };
            // KV u64/BDA (#74): fork the split-K partial read to the pointer twin when both KV
            // buffers expose a device address. `kcb`/`vcb` MAY be the dequant scratch (rows>1
            // quantized KV prefill) — those are Activations with no address and fall through to
            // the bound arm, which is why this kernel stays dual-arm. Bit-identical either way.
            // Lever 1: mainline low-bit KV decode → the INLINE-decode build (`kv_ml`), which
            // reads the compact cache directly (no f16 scratch was allocated: `decode_inline`
            // drove `deq_k`/`deq_v` false, so `kcb`/`vcb` ARE the quant cache with a device
            // address → the `(Some, Some)` arm). `decode_inline` ⟹ `split_ok` here, so this
            // is the arm that fires. None for f16/Q8/prefill.
            let kv_ml = if decode_inline { Some(kdt) } else { None };
            match (kcb.device_addr(), vcb.device_addr()) {
                (Some(ka), Some(va)) => rec.attn_kv_split_at(
                    r(*q)?,
                    kcb,
                    vcb,
                    ka,
                    va,
                    r(*dst)?,
                    pool[&pm].as_ref(),
                    pool[&pl].as_ref(),
                    pool[&pacc].as_ref(),
                    rows,
                    pos,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    chunk,
                    n_chunks,
                    *scale,
                    window,
                    canvas_lo,
                    k_q8_eff,
                    v_q8_eff,
                    cap,
                    batched_attn,
                    kv_ml,
                ),
                _ => rec.attn_kv_split(
                    r(*q)?,
                    kcb,
                    vcb,
                    r(*dst)?,
                    pool[&pm].as_ref(),
                    pool[&pl].as_ref(),
                    pool[&pacc].as_ref(),
                    rows,
                    pos,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    chunk,
                    n_chunks,
                    *scale,
                    window,
                    canvas_lo,
                    k_q8_eff,
                    v_q8_eff,
                    cap,
                    batched_attn,
                ),
            }
        } else {
            let window = match mask {
                AttnMask::Causal => 0,
                AttnMask::SlidingWindow(w) => *w,
                AttnMask::Canvas { .. } => {
                    return Err(be(
                        "vulkan adapter: AttnMask::Canvas requires the split-K attention \
                         path (split_ok) — the scalar attn_kv fallback doesn't carry \
                         a bidirectional `lo` override",
                    ));
                }
            };
            let kcb = match &kc_key {
                Some(k) => pool[k].as_ref(),
                None => r(*k_cache)?,
            };
            let vcb = match &vc_key {
                Some(k) => pool[k].as_ref(),
                None => r(*v_cache)?,
            };
            // KV u64/BDA (#74): fork to the pointer-read twin when both KV buffers expose a
            // device address (KvCache always does; the dequant scratch may not). Bit-identical
            // to the bound dispatch below, which is why this kernel stays dual-arm.
            match (kcb.device_addr(), vcb.device_addr()) {
                (Some(ka), Some(va)) => rec.attn_kv_at(
                    r(*q)?,
                    kcb,
                    vcb,
                    ka,
                    va,
                    r(*dst)?,
                    rows,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    pos,
                    window,
                    *scale,
                    k_q8_eff,
                    v_q8_eff,
                    cap,
                ),
                _ => rec.attn_kv(
                    r(*q)?,
                    kcb,
                    vcb,
                    r(*dst)?,
                    rows,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    pos,
                    window,
                    *scale,
                    k_q8_eff,
                    v_q8_eff,
                    cap,
                ),
            }
        }
    }
    Ok(())
}

/// LFM3 attention output gate: one sigmoid per (row, head).
pub(in crate::adapter) fn head_gate(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::HeadGate {
        x,
        gate,
        dst,
        rows,
        n_head,
        head_dim,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::HeadGate` here");
    };
    rec.head_gate(
        r(*x)?,
        r(*gate)?,
        r(*dst)?,
        (*rows * *n_head * *head_dim) as usize,
        *head_dim as usize,
    );
    Ok(())
}

pub(in crate::adapter) fn mla(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        be_, graph, rec, ..
    } = cx;
    let Op::Mla {
        q,
        k_cache,
        wk_b,
        wv_b,
        dst,
        rows,
        kv_len,
        n_head,
        q_head_dim,
        kv_lora_rank,
        qk_nope_dim,
        qk_rope_dim,
        v_head_dim,
        scale,
        mask,
        pos,
        theta,
        freq_factors,
        key_bias,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::Mla` here");
    };
    if let Some(b) = key_bias {
        infr_core::graph::check_score_bias(graph, *b, *rows, *kv_len, "Op::Mla key_bias")
            .map_err(be)?;
    }
    // `mla.comp` holds the absorbed query and the V accumulator in FIXED-size shared
    // arrays, so an over-wide latent would write past them (shared memory is not bounds
    // checked — the symptom is corrupted neighbours or a lost device, not a fault). The
    // kernel cannot refuse the work; this is the last place that can, and it still has the
    // dims to name.
    if *kv_lora_rank + *qk_rope_dim > MLA_MAX_KEY_LEN || *kv_lora_rank > MLA_MAX_KV_LORA_RANK {
        return Err(be(format!(
            "vulkan Op::Mla: dims exceed mla.comp's fixed shared arrays — kv_lora_rank \
             {kv_lora_rank} + qk_rope_dim {qk_rope_dim} = key_len {} (max \
             {MLA_MAX_KEY_LEN}), kv_lora_rank max {MLA_MAX_KV_LORA_RANK}",
            *kv_lora_rank + *qk_rope_dim
        )));
    }
    // `mla.comp` reads the latent cache as packed f16 pairs.
    let kdt = graph.desc(*k_cache).dtype;
    if kdt != infr_core::DType::F16 {
        return Err(be(format!(
            "vulkan Op::Mla: the latent cache must be F16 (mla.comp reads packed f16 \
             pairs), got {kdt:?}"
        )));
    }
    let key_len = (*kv_lora_rank + *qk_rope_dim) as usize;
    let cap = graph.desc(*k_cache).numel();
    let cache_cap_rows = (cap / key_len.max(1)) as u32;
    // `canvas_lo` rides its own push-constant field rather than sharing `window`: the
    // shader's causal arm reads `window` too (a causal mask with a window narrows `lo`),
    // so one repurposed slot could not carry both meanings.
    let (mask_type, window, canvas_lo) = match mask {
        AttnMask::Causal => (0u32, 0u32, 0u32),
        AttnMask::SlidingWindow(w) => (1u32, *w as u32, 0u32),
        AttnMask::Canvas { lo } => (2u32, 0u32, *lo as u32),
    };
    let ff = freq_factors.map(r).transpose()?;
    let kbias = key_bias.map(r).transpose()?;
    let rf = be_.rope_freq_table(*theta, *qk_rope_dim as usize)?;
    rec.mla(
        r(*q)?,
        r(*k_cache)?,
        r(*wk_b)?,
        r(*wv_b)?,
        r(*dst)?,
        *rows,
        *kv_len,
        *n_head,
        *q_head_dim,
        *kv_lora_rank,
        *qk_nope_dim,
        *qk_rope_dim,
        *v_head_dim,
        *scale,
        *pos,
        mask_type,
        window,
        *theta,
        &*rf,
        cache_cap_rows,
        canvas_lo,
        ff,
        kbias,
    );
    Ok(())
}

pub(in crate::adapter) fn lightning_indexer(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        be_,
        graph,
        rec,
        pool,
        ..
    } = cx;
    let Op::LightningIndexer {
        q,
        k_cache,
        weights,
        dst,
        rows,
        kv_len,
        n_head,
        head_dim,
        top_k,
        scale,
        pos,
        block_ratio,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::LightningIndexer` here");
    };
    if *block_ratio == 0 {
        return Err(be(
            "vulkan Op::LightningIndexer: block_ratio 0 — a key covers at least one position",
        ));
    }
    // Every output slot must name a key that exists. llama.cpp clamps at graph-build time
    // (`n_top_k = min(indexer_score->ne[0], n_indexer_top_k)`); the kernel cannot refuse
    // the work, so refuse it here with the dims to name rather than emit a duplicated or
    // sentinel index.
    if *kv_len == 0 || *top_k == 0 {
        return Err(be(format!(
            "vulkan Op::LightningIndexer: kv_len {kv_len} / top_k {top_k} — an indexer \
             over no keys selects nothing; the caller skips it (and its TopkMask)"
        )));
    }
    if top_k > kv_len {
        return Err(be(format!(
            "vulkan Op::LightningIndexer: top_k {top_k} exceeds kv_len {kv_len} — there \
             are not that many keys to name"
        )));
    }
    // The shader reads the indexer cache as u32-packed f16 PAIRS, so a row must not start
    // mid-word.
    if !head_dim.is_multiple_of(2) {
        return Err(be(format!(
            "vulkan Op::LightningIndexer: head_dim {head_dim} is odd — the f16 cache is \
             read as u32-packed pairs, which needs an even row width"
        )));
    }
    // Key `j` is row `j` — no ring fold (see `Op::LightningIndexer`'s doc: causal masking
    // makes position 0 eligible for every query, so a wrapped cache has already lost a key
    // this op must score). Refuse one rather than read a row that holds another position.
    let cap_rows = (graph.desc(*k_cache).numel() / (*head_dim as usize).max(1)) as u32;
    if cap_rows < *kv_len {
        return Err(be(format!(
            "vulkan Op::LightningIndexer: indexer cache holds {cap_rows} rows but kv_len \
             is {kv_len} — a wrapped indexer cache has already lost keys this op must score"
        )));
    }
    // Score scratch, the `[n_kv, n_tokens]` tensor llama.cpp materializes too. Pooled: one
    // buffer per (rows, kv_len) shape shared by every indexer layer in the graph, since the
    // layers are serialized by dataflow. Fully written by phase 1 before phase 2 reads it.
    let sk = pooled(
        pool,
        be_,
        "lidx_scores",
        (*rows as usize) * (*kv_len as usize) * 4,
    )?;
    rec.lightning_indexer(
        r(*q)?,
        r(*k_cache)?,
        r(*weights)?,
        pool[&sk].as_ref(),
        r(*dst)?,
        *rows,
        *kv_len,
        *n_head,
        *head_dim,
        *top_k,
        *scale,
        *pos,
        *block_ratio,
    );
    Ok(())
}

pub(in crate::adapter) fn topk_mask(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::TopkMask {
        idx,
        dst,
        rows,
        kv_len,
        top_k,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::TopkMask` here");
    };
    // Every index the scatter writes must land inside the row. The kernel cannot refuse
    // the dispatch and an out-of-range write into an SSBO is undefined, so refuse here —
    // this is the same bound `Op::LightningIndexer` enforces on its own output.
    if *kv_len == 0 || *top_k == 0 {
        return Err(be(format!(
            "vulkan Op::TopkMask: kv_len {kv_len} / top_k {top_k} — a mask over no keys \
             selects nothing; the caller skips it"
        )));
    }
    if top_k > kv_len {
        return Err(be(format!(
            "vulkan Op::TopkMask: top_k {top_k} exceeds kv_len {kv_len} — the indices \
             cannot all name keys inside the mask row"
        )));
    }
    rec.topk_mask(r(*idx)?, r(*dst)?, *rows, *kv_len, *top_k);
    Ok(())
}

pub(in crate::adapter) fn compress_pool(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::CompressPool {
        values,
        scores,
        dst,
        blocks,
        window,
        n_embd,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::CompressPool` here");
    };
    if *window < 1 || *n_embd < 1 {
        return Err(be(format!(
            "vulkan Op::CompressPool: window {window} / n_embd {n_embd} — a block pools \
             at least one row of at least one channel"
        )));
    }
    rec.compress_pool(
        r(*values)?,
        r(*scores)?,
        r(*dst)?,
        *blocks,
        *window,
        *n_embd,
    );
    Ok(())
}

pub(in crate::adapter) fn gather_rows(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { graph, rec, .. } = cx;
    let Op::GatherRows {
        src,
        idx,
        dst,
        rows,
        idx_off,
        src_stride,
        src_col,
        n,
        group,
        dst_group_stride,
        dst_row_off,
        fill,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::GatherRows` here");
    };
    let n_src =
        infr_core::graph::check_gather_rows(graph, op).map_err(|e| be(format!("vulkan {e}")))?;
    // The shader's flat element index and the row bound are u32.
    if rows.checked_mul(*n).is_none() {
        return Err(be(format!(
            "vulkan Op::GatherRows: {rows} rows of {n} overflow the kernel's u32 index"
        )));
    }
    rec.gather_rows(
        r(*src)?,
        r(*idx)?,
        r(*dst)?,
        *rows,
        *idx_off,
        *src_stride,
        *src_col,
        *n,
        *group,
        *dst_group_stride,
        *dst_row_off,
        u32::try_from(n_src).unwrap_or(u32::MAX),
        *fill,
    );
    Ok(())
}
