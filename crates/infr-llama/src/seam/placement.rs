//! Placement decisions: the prefill chunk and its pins.

use super::*;
use infr_core::tier::{ATTN_MROWS_CHUNK, ATTN_SPLIT, SPLIT_K_END_ROWS};

mod room;
#[cfg(test)]
pub use room::POST_KV_DEVICE_RESERVE;
#[cfg(any(test, vulkan_backend))]
pub use room::staging_past_reserve;
#[cfg(all(test, vulkan_backend))]
pub use room::vram_settle_reads;
#[cfg(vulkan_backend)]
pub use room::{VRAM_SETTLE_STEP, settle_vram_reading};
pub use room::{placement_room, room_with_reclaimable};

mod layer_major;
#[cfg(test)]
pub use layer_major::HOST_LAYER_MAJOR_MIN_ROWS;
#[cfg(any(test, vulkan_backend))]
pub use layer_major::forced_layer_major_bytes;
#[cfg(vulkan_backend)]
pub use layer_major::stream_layer_major_bytes;
pub use layer_major::{
    host_layer_major, layer_major_act_bytes, layer_major_prefill, layer_major_row_bytes,
    layer_major_segment_rows, layer_major_segments, layer_major_this_prompt,
    session_layer_major_bytes,
};

/// Honest activation/scratch reservation for a DENSE model's placement decision: the transient
/// VRAM a resident session needs BEYOND weights + KV, at the largest shape it will ever run — a
/// full prefill chunk of `rows = min(ubatch, want_ctx)` rows (the runner chunks batched prefill at
/// INFR_UBATCH, default 1024; decode's single row is dwarfed by this).
///
/// Every term but one is per ROW of the prefill chunk (the exception is the decode logits row, a
/// fixed term below), and the whole estimate is checked against the backend's own high-water
/// mark of live activation bytes at the end of every generation (see
/// `DeviceMemory::activation_peak` and the runner's `activation reserve too low` warning), so the
/// numbers below are a fit to measurements rather than an argument:
/// - Internal graph tensors (`alloc_scratch`): fused gate_up out `[rows, 2*n_ff]` f32 + activated
///   intermediate `[rows, n_ff]` f32 + fused qkv staging + ~a dozen `[rows, n_embd]`-class f32/f16
///   temps. Modeled as `12*n_ff + 96*n_embd` per row (the n_embd umbrella also absorbs the
///   lin_a16/mmq activation-quant pools, which are n_embd/n_ff-wide f16/i8).
/// - `nonfa_pv`/`flash_po`: `8*rows*n_head*head_dim*4` per DISTINCT head shape — gemma4 alternates
///   SWA(256)/full(512) head dims, so BOTH pools live at once →
///   `32*n_head*(head_dim + head_dim_swa-if-distinct)` per row.
/// - `nonfa_s` (score tiles, non-flash tier only — any model with SWA layers or head_dim != 128):
///   `n_head*rows*kv_pad*4` (f32 scores, overwritten by the f16 probabilities), kv_pad = kv_len
///   rounded up to 256, i.e. `4*n_head*ctx_pad` per row at the final context. ONE live tile, not
///   two: the pool key includes the byte size, so a deep prefill does allocate a fresh (larger)
///   tile per chunk, but each chunk's `execute` drops its pool before the next one builds — and
///   every layer of a chunk shares one kv_len, so one size is live at a time. A tile past one
///   descriptor binding is not allocated at 4 bytes a score (the adapter takes split-K, or the
///   2-byte tile, which is no larger), so the term stops at [`NONFA_TILE_BIND_MAX_BYTES`] a chunk.
///   Uniform-hd-128 no-SWA models (llama/qwen3), and causal non-SWA hd-256 models without a
///   lightning indexer when the backend enables `attn_flash.hd256` ([`Backend::attn_flash_hd256`]),
///   ride the single-pass flash tier: no score tiles, only the (negligible) flash_pm/pl partials
///   — term skipped (with any short-turn split/fold shortfall beyond `attn_pv_extra` priced
///   directly).
///   A backend that cannot use the tile's room ([`Backend::attn_score_tile`]) is charged the
///   split-K partials of a short turn instead (`short_turn_split_bytes`), at every chunk height.
///   Below the 256-row rung a head-128 model with a sliding window is charged the part beyond its
///   `nonfa_pv` room (`attn_pv_extra`) of the 33-chunk adaptive bound, floored by the short-turn
///   partials clamped to the tile-shaped size.
///   Uniform-hd-128 no-SWA models keep no tile term on any backend; on a backend without the tile
///   they are charged the shortfall beyond `attn_pv_extra` of [`head128_split_bound`] — the larger
///   of the adaptive per-row grid (up to 1024-key chunks, up to 1024 chunks) and the rows-batched
///   grid (`ATTN_MROWS_CHUNK`-key chunks, up to 1024 chunks, over the split-K rows below
///   `attn_nc_fa.min_head_rows = 24`) — at any chunk height whose `attn_pv_extra` is smaller.
///   Where a model carried the tile, it keeps it with a lightning indexer (its score buffer grows
///   with depth on every device), and a DiffusionGemma model keeps it too (a canvas mask refuses
///   the non-coopmat flash tier and always takes split-K over the `canvas_length` rows, whose
///   partials outgrow a short turn's price at depth).
///
/// Times [`ACT_RESERVE_PAD`]. What is deliberately NOT here any more: a fixed 256 MiB that stood
/// in for the pool's block granularity, retained upload staging and weight-buffer padding.
/// Those are not activations at all — they are exactly what the runner's post-load re-clamp
/// ([`reclamp_ctx_to_live_room`]) prices by ASKING the device, so carrying an estimate of them
/// here as well is double-counting, and the estimate was 3.5x wrong at a 128-row chunk.
///
/// The session's decode logits row ([`logits_row_bytes`]) is added after the pad: a device
/// allocation the session holds for its whole life, priced by its size rather than left to
/// [`ACT_RESERVE_PAD`], which covers the gap between the per-row terms and the measured peaks.
/// The fused residuals' `n_embd`-wide padded GEMM destination (`padded_dst_bytes`) is added after
/// the pad too: one buffer the layers of a forward share, priced by its size.
/// For a non-f16 KV cache on Vulkan, the prefill dequant scratch (`kvdeq_k` / `kvdeq_v`, two
/// bytes per element up to each layer's cache row capacity) is added after the pad too, priced by
/// its exact size.
///
/// Always taken at an EXPLICIT chunk height: every caller (the try-resident sweep, the streaming
/// budget, the context-fit math) walks [`ubatch_candidates`] rather than assuming the default
/// 1024-row chunk — assuming it is what let the KV-format decision and the placement decision
/// disagree.
pub fn dense_act_reserve_with_kv(
    cfg: &Config,
    want_ctx: usize,
    ubatch: usize,
    ring: bool,
    k_fmt: DType,
    v_fmt: DType,
) -> u64 {
    dense_act_reserve_for_kv(
        cfg,
        want_ctx,
        ubatch,
        with_placement_pins(|p| p.act_arena),
        ring,
        k_fmt,
        v_fmt,
    )
}

/// [`dense_act_reserve_with_kv`] for default `(false, F16, F16)` KV cache settings.
#[cfg(test)]
pub fn dense_act_reserve_at(cfg: &Config, want_ctx: usize, ubatch: usize) -> u64 {
    dense_act_reserve_with_kv(cfg, want_ctx, ubatch, false, DType::F16, DType::F16)
}

/// [`dense_act_reserve_for_kv`] for default `(false, F16, F16)` KV cache settings.
#[cfg(test)]
pub fn dense_act_reserve_for(cfg: &Config, want_ctx: usize, ubatch: usize, act_arena: bool) -> u64 {
    dense_act_reserve_for_kv(
        cfg,
        want_ctx,
        ubatch,
        act_arena,
        false,
        DType::F16,
        DType::F16,
    )
}

/// [`dense_act_reserve_with_kv`] for an explicit `act_arena` setting: when `false`, the
/// separate-buffer baseline; when `true`, the analytical planned-arena peak (cross-layer live
/// streams plus the peak over non-overlapping SSA per-layer phases and op-scoped `ExtraScratch`,
/// including one layer's op-local MoE routing/bucket buffers and DeltaNet split-scan scratch)
/// scaled by [`ACT_ARENA_RESERVE_PAD`], plus the unpadded non-flash score tile (or what stands in
/// for it, see [`dense_act_reserve_with_kv`] and [`Backend::attn_score_tile`]),
/// [`logits_row_bytes`], the fused residuals' `n_embd`-wide padded GEMM destination
/// (`padded_dst_bytes`, in both settings), and Vulkan's unpadded `kvdeq_k`/`kvdeq_v` f16 prepass
/// scratch for any non-f16 KV side, never exceeding the separate-buffer baseline.
pub fn dense_act_reserve_for_kv(
    cfg: &Config,
    want_ctx: usize,
    ubatch: usize,
    act_arena: bool,
    ring: bool,
    k_fmt: DType,
    v_fmt: DType,
) -> u64 {
    // Prefill GEMM outputs pad rows to 64 (see the Vulkan adapter's `alloc_scratch`).
    let rows = ubatch.min(want_ctx).max(1).next_multiple_of(64) as u64;
    // Attention pv accumulators: one pool per distinct (n_head, head_dim) shape.
    let hd_shapes = if cfg.swa_window > 0 && cfg.head_dim_swa != cfg.head_dim {
        cfg.head_dim + cfg.head_dim_swa
    } else {
        cfg.head_dim
    };
    let attn_pv = 32 * cfg.n_head * hd_shapes;
    // Non-flash score tiles (see the doc above): skipped for uniform-hd-128 no-SWA models.
    // When ONLY the SWA layers miss the flash tier (hd == 128, e.g. gemma3-12b: full layers are
    // Causal+hd128 = flash), the widest score tile is the SWA ring's `window + chunk` rows, not
    // the full context.
    let kv_span = if cfg.max_head_dim() == 128 && cfg.swa_window > 0 {
        want_ctx.min(cfg.swa_window.saturating_add(ubatch))
    } else {
        want_ctx
    };
    let head128_no_window = cfg.swa_window == 0 && cfg.max_head_dim() == 128;
    let hd256_flash_no_window = cfg.swa_window == 0
        && cfg.max_head_dim() == 256
        && !cfg.non_causal
        && !cfg.diffusion_gemma
        && cfg.indexer_top_k == 0
        && cfg.canvas_length == 0
        && !cfg.has_mla()
        && with_placement_pins(|p| p.flash_hd256);
    let flash_no_window = head128_no_window || hd256_flash_no_window;
    let head128_with_window = cfg.swa_window > 0 && cfg.max_head_dim() == 128;
    let mut attn_s = if flash_no_window {
        0
    } else {
        (4 * cfg.n_head * kv_span.next_multiple_of(256))
            .min((NONFA_TILE_BIND_MAX_BYTES / rows) as usize)
    };
    // The lightning indexer's score buffer is `[rows, kv_len]` whatever the device, and this term
    // is what covers it. A canvas model keeps the tile's price too: `nc_fa_admits` refuses a
    // canvas mask and `split_k_forced` forces split-K for it, over `canvas_length` rows rather
    // than a short turn's, which stay below `SPLIT_K_END_ROWS`.
    let score_tile =
        with_placement_pins(|p| p.score_tile) || cfg.indexer_top_k > 0 || cfg.canvas_length > 0;
    // The non-FA `pv` room the base carries; windowed head-128 models below the 256-row rung, and
    // head-128 or `flash_hd256` head-256 no-window models at any chunk height where their split-K
    // (or GQA-fold) bound exceeds it, are charged the shortfall beyond it.
    let attn_pv_extra = rows.saturating_mul(
        32u64
            .saturating_mul(cfg.n_head as u64)
            .saturating_mul(cfg.max_head_dim() as u64)
            .saturating_add(64u64.saturating_mul(cfg.n_head as u64)),
    );
    let mut split_bytes = 0;
    if !score_tile && attn_s > 0 {
        let chunked_split =
            short_turn_split_bytes(cfg, want_ctx, ubatch.min(want_ctx)).min(rows * attn_s as u64);
        split_bytes = if head128_with_window && rows < 256 {
            head128_window_split_bound(cfg)
                .saturating_sub(attn_pv_extra)
                .max(chunked_split)
        } else {
            chunked_split
        };
        attn_s = 0;
    }
    // MoE expert scratch (`moe_*` / `moe_pgb_*` in the Vulkan adapter). Its pools are sized by
    // (row, expert) PAIRS, not rows — the batched path buckets every row's `n_used` picks and runs
    // them through the expert FFN together — so the per-row cost carries an `n_used` multiplier.
    // Per pair: the gate+up output `2*n_ff_exp` f32, the activated intermediate `n_ff_exp` f32,
    // the down-projection's f32 result `n_embd`, and the int8 activation-quant pools (one byte per
    // element plus two f16 scales per 32-element block, on both the `n_embd` and `n_ff_exp` sides).
    let moe = cfg.moe.as_ref().map_or(0, |m| {
        let per_pair = 3 * m.n_ff_exp * 4 + cfg.n_embd * 4 + m.n_ff_exp + cfg.n_embd;
        m.n_used * per_pair
    });
    // qwen35's gated-DeltaNet mixer scratch, which the `n_embd` umbrella above does not cover: its
    // buffers are keyed on the SSM dims, not on n_embd, and a hybrid model held 1.53x the umbrella
    // (Qwen3.5-9B, `activation reserve too low` at a 1024-row chunk). Named one for one after the
    // `dn_*` internals the runner's graph declares, all f32 and all `batch`-wide, so the two lists
    // can be read side by side: qkv + conv out (conv channels each), z (d_inner), q + k (key dim
    // each), v + out (value dim each), beta + alpha (one per v-head).
    // Plus its attention's `qg`, which every arch declares but only this one reads: qwen35
    // interleaves q and gate in one projection, so `qg` is DOUBLE the q width and the
    // umbrella's n_embd term does not cover it.
    let deltanet = if cfg.has_deltanet() {
        4 * (2 * cfg.q35_conv_channels()
            + cfg.ssm_d_inner
            + 2 * cfg.q35_num_k_heads() * cfg.q35_head_k_dim()
            + 2 * cfg.q35_num_v_heads() * cfg.q35_head_v_dim()
            + 2 * cfg.q35_num_v_heads())
            + 8 * cfg.n_head * cfg.max_head_dim()
    } else {
        0
    };
    // LFM's scratch (the runner's `lfm_scratch`): the B | C | X
    // in-projection (three n_embd), the conv output (n_embd) and the per-head gate logits (LFM3).
    let shortconv = if cfg.lfm2 || cfg.lfm3 {
        4 * (4 * cfg.n_embd + if cfg.lfm3 { cfg.n_head } else { 0 })
    } else {
        0
    };
    let mamba2 = if cfg.nemotron_h || cfg.falcon_h1 || cfg.granite_hybrid || cfg.plamo2 {
        4 * (cfg.mamba2_in_proj_dim()
            + 2 * cfg.q35_conv_channels()
            + 2 * cfg.ssm_d_inner
            + 2 * cfg.ssm_n_group.max(1) * cfg.ssm_d_state
            + cfg.ssm_dt_rank
            + if cfg.falcon_h1 { cfg.n_embd } else { 0 }
            + if cfg.plamo2 {
                cfg.ssm_d_inner + 2 * cfg.ssm_d_state + 2 * cfg.plamo2_dt_dim()
            } else {
                0
            })
    } else {
        0
    };
    let per_row = (12 * cfg.n_ff
        + 96 * cfg.n_embd
        + if cfg.cohere2 { 4 * cfg.n_embd } else { 0 }
        + attn_pv
        + attn_s
        + moe
        + deltanet
        + shortconv
        + mamba2) as u64;
    let split_shortfall = if !score_tile && head128_no_window {
        head128_split_bound(cfg, want_ctx, ubatch.min(want_ctx).max(1))
            .saturating_sub(attn_pv_extra)
    } else if hd256_flash_no_window {
        // `flash_fold_plan` only runs below 64 rows at deep context, padded to 64 rows, across
        // up to `ATTN_FLASH_FOLD_MAX_SPLITS` splits of `(flash_po, flash_pm, flash_pl)`.
        let fold_bound = if want_ctx >= ATTN_NC_FA_MIN_KV_DEEP {
            ATTN_FLASH_FOLD_MAX_SPLITS
                .saturating_mul(64)
                .saturating_mul(cfg.n_head as u64)
                .saturating_mul(cfg.max_head_dim() as u64 + 2)
                .saturating_mul(4)
        } else {
            0
        };
        hd256_split_bound(cfg, want_ctx, ubatch.min(want_ctx).max(1))
            .max(fold_bound)
            .saturating_sub(attn_pv_extra)
    } else {
        0
    };
    let logits = logits_row_bytes(cfg);
    let padded_dst = padded_dst_bytes(cfg, rows);
    let kv_deq_sep = kv_deq_scratch_bytes(cfg, want_ctx, ring, ubatch, false, k_fmt, v_fmt);
    let separate = (rows * per_row * ACT_RESERVE_PAD.0 / ACT_RESERVE_PAD.1)
        .saturating_add(split_bytes)
        .saturating_add(split_shortfall)
        .saturating_add(logits)
        .saturating_add(padded_dst)
        .saturating_add(kv_deq_sep);
    if !act_arena {
        return separate;
    }

    let max_hd = cfg.max_head_dim() as u64;
    let n_head = cfg.max_n_head() as u64;
    let n_embd = cfg.n_embd as u64;
    let max_qrow = n_head.saturating_mul(max_hd);
    // Cross-layer live stream: `hidden` (`4*n_embd` per row, either an `Input` outside the arena
    // or an `Internal` inside it), plus gemma4 E2B's `per_layer_inp` and DeepSeek V4's widened
    // hyper-connection ping-pong stream (`hcr[0..2]`).
    let cross_layer = rows.saturating_mul(
        4u64.saturating_mul(n_embd)
            .saturating_add(
                4u64.saturating_mul(cfg.n_layer as u64)
                    .saturating_mul(cfg.n_embd_per_layer as u64),
            )
            .saturating_add(
                8u64.saturating_mul(cfg.hc_mult as u64)
                    .saturating_mul(n_embd),
            ),
    );
    // Op-internal `ExtraScratch` buffers are op-scoped (`first_op == last_op` or short memo
    // chains), and `Graph::ssa_split_internals` gives every per-layer phase disjoint `Internal`
    // lifetimes, so attention, dense FFN, MoE FFN, and recurrent mixers reuse the same arena
    // space instead of stacking.
    let attn_internals_per_row = 6u64
        .saturating_mul(max_qrow)
        // qwen35 keeps `qg` (`[rows, 2*max_qrow]`) live across `Op::Attention` for the
        // post-attention sigmoid gate.
        .saturating_add(if cfg.has_deltanet() {
            8u64.saturating_mul(max_qrow)
        } else {
            0
        })
        // LFM3 and step35 keep `hn` live across `Op::Attention` for the post-attention
        // `head_gate`.
        .saturating_add(if cfg.lfm3 || cfg.step35 {
            4u64.saturating_mul(n_embd)
        } else {
            0
        })
        .saturating_add(if cfg.has_mla() {
            let mla_q = n_head.saturating_mul((cfg.max_head_k_mla() + cfg.qk_rope_dim) as u64);
            let mla_kv = (cfg.max_kv_lora_rank() + cfg.qk_rope_dim) as u64;
            4u64.saturating_mul(mla_q.saturating_add(2u64.saturating_mul(mla_kv)))
        } else {
            0
        });
    let attn_phase = rows
        .saturating_mul(attn_internals_per_row)
        .saturating_add(attn_pv_extra);
    let has_dense_ffn =
        cfg.moe.is_none() || cfg.dual_moe() || (0..cfg.n_layer).any(|l| !cfg.is_moe_layer(l));
    let dense_ffn_phase = if has_dense_ffn {
        let n_ff = cfg.n_ff as u64;
        let par_attn = if cfg.cohere2 { 4 * n_embd } else { 0 };
        rows.saturating_mul(
            12u64
                .saturating_mul(n_ff)
                .max(
                    8u64.saturating_mul(n_ff)
                        .saturating_add(6u64.saturating_mul(n_embd)),
                )
                .saturating_add(par_attn),
        )
    } else {
        0
    };
    let attn_s_total = if flash_no_window {
        split_shortfall
    } else if !score_tile {
        split_bytes
    } else {
        let kv_pad = (kv_span as u64).saturating_add(255) & !255;
        rows.saturating_mul(4)
            .saturating_mul(n_head)
            .saturating_mul(kv_pad)
            .min(NONFA_TILE_BIND_MAX_BYTES)
    };
    let moe_phase = cfg.moe.as_ref().map_or(0, |m| {
        let n_used = m.n_used as u64;
        let n_ff_exp = m.n_ff_exp as u64;
        let npad = (rows.saturating_mul(n_used).saturating_add(63) & !63).saturating_add(64);
        let extra = npad.saturating_mul(
            13u64
                .saturating_mul(n_ff_exp)
                .saturating_add(5u64.saturating_mul(n_embd))
                .saturating_add(n_ff_exp.saturating_add(n_embd) / 4),
        );
        // `hn` + `sub` (plus dual-MoE branch buffers when both dense and MoE run in one layer).
        let moe_internals = rows.saturating_mul(if cfg.dual_moe() {
            20u64.saturating_mul(n_embd)
        } else {
            8u64.saturating_mul(n_embd)
        });
        // Op-local MoE routing/bucket buffers (`add_op_local` in `arena_scratch/moe.rs`): one
        // layer lives in the arena at a time.
        let routing = 4u64.saturating_mul(
            rows.saturating_mul(m.n_expert as u64)
                .saturating_add(3u64.saturating_mul(m.n_expert as u64))
                .saturating_add(5u64.saturating_mul(rows).saturating_mul(n_used)),
        );
        moe_internals.saturating_add(extra).saturating_add(routing)
    });
    // Op-local DeltaNet split-scan scratch (`add_op_local` in `arena_scratch.rs`): one layer
    // lives in the arena at a time inside `dn_phase`.
    let dn_op_scratch = if cfg.has_deltanet() && rows > 1 {
        let nk = cfg.q35_num_k_heads() as u64;
        let kd = cfg.q35_head_k_dim() as u64;
        let nv = cfg.q35_num_v_heads() as u64;
        let vd = cfg.q35_head_v_dim() as u64;
        let nchunk = rows.div_ceil(32);
        let chunked_extra = if kd == 128 && vd.is_multiple_of(2) {
            0
        } else {
            8192u64
                .saturating_mul(nchunk)
                .saturating_mul(nk)
                .saturating_add(256u64.saturating_mul(nchunk).saturating_mul(nv))
        };
        4u64.saturating_mul(rows)
            .saturating_mul(
                2u64.saturating_mul(nk)
                    .saturating_mul(kd)
                    .saturating_add(2u64.saturating_mul(nv)),
            )
            .saturating_add(chunked_extra)
    } else {
        0
    };
    let dn_phase = if cfg.has_deltanet() {
        // DeltaNet mixer internals (excluding `qg`, which belongs to `attn_phase`).
        let dn_mixer = 4u64.saturating_mul(
            (2 * cfg.q35_conv_channels()
                + cfg.ssm_d_inner
                + 2 * cfg.q35_num_k_heads() * cfg.q35_head_k_dim()
                + 2 * cfg.q35_num_v_heads() * cfg.q35_head_v_dim()
                + 2 * cfg.q35_num_v_heads()) as u64,
        );
        rows.saturating_mul(dn_mixer).saturating_add(dn_op_scratch)
    } else {
        0
    };
    let sc_phase = rows.saturating_mul(shortconv as u64);
    let m2_phase = rows.saturating_mul(mamba2 as u64);
    let phase_peak = attn_phase
        .max(dense_ffn_phase)
        .max(moe_phase)
        .max(dn_phase)
        .max(sc_phase)
        .max(m2_phase);
    let padded = cross_layer
        .saturating_add(phase_peak)
        .saturating_mul(ACT_ARENA_RESERVE_PAD.0)
        / ACT_ARENA_RESERVE_PAD.1;
    let kv_deq_arena = kv_deq_scratch_bytes(cfg, want_ctx, ring, ubatch, true, k_fmt, v_fmt);
    padded
        .saturating_add(attn_s_total)
        .saturating_add(kv_deq_arena)
        .saturating_add(logits)
        .saturating_add(padded_dst)
        .min(separate)
}

/// Bytes of Vulkan KV-cache dequantization scratch (`kvdeq_k` and `kvdeq_v`) held live during
/// prefill for `(k_fmt, v_fmt)` at `want_ctx` and chunk `ubatch`:
/// - Each non-f16 side expands to f16 (`2` bytes/elem) up to the layer's cache row capacity
///   ([`kv_rows_at`] with `KvRowAlign::NONE`), using the layer's per-side row width
///   ([`kv_row_elems`]).
/// - DeepSeek2 MLA (`has_mla`) is f16-only on GPU and never allocates `kvdeq`, and DeepSeek4
///   shares `k_cache == v_cache` (`kv_row_elems` returns `v_row = 0`), so neither allocates
///   `kvdeq_v`.
/// - Under `act_arena = true`, `kvdeq_k`/`kvdeq_v` are op-local `ExtraScratch`, so layers reuse
///   arena space and the peak is the widest single layer (`max_l (k_l + v_l)`).
/// - Under `act_arena = false`, `ScratchPool::fallback` caches one buffer per `(tag, bytes)`, so
///   distinct layer sizes stay live concurrently during a chunk.
fn kv_deq_scratch_bytes(
    cfg: &Config,
    want_ctx: usize,
    ring: bool,
    ubatch: usize,
    act_arena: bool,
    k_fmt: DType,
    v_fmt: DType,
) -> u64 {
    if cfg.has_mla() {
        return 0;
    }
    let v_fmt = kv_v_fmt(cfg, k_fmt, v_fmt);
    let deq_k = k_fmt != DType::F16;
    let deq_v = v_fmt != DType::F16;
    if !deq_k && !deq_v {
        return 0;
    }
    // Only F16/Q8_0 caches ring; every other non-f16 format keeps full-context caches.
    let ring = ring
        && matches!(k_fmt, DType::F16 | DType::Q8_0)
        && matches!(v_fmt, DType::F16 | DType::Q8_0);
    let mut arena_peak = 0u64;
    let mut distinct_k = std::collections::BTreeSet::new();
    let mut distinct_v = std::collections::BTreeSet::new();
    for l in 0..cfg.n_layer {
        let (k_row, v_row) = kv_row_elems(cfg, l);
        if k_row == 0 && v_row == 0 {
            continue;
        }
        let rows = kv_rows_at(cfg, l, want_ctx, ring, ubatch, KvRowAlign::NONE) as u64;
        let k_bytes = if deq_k && k_row > 0 {
            rows.saturating_mul(k_row as u64).saturating_mul(2)
        } else {
            0
        };
        let v_bytes = if deq_v && v_row > 0 {
            rows.saturating_mul(v_row as u64).saturating_mul(2)
        } else {
            0
        };
        if act_arena {
            arena_peak = arena_peak.max(k_bytes.saturating_add(v_bytes));
        } else {
            if k_bytes > 0 {
                distinct_k.insert(k_bytes);
            }
            if v_bytes > 0 {
                distinct_v.insert(v_bytes);
            }
        }
    }
    if act_arena {
        arena_peak
    } else {
        distinct_k
            .into_iter()
            .fold(0u64, u64::saturating_add)
            .saturating_add(distinct_v.into_iter().fold(0u64, u64::saturating_add))
    }
}

/// The `n_embd`-wide padded GEMM destination of the fused residuals in a prefill of `rows` (a
/// multiple of 64), and no other: the Vulkan adapter writes their GEMM there, outside the arena,
/// because the `hidden` Input they add into is not a row-padded `Internal`, and every layer
/// shares it. The adapter keeps one such buffer per size, so a multi-row `logits` output holds a
/// further one, which this does not price.
fn padded_dst_bytes(cfg: &Config, rows: u64) -> u64 {
    rows.saturating_mul(4).saturating_mul(cfg.n_embd as u64)
}

/// Maximum chunk count `attn_combine.comp` merges (`infr_vulkan::adapter::ATTN_MAX_CHUNKS`).
const ATTN_MAX_CHUNKS: u64 = 1024;

/// Ceiling of `attn_nc_fa.min_head_rows` across built-in no-tile Vulkan tuning fixtures.
const ATTN_NC_FA_MIN_HEAD_ROWS: usize = 24;

/// Default `attn_flash.min_head_rows` floor for coopmat flash prefill (`hd == 256`).
const ATTN_FLASH_MIN_HEAD_ROWS: usize = 64;

/// Default `attn_flash.fold_max_splits` ceiling for GQA-folded flash prefill (`hd == 256`).
const ATTN_FLASH_FOLD_MAX_SPLITS: u64 = 32;

/// Default `attn_flash.min_rows` floor shared by `nc_fa_admits`.
const ATTN_NC_FA_MIN_ROWS: usize = 8;

/// Ceiling of `attn_flash.min_kv_deep` across built-in no-tile Vulkan tuning fixtures.
const ATTN_NC_FA_MIN_KV_DEEP: usize = 8192;

/// The reserve floor for a head-128 windowed short turn below 256 rows: the most rows per-row
/// split-K takes there (one below [`SPLIT_K_END_ROWS`]) over one chunk past the adaptive per-row
/// grid's target ([`ATTN_SPLIT`], whose floor division can add one).
fn head128_window_split_bound(cfg: &Config) -> u64 {
    (SPLIT_K_END_ROWS as u64 - 1)
        .saturating_mul(cfg.n_head as u64)
        .saturating_mul(ATTN_SPLIT.target_chunks as u64 + 1)
        .saturating_mul(cfg.max_head_dim() as u64 + 2)
        .saturating_mul(4)
}

/// Worst-case split-K partials (`split_pm`, `split_pl`, `split_pacc`) for a no-window turn of up
/// to `batch` rows over `span_keys` keys:
///
/// - Below [`ATTN_NC_FA_MIN_KV_DEEP`] (`8192`), the deep flash tier (`attn_nc_fa` or
///   `attn_flash` at `hd == 256`) is inactive, so up to `SPLIT_K_END_ROWS - 1` (`63`) rows take
///   the adaptive per-row grid (`ATTN_SPLIT`: 64-key chunks up to 2048 keys, then up to 33 chunks;
///   `0` when `span_keys <= 64`, where `span > chunk` is false and split-K does not run).
/// - At `span_keys >= ATTN_NC_FA_MIN_KV_DEEP`, the flash tier admits `rows >= 8` with
///   `rows * n_kv >= min_head_rows`, so split-K serves at most
///   `max(7, (min_head_rows - 1) / n_kv)` rows (capped by `batch`), pricing the adaptive grid (up
///   to [`ATTN_SPLIT.max_chunk`] = `1024`-key chunks, up to [`ATTN_MAX_CHUNKS`] chunks) and, when
///   `allow_batched` is true (`hd <= 128`), the rows-batched grid ([`ATTN_MROWS_CHUNK`] = `256`-key
///   chunks, up to [`ATTN_MAX_CHUNKS`] chunks, `rows >= 2`), floored by the sub-8192 peak so the
///   bound never falls as `span_keys` grows.
fn split_bound_for(
    cfg: &Config,
    span_keys: usize,
    batch: usize,
    min_head_rows: usize,
    allow_batched: bool,
) -> u64 {
    let span = span_keys as u64;
    let adaptive_chunks = if span <= ATTN_SPLIT.min_chunk as u64 {
        0
    } else if span <= (ATTN_SPLIT.min_chunk * ATTN_SPLIT.target_chunks) as u64 {
        span.div_ceil(ATTN_SPLIT.min_chunk as u64)
    } else {
        span.div_ceil(ATTN_SPLIT.max_chunk as u64)
            .max(ATTN_SPLIT.target_chunks as u64 + 1)
            .min(ATTN_MAX_CHUNKS)
    };
    let sub_deep_rows = batch.min(SPLIT_K_END_ROWS - 1) as u64;
    let row_chunks = if span_keys < ATTN_NC_FA_MIN_KV_DEEP {
        sub_deep_rows.saturating_mul(adaptive_chunks)
    } else {
        let below_deep = sub_deep_rows.saturating_mul(ATTN_SPLIT.target_chunks as u64 + 1);
        let max_deep_rows =
            batch.min((ATTN_NC_FA_MIN_ROWS - 1).max((min_head_rows - 1) / cfg.n_kv.max(1))) as u64;
        let adaptive_deep = max_deep_rows.saturating_mul(adaptive_chunks);
        let batched_chunks = if allow_batched && max_deep_rows >= 2 {
            span.div_ceil(ATTN_MROWS_CHUNK as u64).min(ATTN_MAX_CHUNKS)
        } else {
            0
        };
        let batched_deep = max_deep_rows.saturating_mul(batched_chunks);
        below_deep.max(adaptive_deep).max(batched_deep)
    };
    row_chunks
        .saturating_mul(cfg.n_head as u64)
        .saturating_mul(cfg.max_head_dim() as u64 + 2)
        .saturating_mul(4)
}

/// [`split_bound_for`] for head-128 no-window models without the score tile (`attn_nc_fa` floor
/// `min_head_rows = 24`, rows-batched split-K eligible).
pub(super) fn head128_split_bound(cfg: &Config, span_keys: usize, batch: usize) -> u64 {
    split_bound_for(cfg, span_keys, batch, ATTN_NC_FA_MIN_HEAD_ROWS, true)
}

/// [`split_bound_for`] for `flash_hd256` head-256 no-window models (`attn_flash.min_head_rows = 64`
/// default floor, rows-batched split-K ineligible above `hd = 128`).
fn hd256_split_bound(cfg: &Config, span_keys: usize, batch: usize) -> u64 {
    split_bound_for(cfg, span_keys, batch, ATTN_FLASH_MIN_HEAD_ROWS, false)
}

/// The key chunk a short turn is priced at under a head wider than 128. This is the price's own
/// assumption, not a router constant: the adaptive grid ([`ATTN_SPLIT`]) picks the chunk there.
const SHORT_TURN_WIDE_HD_CHUNK: usize = 512;

/// The most chunks a short turn is priced at while its chunk is the adaptive grid's floor
/// (`ATTN_SPLIT.min_chunk`): the price's own margin, not a router constant.
const SHORT_TURN_FLOOR_CHUNKS_MAX: u64 = 64;

/// The split-K partials (`split_pm`, `split_pl`, `split_pacc`) of a `turn`-row prefill over
/// `span_keys` keys: what a turn below the flash row floor holds on a device without the score tile,
/// where longer prefills take `attn_nc_fa`, which holds nothing. Priced at the most rows split-K
/// takes there (one below [`SPLIT_K_END_ROWS`]); [`ATTN_MROWS_CHUNK`]-key chunks under a head 128
/// wide or less (the rows-batched grid's fixed chunk, which a raised flash row floor can reach
/// there) and [`SHORT_TURN_WIDE_HD_CHUNK`]-key chunks otherwise; and the larger of that chunked
/// count or the floor-sized chunks up to [`SHORT_TURN_FLOOR_CHUNKS_MAX`].
fn short_turn_split_bytes(cfg: &Config, span_keys: usize, turn: usize) -> u64 {
    let rows = turn.clamp(1, SPLIT_K_END_ROWS - 1) as u64;
    let span = span_keys as u64;
    let chunk = if cfg.max_head_dim() <= 128 {
        ATTN_MROWS_CHUNK
    } else {
        SHORT_TURN_WIDE_HD_CHUNK
    } as u64;
    let floor_chunks = span
        .div_ceil(ATTN_SPLIT.min_chunk as u64)
        .min(SHORT_TURN_FLOOR_CHUNKS_MAX);
    let chunks = span.div_ceil(chunk).max(floor_chunks);
    rows.saturating_mul(cfg.n_head as u64)
        .saturating_mul(chunks)
        .saturating_mul(cfg.max_head_dim() as u64 + 2)
        .saturating_mul(4)
}

/// The device bytes of one session's decode logits row: the device-local buffer
/// [`logits::HostLogits::session_row`] gives the LM head, none when the session's pins say the
/// row is written to the host buffer directly (`logits.decode_row = direct`). Priced otherwise
/// even where the buffer is mapped device-local memory (the Intel Xe1 iGPU) and the head writes
/// it directly anyway, which only a live buffer can say; so a one-shot scope
/// ([`enter_backend_scope`], default pins, a multi-device wrapper) prices a row it places direct.
pub fn logits_row_bytes(cfg: &Config) -> u64 {
    if with_placement_pins(|p| p.logits_direct) {
        0
    } else {
        cfg.vocab as u64 * std::mem::size_of::<f32>() as u64
    }
}

/// The decode logits rows of `n_slots` sessions on one backend beyond the first, whose row
/// [`dense_act_reserve_with_kv`] already prices: each slot holds a row of its own, while the
/// activation reserve is taken once per backend.
pub fn extra_slot_logits_rows(cfg: &Config, n_slots: usize) -> u64 {
    (n_slots.max(1) as u64 - 1).saturating_mul(logits_row_bytes(cfg))
}

/// The most one chunk's non-flash score tile allocates: Vulkan's `maxStorageBufferRange` is a
/// `u32`, so no device binds more, and the adapter takes another route (split-K, or the 2-byte
/// tile) where the 4-byte tile would pass it. A device with a smaller range only makes the
/// reserve an over-estimate.
pub const NONFA_TILE_BIND_MAX_BYTES: u64 = u32::MAX as u64;

/// Safety pad on [`dense_act_reserve_with_kv`]'s per-row terms, as `(numerator, denominator)`.
///
/// **What it covers.** The terms above name the pools a forward allocates, but WHICH pools it
/// allocates is a tier decision the Vulkan adapter takes per layer, per op, on row count / head
/// dim / mask / KV dtype / coopmat capability — and the per-arch algebra is fit to the graphs that
/// have been measured, not to the ones that have not. This pad is that distance.
///
/// **Sized by measurement, against the backend's own high-water mark**
/// (`DeviceMemory::activation_peak` — every row below is reproducible with
/// `RUST_LOG=infr_llama=debug` on the run named, and the runner warns when a peak lands above the
/// reserve). Unpadded model against measured peak, all on a 24 GiB 7900 XTX:
///
/// | model                | chunk | ctx     | modeled MiB | measured MiB | measured / modeled |
/// | -------------------- | ----- | ------- | ----------- | ------------ | ------------------ |
/// | Qwen3.5-4B-MTP Q4_K_M| 1024  |   2 064 |         724 |        1 027 |              1.42x |
/// | Qwen3.5-9B Q4_K_M    | 1024  |   2 064 |         904 |        1 112 |              1.23x |
/// | Llama-3.2-1B Q4_K_M  | 1024  |   2 064 |         406 |          429 |              1.06x |
/// | Qwen3-30B-A3B Q4_K_M | 1024  |     528 |         309 |          291 |              0.94x |
/// | gemma-3-12b Q4_K_M   | 1024  | 131 072 |       3 811 |        4 735 |              1.24x |
/// | gemma-4-31B UD-Q5_K_XL| 128  |  15 440 |         261 |          334 |              1.28x |
///
/// 1.5 is the first rung above the worst of them (the MTP 4B at 1.42x). The hybrid archs are what
/// set it: their DeltaNet mixer and double-width q projection are named terms, and the residue
/// is still the largest — which is the argument for deriving these bytes from the graph the runner
/// already builds rather than re-deriving them here (docs/backlog/memory-fit-estimates-left.md).
pub(super) const ACT_RESERVE_PAD: (u64, u64) = (3, 2);

/// Safety pad on [`dense_act_reserve_for_kv`]'s planned-arena peak and un-arena'd transients when
/// `act_arena` is active, as `(numerator, denominator)` (1.15x).
pub(super) const ACT_ARENA_RESERVE_PAD: (u64, u64) = (23, 20);

/// Batched-prefill micro-batch: rows per prefill chunk (`device.ubatch` / `INFR_UBATCH`, else what
/// placement pinned, else the default for the backend class the current [`PlacementPins`] were
/// made for — [`default_ubatch_rows`], smaller on an INTEGRATED GPU). ONE reader funnel — the
/// prefill loop, the activation reserve, and the SWA ring sizing below all derive from this,
/// because the ring's correctness bound is "window + one whole prefill chunk".
///
/// **`ubatch_specified` IS needed.**
/// `INFR_UBATCH` is a two-consumer knob — the VALUE here, and the PRESENCE the placement
/// sweeps read ([`user_pinned_ubatch`]) — and the two DISAGREE about an unusable value, as the KV
/// dtypes do: `INFR_UBATCH=0` (and garbage) yields NO height while still disabling the sweep. That
/// is not a corner case: `infr … -u 0` is the DOCUMENTED "stay adaptive" spelling and the CLI
/// publishes it verbatim. Collapsing both readers onto `device.ubatch.is_some()` would silently
/// re-enable the residency sweep for it, so `DeviceCfg` carries the presence flag separately.
///
/// Whatever the height, the scope's model cap ([`moe_small_m_chunk_cap`], pinned by
/// [`enter_model_scope`] / [`PlacementPins::for_model`]) bounds it — an explicit `INFR_UBATCH`
/// included, since the cap keeps a chunk inside the range the small-m expert path was measured at
/// rather than tuning throughput.
pub fn ubatch_rows(ec: &EngineConfig) -> usize {
    use std::sync::atomic::Ordering::Relaxed;
    with_placement_pins(|p| {
        let rows =
            ec.device
                .ubatch
                .filter(|&v| v > 0)
                .unwrap_or_else(|| match p.ubatch.load(Relaxed) {
                    0 => p.default_ubatch, // nothing pinned
                    rows => rows,
                });
        match p.moe_chunk_cap.load(Relaxed) {
            0 => rows, // no cap
            cap => rows.min(cap),
        }
    })
}

/// Whether a run on `be` puts its MoE expert GEMMs on the packed int8 dot: the device has it
/// (`caps.i8_dot`) and the backend's `moe.int8_experts` tuning switch is on (`None` from a backend
/// without a tuning layer, read as the parameter's default, on). The batched and paged int8 expert
/// GEMMs are dp4a only, so this is one of the two batched arms [`moe_small_m_chunk_cap`] reads —
/// the other is the backend's batched fp32 K-quant expert GEMM
/// ([`crate::seam::moe_experts_run_kq_fma`]).
pub fn moe_experts_run_int8(be: &dyn Backend) -> bool {
    be.capabilities().i8_dot && be.moe_experts_int8().unwrap_or(true)
}

/// The prefill chunk cap a model needs on a backend whose expert arm is `arm`
/// ([`crate::seam::moe_expert_arm`]), or `None`: an MoE model runs every `Op::MoeFfn` through the
/// small-m expert path, at any chunk height, when no batched expert GEMM covers it
/// ([`MoeExpertArm::SmallM`]: the device's `caps.i8_dot` and `moe.int8_experts` run no batched
/// int8 expert GEMM, and no batched fp32 K-quant expert GEMM serves its routed layers) or when its
/// expert widths fail [`infr_core::tensor::moe_expert_gemm_widths_ok`], so its chunks are held to
/// [`infr_core::tensor::MOE_SMALL_M_CHUNK_MAX_ROWS`], the rows that path was measured at. Gate/up
/// are one GEMM of twice `n_ff_exp` when fused ([`Config::gate_up_experts_fused`], as the runner
/// emits them).
pub fn moe_small_m_chunk_cap(cfg: &Config, arm: crate::seam::MoeExpertArm) -> Option<usize> {
    let mc = cfg.moe.as_ref()?;
    let gate_up_width = if cfg.gate_up_experts_fused() {
        2 * mc.n_ff_exp
    } else {
        mc.n_ff_exp
    };
    (arm == crate::seam::MoeExpertArm::SmallM
        || !infr_core::tensor::moe_expert_gemm_widths_ok(gate_up_width, cfg.n_embd))
    .then_some(infr_core::tensor::MOE_SMALL_M_CHUNK_MAX_ROWS)
}

/// Pin [`moe_small_m_chunk_cap`] of `cfg` on a backend `be` on the current scope's pins: for a
/// Vulkan run of `cfg` whose scope was made without it. A scope serves one model; the cap only ever
/// lowers. Outside any scope it does nothing: the process-wide [`FALLBACK_PINS`] serve the CPU and
/// Metal, which this cap is not for, and every Vulkan entry point runs in a scope of its own.
pub fn pin_model_chunk_cap(cfg: &Config, g: &Gguf, be: &dyn Backend) {
    CURRENT_PINS.with(|c| {
        if let Some(p) = c.borrow().as_ref() {
            pin_moe_chunk_cap(p, cfg, crate::seam::moe_expert_arm(cfg, g, be));
        }
    });
}

/// The small-m expert row cap pinned in the current placement scope, or `None` when this run has
/// none — the value [`pin_model_chunk_cap`] pins, read back by a caller that has to respect it
/// without going through [`ubatch_rows`]: every prefill chunk goes through that reader, but a
/// speculative VERIFY forward is one `Op::MoeFfn` at `m` rows that no chunking bounds, so it asks
/// directly (`seam/runner/verify.rs`).
pub fn moe_chunk_cap() -> Option<usize> {
    use std::sync::atomic::Ordering::Relaxed;
    with_placement_pins(|p| match p.moe_chunk_cap.load(Relaxed) {
        0 => None,
        cap => Some(cap),
    })
}

/// Pin on `pins` the [`moe_small_m_chunk_cap`] of `cfg` on a backend serving its experts from
/// `arm` (a no-op for a model that needs no cap).
fn pin_moe_chunk_cap(pins: &PlacementPins, cfg: &Config, arm: crate::seam::MoeExpertArm) {
    if let Some(cap) = moe_small_m_chunk_cap(cfg, arm) {
        lower_moe_chunk_cap(pins, cap);
    }
}

/// Cap `pins`' prefill chunk at `cap` rows. The cap only ever lowers: pins that already hold one
/// keep the smaller.
fn lower_moe_chunk_cap(pins: &PlacementPins, cap: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    // The closure always returns `Some`, so the update cannot fail.
    let _ = pins.moe_chunk_cap.try_update(Relaxed, Relaxed, |cur| {
        Some(if cur == 0 { cap } else { cur.min(cap) })
    });
}

/// Did the user PIN a prefill chunk height? The PRESENCE half of `INFR_UBATCH` — the dense
/// placement sweeps skip themselves when it is true, because the user's height is authoritative.
/// True even for a value this reader cannot use (`0`, garbage): see [`ubatch_rows`].
pub fn user_pinned_ubatch(ec: &EngineConfig) -> bool {
    ec.device.ubatch_specified
}

/// The SHRINK ladder the dense placement sweeps walk when the default prefill chunk's activation
/// reserve is what tips a model out of residency: 512 → 256 → 128 rows. A shorter chunk shrinks
/// both the activation reserve (whole-chunk scratch scales with rows) and the SWA ring rows
/// (`window + chunk`), and resident-at-512 decodes ~10x faster than streaming at the PCIe ceiling
/// — so trading prefill chunk height for residency is strictly the right call.
///
/// 128 is the floor: below it the per-dispatch launch overhead dominates prefill entirely.
pub const DENSE_UBATCH_LADDER: [usize; 3] = [512, 256, 128];

/// Every prefill chunk height a dense placement decision is allowed to settle on, TALLEST FIRST:
/// the current/default height ([`ubatch_rows`]) followed by the [`DENSE_UBATCH_LADDER`] rungs
/// BELOW it. A user-pinned `INFR_UBATCH` is authoritative — the sweeps skip themselves — so the
/// list is then just that one height.
///
/// **One ladder, two readers.** `vulkan_moe_binder`'s residency / streaming sweeps walk
/// this to pick a height, and `SeamModel::kv_fit_ctx` walks the SAME list to decide how much
/// context fits: a context is accepted when it fits at ANY height placement could settle on.
/// Pricing the fit at one chunk height while placement may pick another would clamp or refuse a
/// context that a shorter chunk would hold. `dense_ubatch_ladder_is_the_only_one` guards the drift.
///
/// Filtering to heights `< ubatch_rows(ec)` matters on an INTEGRATED GPU, whose default chunk is
/// already below 512 ([`default_ubatch_rows`]): an unfiltered ladder would let a "shrink" sweep
/// RAISE the chunk past the watchdog-safe default and trip `VK_ERROR_DEVICE_LOST`.
pub fn ubatch_candidates(ec: &EngineConfig) -> Vec<usize> {
    let now = ubatch_rows(ec);
    let mut cands = vec![now];
    if !user_pinned_ubatch(ec) {
        cands.extend(DENSE_UBATCH_LADDER.into_iter().filter(|&c| c < now));
    }
    cands
}

/// The prefill chunk a backend of `caps`'s class takes when neither `device.ubatch` /
/// `INFR_UBATCH` nor the placement sweep pinned one: `caps.default_ubatch` when the backend
/// supplies a tuned default (e.g. Vulkan's `submit.ubatch_rows`), else 1024 rows — EXCEPT on an
/// integrated GPU, where a chunk that big is a single multi-second command buffer and trips the
/// ~10 s GPU watchdog (`ring gfx_0.0.0 timeout` -> `VK_ERROR_DEVICE_LOST`). See
/// [`infr_core::integrated_ubatch_rows`] for the measurements behind the smaller fallback.
///
/// A DISCRETE device, and the CPU and Metal backends (neither reports `integrated` or
/// `default_ubatch`), take the 1024 branch, so no tuned dGPU shape moves.
/// [`PlacementPins::for_caps`] reads it once per session.
pub(super) fn default_ubatch_rows(caps: &infr_core::backend::Capabilities) -> usize {
    if let Some(rows) = caps.default_ubatch.filter(|&r| r > 0) {
        return rows;
    }
    if caps.integrated {
        infr_core::integrated_ubatch_rows(caps.compute_units)
    } else {
        1024
    }
}

/// Enter a placement scope whose default prefill chunk is the one for `be`, the backend this
/// one-shot actually runs on. The multi-device wrappers need it: a world that mixes a discrete
/// card with an integrated GPU must size every chunk for the integrated one (each wrapper reports
/// its ranks' most conservative class). An explicit `device.ubatch` still wins (see
/// [`ubatch_rows`]); a chunk the enclosing scope already pinned carries over, the
/// chunk lowered to the backend's default when that is smaller. The model `cfg`'s chunk cap
/// ([`moe_small_m_chunk_cap`]) applies, as does one the enclosing scope held.
#[cfg(vulkan_backend)]
pub(super) fn backend_chunk_scope(be: &dyn Backend, cfg: &Config, g: &Gguf) -> PlacementScope {
    use std::sync::atomic::Ordering::Relaxed;
    let pins = PlacementPins::for_model(&be.capabilities(), cfg, moe_expert_arm(cfg, g, be))
        .with_act_arena(be.act_arena())
        .with_score_tile(be.attn_score_tile())
        .with_flash_hd256(be.attn_flash_hd256());
    let rows = pins.default_ubatch;
    with_placement_pins(|cur| {
        let pinned = cur.ubatch.load(Relaxed);
        pins.ubatch
            .store(if pinned == 0 { rows } else { pinned.min(rows) }, Relaxed);
        let cap = cur.moe_chunk_cap.load(Relaxed);
        if cap != 0 {
            lower_moe_chunk_cap(&pins, cap);
        }
    });
    PlacementScope::enter(std::sync::Arc::new(pins))
}

/// Prefill chunk (rows) for a sequence SHARING the GPU with other in-flight sequences
/// (`infr serve --parallel N`, i.e. the runner's `req` carries a `StepGate`).
///
/// A prefill chunk is unpreemptible GPU: the whole chunk holds the baton, so it is exactly how long
/// a newly-admitted request's prefill stalls every in-flight decode. The solo default (1024 rows,
/// [`ubatch_rows`]) is ~100ms+ on a 14B — a visible hitch across 3 other streams. 256 rows bounds
/// that to ~25-30ms (about the cost of ~4 decode steps) at a small prefill-throughput cost, which
/// is the right trade when N clients are streaming. Never applies to a sole request: `infr run`,
/// `bench`, the goldens, and a `-np 1` server all keep the full [`ubatch_rows`] chunk, so prefill
/// throughput there is UNCHANGED. INFR_UBATCH_PARALLEL overrides; it only ever SHRINKS the chunk
/// (the runner takes the `min` with [`ubatch_rows`]).
pub fn ubatch_rows_parallel(ec: &EngineConfig) -> usize {
    ec.device.ubatch_parallel
}

/// The placement decision the VRAM ladder pins for a session and then keeps STABLE for its whole
/// lifetime (set before the first KV allocation, never changed after — warm calls and rebuilt
/// graphs must agree with the buffers they were sized with): `ubatch`, the pinned prefill chunk
/// (rows) when post-load [`reclamp_ctx_to_live_room`] (for resident dense loads on a driver with a
/// live memory budget) or a pre-load placement (streamed, MoE, or resident dense without a live
/// budget) lowers the chunk below `default_ubatch` so the session fits device
/// memory (residency at a 512-row chunk decodes ~10x faster than streaming at the PCIe ceiling —
/// see `vulkan_moe_binder`'s dense tier). Read by [`ubatch_rows`] when INFR_UBATCH is unset, so the
/// prefill loop, the activation reserve, and the SWA ring sizing all agree on the same height. The
/// KV precision is not pinned: it is never lowered on its own, only by `INFR_KV_TYPE_K/V`.
///
/// Beside it, the session's DEFAULT prefill chunk (`default_ubatch`): what
/// [`ubatch_rows`] answers when nothing above pinned one, fixed when the pins are made
/// ([`PlacementPins::for_caps`]) from the class of the backend the session runs on, so that a
/// process with backends of different classes gives each its own chunk.
///
/// The pins live PER SESSION (owned by `DenseVulkanSession`, entered via [`PlacementScope`] around
/// each placement + generate), not process-wide: a multi-model process (`infr multi` hosts N
/// models, each its own session, and the server runs their generations CONCURRENTLY) must not let
/// one model inherit another's chunk height, which may not fit its VRAM. On a driver with a live
/// memory budget, resident dense placement leaves `ubatch` unpinned so the runner's post-load
/// re-clamp ([`reclamp_ctx_to_live_room`]) picks the tallest rung that fits the measured free
/// room; without a live budget, and for streamed and MoE loads that pinned a chunk pre-load
/// against an estimate of the weight bytes, the re-clamp may still LOWER it against the real room.
/// Either way it runs before the first KV allocation, so everything that reads the
/// height — the prefill loop, the activation reserve, the SWA ring sizing — still sees one value
/// for the session's whole life. `0` = unpinned (see [`repin_ubatch_lower`]).
///
/// No `Default` outside tests: every set of pins names the backend it is for, so a Vulkan entry
/// point cannot silently take the discrete chunk on an integrated GPU.
pub struct PlacementPins {
    pub(super) ubatch: std::sync::atomic::AtomicUsize,
    /// The model's prefill chunk cap ([`moe_small_m_chunk_cap`]), `0` for none: [`ubatch_rows`]
    /// answers at most this, whoever set the height, so the prefill loop, the activation reserve,
    /// the SWA ring and every fit estimate see the capped chunk. Set when the scope is made for a
    /// model ([`PlacementPins::for_model`], [`enter_model_scope`]) and only ever lowered.
    pub(super) moe_chunk_cap: std::sync::atomic::AtomicUsize,
    /// The prefill chunk when nothing pinned one ([`default_ubatch_rows`] of the backend these
    /// pins were made for). Never changes after construction.
    pub(super) default_ubatch: usize,
    /// Set by `SeamModel::clamp_default_ctx` when the resident default-context fit refused and
    /// `streamed_preload_fit` admitted a streamed dense window instead. Placement then takes the
    /// dense streaming tier rather than letting `dense_resident_fits` (which deliberately omits
    /// the post-KV reserve to keep resident-admitted sessions from flapping on small room
    /// jitter) override the streamed fit back to resident.
    #[cfg(vulkan_backend)]
    pub(super) dense_stream_fit: std::sync::OnceLock<()>,
    /// Set when the session's available VRAM cannot fit `per_layer_token_embd.weight` on device
    /// (Gemma 3n / E2B), so placement and the runner fall back to host-gathering it
    /// (`gpu_ple = false`).
    pub(super) host_ple: std::sync::OnceLock<()>,
    /// Has this session already reported an activation peak above what it reserved (the runner's
    /// `activation reserve too low` warning)? The condition persists for the session's whole life —
    /// the peak is a high-water mark and the reserve is fixed — so without a latch a server would
    /// repeat the same line on every request for as long as it runs.
    pub(super) act_over_reserve_reported: std::sync::atomic::AtomicBool,
    /// Host memory the session's weight-streaming host tier was sized to take (its arenas'
    /// bytes, `0` with none), set by placement each time it runs for a cold init. The tier's
    /// arenas are zero-filled on first touch, so the live host probe does not see them yet when
    /// the post-load re-clamp prices a spilled cache's system-RAM part against what the host has
    /// free ([`refuse_unhostable_kv`]); this is what it counts for them.
    ///
    /// Counted once there, not twice: a session cold-inits only its first slot (later ones are
    /// forks, `SlotPool::pick` and `ParallelSeam::init_slots`), and a cold init that failed and
    /// is retried runs placement again, which replaces the tier (`init_dense_pager`, dropping the
    /// old arenas) and re-pins this to the new one before any weight is read through it — the
    /// weights a streamed session uploads are resident ones, so nothing touches the tier between
    /// placement and the re-clamp. The fork check after a first generation
    /// ([`refuse_unhostable_forks`]) is different: by then the generation has touched part of the
    /// arenas, which the probe sees and this still counts, so it over-counts the tier there — the
    /// conservative side (traced in code 2026-11-25, not run).
    pub(super) host_tier_bytes: std::sync::atomic::AtomicU64,
    /// The system-RAM part of the KV cache placement checked beside that tier against its own
    /// reading of host memory (`0` when placement priced no spill), set with it. The re-clamp
    /// does not check that part again on its later reading
    /// ([`refuse_unpriced_kv`](super::kv_spill::refuse_unpriced_kv)): the tier was sized to leave
    /// exactly it, so a reading lower by a few MB would refuse a load placement already admitted,
    /// after the weights were uploaded.
    pub(super) kv_spill_priced: std::sync::atomic::AtomicU64,
    /// The session's decode logits row is written to its host buffer directly
    /// (`logits.decode_row = direct`), so it holds no device bytes and the fit prices none
    /// ([`logits_row_bytes`]). `false` where the backend is not a known Vulkan one: priced.
    pub(super) logits_direct: bool,
    /// Whether the backend runs its forward passes through the planned activation arena
    /// ([`Backend::act_arena`]), lowering [`dense_act_reserve_with_kv`] to the planned peak.
    pub(super) act_arena: bool,
    /// Whether [`dense_act_reserve_with_kv`] prices the non-flash score tile
    /// ([`Backend::attn_score_tile`]). `true` where nothing says otherwise.
    pub(super) score_tile: bool,
    /// Whether the backend routes `head_dim == 256` causal non-SWA prefill through
    /// FlashAttention-2 ([`Backend::attn_flash_hd256`]).
    pub(super) flash_hd256: bool,
}

impl PlacementPins {
    /// Fresh pins (nothing pinned) for a session on a backend reporting `caps`: its default prefill
    /// chunk is that backend class's ([`default_ubatch_rows`]).
    pub(crate) fn for_caps(caps: &infr_core::backend::Capabilities) -> Self {
        Self {
            ubatch: Default::default(),
            moe_chunk_cap: Default::default(),
            default_ubatch: default_ubatch_rows(caps),
            #[cfg(vulkan_backend)]
            dense_stream_fit: Default::default(),
            host_ple: Default::default(),
            act_over_reserve_reported: Default::default(),
            host_tier_bytes: Default::default(),
            kv_spill_priced: Default::default(),
            logits_direct: false,
            act_arena: false,
            score_tile: true,
            flash_hd256: false,
        }
    }

    /// These pins for a session on `vk`, whose `logits.decode_row` says whether its decode logits
    /// row takes device bytes ([`logits_row_bytes`]).
    #[cfg(vulkan_backend)]
    pub(crate) fn with_decode_logits_of(mut self, vk: &infr_vulkan::VulkanBackend) -> Self {
        self.logits_direct = infr_vulkan::decode_logits_direct(vk);
        self
    }

    /// Set whether the session's backend executes through the planned activation arena
    /// ([`Backend::act_arena`]).
    #[cfg(any(test, vulkan_backend))]
    pub(crate) fn with_act_arena(mut self, active: bool) -> Self {
        self.act_arena = active;
        self
    }

    /// Set whether the session's backend can use the room of the non-flash score tile
    /// ([`Backend::attn_score_tile`]).
    #[cfg(any(test, vulkan_backend))]
    pub(crate) fn with_score_tile(mut self, priced: bool) -> Self {
        self.score_tile = priced;
        self
    }

    /// Set whether the session's backend routes `head_dim == 256` causal non-SWA prefill through
    /// FlashAttention-2 ([`Backend::attn_flash_hd256`]).
    #[cfg(any(test, vulkan_backend))]
    pub(crate) fn with_flash_hd256(mut self, active: bool) -> Self {
        self.flash_hd256 = active;
        self
    }

    /// [`for_caps`](Self::for_caps) for a Vulkan session of the model `cfg` on a backend serving its
    /// experts from `arm` ([`crate::seam::moe_expert_arm`]): its prefill chunk is capped as that
    /// model needs ([`moe_small_m_chunk_cap`]).
    #[cfg(any(test, vulkan_backend))]
    pub(crate) fn for_model(
        caps: &infr_core::backend::Capabilities,
        cfg: &Config,
        arm: crate::seam::MoeExpertArm,
    ) -> Self {
        let pins = Self::for_caps(caps);
        pin_moe_chunk_cap(&pins, cfg, arm);
        pins
    }

    /// Session pins for a Vulkan session of `cfg` (loaded from `g`) on `vk`, wiring the decode
    /// logits mode, planned activation arena, score-tile support, hd256 flash prefill, and model
    /// chunk cap.
    #[cfg(vulkan_backend)]
    pub(crate) fn for_vulkan_session(
        vk: &infr_vulkan::VulkanBackend,
        cfg: &Config,
        g: &Gguf,
    ) -> Self {
        Self::for_model(&vk.capabilities(), cfg, moe_expert_arm(cfg, g, vk))
            .with_decode_logits_of(vk)
            .with_act_arena(vk.act_arena())
            .with_score_tile(vk.attn_score_tile())
            .with_flash_hd256(vk.attn_flash_hd256())
    }

    /// Whether `SeamModel::clamp_default_ctx` admitted this session via `streamed_preload_fit`.
    #[cfg(vulkan_backend)]
    pub(crate) fn is_dense_stream_fit(&self) -> bool {
        self.dense_stream_fit.get().is_some()
    }
}

/// Tests' pins: those of a backend reporting default capabilities, which is the class the CPU
/// backend reports (discrete, so the 1024-row chunk). A test that runs a GPU backend makes its
/// pins with [`PlacementPins::for_caps`] or [`enter_backend_scope`] instead; the runner's check
/// ([`debug_assert_pins_for`]) fails one that does not on an integrated GPU.
#[cfg(test)]
impl Default for PlacementPins {
    fn default() -> Self {
        Self::for_caps(&infr_core::backend::Capabilities::default())
    }
}

thread_local! {
    /// The session whose placement pins the current thread's `ubatch_rows` reads and
    /// writes resolve against — set by [`PlacementScope`] for the duration of a placement + runner
    /// call. `None` outside any scope (the one-shot `generate_dense_*`, CPU/Metal, tests), which
    /// falls back to [`FALLBACK_PINS`].
    static CURRENT_PINS: std::cell::RefCell<Option<std::sync::Arc<PlacementPins>>> =
        const { std::cell::RefCell::new(None) };
}

/// Process-wide fallback pins for callers with no active [`PlacementScope`] (the CPU and Metal
/// paths, tests). Made for default capabilities, the class the CPU and Metal backends report, so
/// their default chunk is what it always was. A Vulkan backend does not run on these: each Vulkan
/// entry point enters a scope made for its backend ([`enter_backend_scope`], the sessions' own
/// pins), which the placement and runner checks ([`debug_assert_scope_for`],
/// [`debug_assert_pins_for`]) hold it to.
static FALLBACK_PINS: std::sync::OnceLock<std::sync::Arc<PlacementPins>> =
    std::sync::OnceLock::new();

/// Run `f` against the current thread's session pins (or the process fallback when no session scope
/// is active). The single reader/writer funnel for both placement pins.
fn with_placement_pins<R>(f: impl FnOnce(&PlacementPins) -> R) -> R {
    CURRENT_PINS.with(|c| match c.borrow().as_ref() {
        Some(p) => f(p),
        None => f(FALLBACK_PINS.get_or_init(|| {
            std::sync::Arc::new(PlacementPins::for_caps(
                &infr_core::backend::Capabilities::default(),
            ))
        })),
    })
}

/// Whether this thread is inside a [`PlacementScope`].
#[cfg(any(test, vulkan_backend))]
fn in_placement_scope() -> bool {
    CURRENT_PINS.with(|c| c.borrow().is_some())
}

/// Debug check that the pins the current thread reads its default prefill chunk from were made for
/// a backend of `be`'s class: the scope's, or the fallback's when `be` is of the CPU's class. A
/// Vulkan entry point that forgot its scope runs an integrated GPU at the discrete chunk, which can
/// trip the GPU watchdog; this turns that into a failure in debug builds. Asks `be` for its
/// capabilities only in debug builds, so a release build pays nothing.
pub fn debug_assert_pins_for(be: &dyn Backend) {
    if cfg!(debug_assertions) {
        let (have, want) = (
            with_placement_pins(|p| p.default_ubatch),
            default_ubatch_rows(&be.capabilities()),
        );
        assert_eq!(
            have,
            want,
            "the placement pins in force were made for another backend class than `{}`'s: enter \
             a scope made for it (`seam::enter_backend_scope`, or a session's own pins)",
            be.name()
        );
        debug_assert_eq!(
            with_placement_pins(|p| p.act_arena),
            be.act_arena(),
            "the placement pins in force disagree with `{}` on `act_arena`: enter a scope \
             made for it (`seam::enter_backend_scope`, or a session's own pins)",
            be.name()
        );
        debug_assert_eq!(
            with_placement_pins(|p| p.score_tile),
            be.attn_score_tile(),
            "the placement pins in force disagree with `{}` on `attn_score_tile`: enter a scope \
             made for it (`seam::enter_backend_scope`, or a session's own pins)",
            be.name()
        );
        debug_assert_eq!(
            with_placement_pins(|p| p.flash_hd256),
            be.attn_flash_hd256(),
            "the placement pins in force disagree with `{}` on `attn_flash_hd256`: enter a scope \
             made for it (`seam::enter_backend_scope`, or a session's own pins)",
            be.name()
        );
    }
}

/// [`debug_assert_pins_for`], and that a [`PlacementScope`] is active at all: the check for the
/// Vulkan-only paths (placement, a session's generation), which never run on the fallback pins.
#[cfg(vulkan_backend)]
pub fn debug_assert_scope_for(be: &dyn Backend) {
    debug_assert!(
        in_placement_scope(),
        "a `{}` placement or session call ran outside any placement scope",
        be.name()
    );
    debug_assert_pins_for(be);
}

/// The placement scope a one-shot entry point on `be` runs in: the caller's when one is active (a
/// session's, or a test that pinned a chunk), checked to be for `be`'s class, else a fresh one
/// made for `be` ([`PlacementPins::for_caps`]), held for the whole call so every runner step and
/// the placement before it read the same pins.
#[cfg(any(test, vulkan_backend))]
pub fn enter_backend_scope(be: &dyn Backend) -> Option<PlacementScope> {
    if in_placement_scope() {
        debug_assert_pins_for(be);
        None
    } else {
        Some(PlacementScope::enter(std::sync::Arc::new(
            PlacementPins::for_caps(&be.capabilities())
                .with_act_arena(be.act_arena())
                .with_score_tile(be.attn_score_tile())
                .with_flash_hd256(be.attn_flash_hd256()),
        )))
    }
}

/// [`enter_backend_scope`] for a Vulkan run of the model `cfg` (loaded from `g`): the scope in
/// force (the caller's, or a fresh one for `be`) gets that model's prefill chunk cap
/// ([`moe_small_m_chunk_cap`]) before anything reads a chunk height. A scope serves one model; the
/// cap only ever lowers it.
#[cfg(any(test, vulkan_backend))]
pub fn enter_model_scope(be: &dyn Backend, cfg: &Config, g: &Gguf) -> Option<PlacementScope> {
    let scope = enter_backend_scope(be);
    pin_model_chunk_cap(cfg, g, be);
    scope
}

/// RAII guard binding `pins` as the current thread's placement scope. Every seam entry that runs a
/// placement decision or a runner step for a session (`DenseVulkanSession::generate*`, the
/// default-ctx clamp) enters one around its work so the free-function readers
/// ([`ubatch_rows`]) resolve against THAT session's pins. Restores the previous
/// scope on drop (scopes may nest — the clamp runs inside session construction).
pub struct PlacementScope {
    prev: Option<std::sync::Arc<PlacementPins>>,
}

impl PlacementScope {
    #[cfg(any(test, vulkan_backend))]
    pub(crate) fn enter(pins: std::sync::Arc<PlacementPins>) -> Self {
        let prev = CURRENT_PINS.with(|c| c.borrow_mut().replace(pins));
        Self { prev }
    }
}

impl Drop for PlacementScope {
    fn drop(&mut self) {
        CURRENT_PINS.with(|c| *c.borrow_mut() = self.prev.take());
    }
}

/// Pin the placement prefill chunk (rows) for the current session scope, if nothing pinned one
/// yet — the placement sweeps' spelling, which keeps the first decision (a racing second sweep
/// must not move a height an earlier one already priced buffers against). A sweep that must be
/// able to LOWER a height another decision pinned uses [`repin_ubatch_lower`] instead.
#[cfg(any(test, vulkan_backend))]
pub(super) fn pin_ubatch(rows: usize) {
    with_placement_pins(|p| {
        let _ = p.ubatch.compare_exchange(
            0,
            rows,
            std::sync::atomic::Ordering::Relaxed,
            std::sync::atomic::Ordering::Relaxed,
        );
    });
}

/// LOWER the pinned prefill chunk, overriding whatever an earlier sweep pinned — used by the
/// runner's post-load re-clamp (which also makes the initial chunk pick for resident dense loads
/// on a driver with a live memory budget, whose pre-load residency check leaves the chunk
/// unpinned) and by the dense streaming sweep. A
/// shorter chunk shrinks both the activation reserve and the SWA ring, so it buys context or
/// streaming slots; by the post-load re-clamp the real weight bytes and free room are known.
/// Refuses to RAISE a height (that could outgrow buffers a pre-load decision already sized, and
/// on an integrated GPU it is the watchdog bound).
pub(super) fn repin_ubatch_lower(rows: usize) {
    with_placement_pins(|p| {
        let cur = p.ubatch.load(std::sync::atomic::Ordering::Relaxed);
        if cur == 0 || rows < cur {
            p.ubatch.store(rows, std::sync::atomic::Ordering::Relaxed);
        }
    });
}

/// Claim the one-shot "activation reserve too low" report for the current session scope: `true`
/// exactly once, for the first caller that finds the peak above the reserve.
pub fn claim_act_over_reserve_report() -> bool {
    with_placement_pins(|p| {
        !p.act_over_reserve_reported
            .swap(true, std::sync::atomic::Ordering::Relaxed)
    })
}

/// Record the host memory the current session's weight-streaming host tier takes and the spilled
/// KV cache placement priced beside it (see [`PlacementPins`]'s `host_tier_bytes` and
/// `kv_spill_priced`).
#[cfg(vulkan_backend)]
pub(super) fn pin_host_tier(tier_bytes: u64, kv_spill_priced: u64) {
    with_placement_pins(|p| {
        p.host_tier_bytes
            .store(tier_bytes, std::sync::atomic::Ordering::Relaxed);
        p.kv_spill_priced
            .store(kv_spill_priced, std::sync::atomic::Ordering::Relaxed);
    });
}

/// The system-RAM part of the KV cache placement priced beside the host tier for the current
/// session (`0` before any placement, or with no priced spill).
pub fn kv_spill_priced() -> u64 {
    with_placement_pins(|p| p.kv_spill_priced.load(std::sync::atomic::Ordering::Relaxed))
}

/// The host memory the current session's weight-streaming host tier takes, as placement recorded
/// it (`0` before any placement, or with no tier).
pub fn host_tier_bytes() -> u64 {
    with_placement_pins(|p| p.host_tier_bytes.load(std::sync::atomic::Ordering::Relaxed))
}

/// Whether `SeamModel::clamp_default_ctx` admitted this session through `streamed_preload_fit`.
#[cfg(vulkan_backend)]
pub fn dense_stream_fit_pinned() -> bool {
    with_placement_pins(PlacementPins::is_dense_stream_fit)
}

/// Pin the current session scope to the dense streaming tier (called when `clamp_default_ctx`
/// fell through from a refused resident fit to `streamed_preload_fit`). Idempotent (`OnceLock`).
#[cfg(vulkan_backend)]
pub fn pin_dense_stream_fit() {
    with_placement_pins(|p| {
        let _ = p.dense_stream_fit.set(());
    });
}

/// Whether the current session scope fell back to host-gathering `per_layer_token_embd.weight`
/// because the table did not fit VRAM alongside the session.
pub fn host_ple_pinned() -> bool {
    with_placement_pins(|p| p.host_ple.get().is_some())
}

/// Pin the current session scope to host-gathered `per_layer_token_embd.weight` (`gpu_ple = false`).
/// Idempotent (`OnceLock`). Must only be called inside an active session `PlacementScope` so the
/// process-wide fallback pins are never mutated.
#[cfg(vulkan_backend)]
pub fn pin_host_ple() {
    debug_assert!(
        in_placement_scope(),
        "pin_host_ple must only be called inside a session PlacementScope"
    );
    with_placement_pins(|p| {
        let _ = p.host_ple.set(());
    });
}
