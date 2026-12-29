//! What a dense load holds, what it streams, and whether it fits.

use super::*;

// ── one budget, two families of callers ───────────────────────────────────────────────────────
//
// The context-fit math ([`kv_fit_ctx_for`], via `SeamModel::kv_fit_ctx`) and the placement
// sweeps (`vulkan_moe_binder`'s residency / streaming / MoE-expert budgets) are two
// readers of ONE question: what still fits this device? Every helper below takes the raw
// [`infr_vulkan::VramInfo`] snapshot and derives its ceiling from [`VramInfo::alloc_room`] —
// the allocator's own limit — so neither family can plan bytes `check_vram_budget` will refuse.
// `budgets_agree_with_the_allocator_ceiling` and `fit_math_and_placement_pick_the_same_rung`
// guard the drift.

/// Will the KV cache a placement/fit decision is pricing actually RING (SWA rows capped at
/// `window + chunk`)? The config/env gate AND f16/q8 on BOTH sides — the same pair of conditions
/// the runner applies. A low-bit side keeps full-context caches, so pricing it as a ring would
/// hand out a context the allocation cannot honor.
pub fn placement_ring(cfg: &Config, ec: &EngineConfig, k_fmt: DType, v_fmt: DType) -> bool {
    kv_ring_wanted(cfg, ec)
        && matches!(k_fmt, DType::F16 | DType::Q8_0)
        && matches!(kv_v_fmt(cfg, k_fmt, v_fmt), DType::F16 | DType::Q8_0)
}

/// Bytes a FULLY-RESIDENT dense session needs at one EXPLICIT prefill chunk height and KV format
/// pair: weights + the exact KV allocation ([`kv_bytes_estimate_fmt`]) + the activation reserve
/// ([`dense_act_reserve_at`]). The arithmetic both the fit math and the placement sweep compare
/// against the ceiling, in one place so the two cannot price a session differently.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is an independent term of the memory budget"
)]
pub fn dense_resident_need(
    cfg: &Config,
    weights: u64,
    want_ctx: usize,
    ring: bool,
    ubatch: usize,
    align: KvAlign,
    k_fmt: DType,
    v_fmt: DType,
) -> u64 {
    weights
        .saturating_add(kv_bytes_estimate_fmt(
            cfg, want_ctx, ring, ubatch, align, k_fmt, v_fmt,
        ))
        .saturating_add(dense_act_reserve_at(cfg, want_ctx, ubatch))
}

/// Does a fully-resident dense session at this chunk height fit the ALLOCATOR's ceiling?
///
/// `vram.alloc_room()`, NOT `vram.available`: the VRAM guard reserves a headroom below the free
/// figure (`memory.guard_headroom_mib`, the snapshot's `guard_headroom`) and refuses anything that
/// reaches into it, so a residency decision taken against the raw figure can declare a model
/// resident while planning bytes the allocator will never hand out — and then fail on an
/// activation alloc mid-prefill.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is an independent term of the memory budget"
)]
pub fn dense_placement_fits(
    cfg: &Config,
    ec: &EngineConfig,
    weights: u64,
    vram: &infr_vulkan::VramInfo,
    want_ctx: usize,
    ubatch: usize,
    align: KvAlign,
    k_fmt: DType,
    v_fmt: DType,
) -> bool {
    let ring = placement_ring(cfg, ec, k_fmt, v_fmt);
    // A RESIDENT session prefills chunk-major unless the user forced the other order, so the
    // whole-prompt residual stream is priced only for the forced case. `Some(true)` is the sole
    // value that reaches here as layer-major: unset means "on iff streaming", and a session that
    // fits does not stream.
    dense_resident_need(cfg, weights, want_ctx, ring, ubatch, align, k_fmt, v_fmt)
        .saturating_add(forced_layer_major_bytes(cfg, ec, want_ctx, ubatch))
        <= vram.alloc_room()
}

/// Dense placement's residency check at one chunk height: [`dense_placement_fits`] at the KV pair
/// the runner will allocate ([`kv_fit_fmts`]). An explicit side is priced as the user set it, so a
/// pinned f32 pair cannot be placed
/// against an f16-sized cache, nor a pinned q8_0 pair refused a tier it fits.
pub fn dense_resident_fits(
    cfg: &Config,
    ec: &EngineConfig,
    weights: u64,
    vram: &infr_vulkan::VramInfo,
    want_ctx: usize,
    ubatch: usize,
    align: KvAlign,
) -> bool {
    let (k, v) = kv_fit_fmts(cfg, ec);
    dense_placement_fits(cfg, ec, weights, vram, want_ctx, ubatch, align, k, v)
}

/// The TALLEST [`ubatch_candidates`] rung at which this dense session fits resident, or `None` when
/// none of them does (the caller streams). Used by the pre-load placement check (on a driver with a
/// live memory budget, the final chunk height for a resident dense session is chosen by the
/// post-load re-clamp; without one, placement pins the rung here) — and the same walk
/// [`kv_fit_ctx_for`] makes when it decides a context fits.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is an independent term of the memory budget"
)]
pub fn dense_resident_rung(
    cfg: &Config,
    ec: &EngineConfig,
    weights: u64,
    vram: &infr_vulkan::VramInfo,
    want_ctx: usize,
    align: KvAlign,
    k_fmt: DType,
    v_fmt: DType,
) -> Option<usize> {
    ubatch_candidates(ec)
        .into_iter()
        .find(|&ub| dense_placement_fits(cfg, ec, weights, vram, want_ctx, ub, align, k_fmt, v_fmt))
}

/// Streaming budget: what is left of the allocator's ceiling for the dense weight-streaming arenas
/// once the always-resident weights, the upload staging past the reserve
/// ([`staging_past_reserve`]), the post-load re-clamp's reserve (`vram.post_kv_reserve`,
/// `memory.post_kv_reserve_mib`), the
/// KV cache and the activation reserve are paid for, the layer-major prefill's residual stream is
/// held back, and the pre-load weight/driver overhead allowance
/// ([`net_of_preload_weight_overhead`]) is netted out of the remaining arena grant. Same
/// ceiling and the same terms as the streamed fit ([`dense_stream_fit_ctx`] beside
/// [`dense_stream_load_held`]'s weights) — every byte this over-states is a slot the arena
/// allocates and the guard then refuses, and every byte it under-states is context the fit admits
/// and the post-load re-clamp then cuts.
///
/// `resident_weights` is the resident half at the ARENA FLOOR plus its pre-load overhead
/// ([`with_preload_weight_overhead`] of [`weight_arena_floor`]), not its raw footprint: the arena
/// pads each upload unit to its alignment and its block minimum, and first-fit tails plus driver
/// overhead sit past that floor.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is an independent term of the memory budget"
)]
pub fn dense_stream_budget_at(
    cfg: &Config,
    ec: &EngineConfig,
    resident_weights: u64,
    staging: u64,
    vram: &infr_vulkan::VramInfo,
    want_ctx: usize,
    ubatch: usize,
    align: KvAlign,
    k_fmt: DType,
    v_fmt: DType,
) -> u64 {
    let ring = placement_ring(cfg, ec, k_fmt, v_fmt);
    let lm = stream_layer_major_bytes(cfg, ec, want_ctx, ubatch);
    let raw = vram
        .alloc_room()
        .saturating_sub(dense_resident_need(
            cfg,
            resident_weights,
            want_ctx,
            ring,
            ubatch,
            align,
            k_fmt,
            v_fmt,
        ))
        .saturating_sub(lm)
        .saturating_sub(staging)
        .saturating_sub(vram.post_kv_reserve);
    net_of_preload_weight_overhead(raw, vram.weight_overhead_bp)
}

/// What a streamed session's layer-major prefill holds beside the arenas. A streamed session
/// prefills LAYER-MAJOR by default, which holds every chunk's residual stream at once — those
/// bytes come out of the same VRAM the arenas want, and they are allocated later, so the arena has
/// to leave room for them (see `layer_major_act_bytes`).
pub fn stream_layer_major_bytes(
    cfg: &Config,
    ec: &EngineConfig,
    want_ctx: usize,
    ubatch: usize,
) -> u64 {
    if ec.paging.layer_major == Some(false) {
        0
    } else {
        layer_major_act_bytes(cfg, want_ctx, ubatch)
    }
}

/// The EXACT largest context a session whose dense weights STREAM fits: the bytes the fit holds
/// back (`held_weights`: what [`dense_stream_load_held`] prices as weights, plus the upload staging
/// past the reserve ([`staging_past_reserve`]) and the snapshot's `post_kv_reserve`), the
/// layer-major prefill's residual stream ([`stream_layer_major_bytes`] — a streamed session
/// prefills layer-major unless `paging.layer_major = false`, and those buffers are allocated AFTER
/// the arenas out of the same VRAM), the KV cache ([`kv_bytes_estimate_fmt`]) and the per-chunk
/// activation reserve ([`dense_act_reserve_at`]) must all fit [`VramInfo::alloc_room`].
///
/// The twin of [`kv_fit_ctx_for`] for a streamed dense load, on the same terms placement's
/// streaming budget ([`dense_stream_budget_at`]) holds back. A context is accepted when it fits at
/// ANY rung of the prefill-chunk ladder placement sweeps — the same walk that budget and the
/// post-load re-clamp make — and every term is monotone in the context, so the boundary is exact.
/// The rung it was admitted at is [`dense_stream_fit_rung`]'s answer, and placement pins it so the
/// streaming budget prices the same chunk the fit did.
/// Returns the RAW fit (which may be below [`MIN_SESSION_CTX`] or `0`, the refuse rung's signal);
/// `None` for a pure recurrent-state arch.
pub fn dense_stream_fit_ctx(
    cfg: &Config,
    ec: &EngineConfig,
    held_weights: u64,
    vram: &infr_vulkan::VramInfo,
    align: KvAlign,
    k_fmt: DType,
    v_fmt: DType,
) -> Option<usize> {
    if (0..cfg.n_layer).all(|l| kv_row_elems(cfg, l) == (0, 0)) {
        return None;
    }
    let room = vram.alloc_room().saturating_sub(held_weights);
    let cands = ubatch_candidates(ec);
    let fits = |ctx: usize| -> bool {
        cands
            .iter()
            .any(|&ubatch| dense_stream_fits_at(cfg, ec, room, ctx, ubatch, align, k_fmt, v_fmt))
    };
    Some(largest_fitting_ctx(fits))
}

/// Does a streamed dense load that holds `held` serve `ctx` at prefill chunk `ubatch`? The terms
/// the fit ([`dense_stream_fit_ctx`]) and placement's streaming budget ([`dense_stream_budget_at`])
/// both price: the KV cache, the chunk's activation reserve and the layer-major prefill's residual
/// stream, against the allocator's ceiling net of `held`.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is an independent term of the memory budget"
)]
fn dense_stream_fits_at(
    cfg: &Config,
    ec: &EngineConfig,
    room: u64,
    ctx: usize,
    ubatch: usize,
    align: KvAlign,
    k_fmt: DType,
    v_fmt: DType,
) -> bool {
    let ring = placement_ring(cfg, ec, k_fmt, v_fmt);
    let kv = kv_bytes_estimate_fmt(cfg, ctx, ring, ubatch, align, k_fmt, v_fmt);
    let act = dense_act_reserve_at(cfg, ctx, ubatch)
        .saturating_add(stream_layer_major_bytes(cfg, ec, ctx, ubatch));
    kv.saturating_add(act) <= room
}

/// The TALLEST [`ubatch_candidates`] rung at which a streamed dense load holding `held_weights`
/// serves `ctx` — the rung [`dense_stream_fit_ctx`] admitted it at. [`pin_streamed_fit_rung`]
/// pins it for the window the session serves: this one when the fit IS the served window, and the
/// taller one `want` admits when the fit holds a larger window whole. `None` when `ctx` fits at no
/// rung (the refused fit of `0`).
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is an independent term of the memory budget"
)]
pub fn dense_stream_fit_rung(
    cfg: &Config,
    ec: &EngineConfig,
    held_weights: u64,
    ctx: usize,
    vram: &infr_vulkan::VramInfo,
    align: KvAlign,
    k_fmt: DType,
    v_fmt: DType,
) -> Option<usize> {
    let room = vram.alloc_room().saturating_sub(held_weights);
    ubatch_candidates(ec)
        .into_iter()
        .find(|&ubatch| dense_stream_fits_at(cfg, ec, room, ctx, ubatch, align, k_fmt, v_fmt))
}

/// Pin the prefill chunk a streamed fit's session runs: the rung [`dense_stream_fit_rung`] answers
/// for the window the session SERVES, `fit.min(want)` — [`post_load_ctx`] serves `want` when the
/// fit holds it whole, so a fit above `want` must pin the taller rung `want` admits, not the
/// shorter one the raw fit would (which can land on the 128-row floor and pin away the streaming
/// sweep's own choice, costing prefill throughput). A shorter window is always admissible where the
/// fit is — the fit terms are monotone in the context — so `want`'s rung is the fit's rung or
/// taller.
///
/// Nothing is pinned when the fit cannot serve at all: the boundary is `post_load_ctx`'s own
/// `want.min(MIN_SESSION_CTX)`, so a model whose trained window is itself below the minimum still
/// pins the rung it serves. The spill rung repins to its own chunk at placement.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is an independent term of the memory budget"
)]
pub fn pin_streamed_fit_rung(
    cfg: &Config,
    ec: &EngineConfig,
    held_weights: u64,
    fit: usize,
    want: usize,
    vram: &infr_vulkan::VramInfo,
    align: KvAlign,
    k_fmt: DType,
    v_fmt: DType,
) -> Option<usize> {
    if fit < want.min(MIN_SESSION_CTX) {
        return None;
    }
    let rung = dense_stream_fit_rung(
        cfg,
        ec,
        held_weights,
        fit.min(want),
        vram,
        align,
        k_fmt,
        v_fmt,
    )?;
    pin_ubatch(rung);
    Some(rung)
}

/// [`dense_stream_budget_at`] for a session whose KV cache spills whole (`kv.overflow`): the
/// cache takes none of the room, which holds the part of the weight upload's staging the reserve
/// does not cover (`staging`, [`staging_past_reserve`]) and the streamed session's spill reserve
/// ([`kv_spill_reserve`]) instead, with [`net_of_preload_weight_overhead`] netted out of the arena
/// grant so what the arenas leave is the reserve and the cache's buffers land in system RAM
/// ([`kv_spill_split`] of a room at the reserve).
pub fn dense_stream_spill_budget_at(
    cfg: &Config,
    ec: &EngineConfig,
    resident_weights: u64,
    staging: u64,
    vram: &infr_vulkan::VramInfo,
    want_ctx: usize,
    ubatch: usize,
) -> u64 {
    let raw = vram
        .alloc_room()
        .saturating_sub(resident_weights)
        .saturating_sub(staging)
        .saturating_sub(kv_spill_reserve(
            cfg,
            ec,
            want_ctx,
            ubatch,
            true,
            vram.post_kv_reserve,
        ));
    net_of_preload_weight_overhead(raw, vram.weight_overhead_bp)
}

/// One streamable dense weight group: the tensors the runner uploads as ONE block (a fused qkv or
/// gate_up concat included — the shared `fuse_*_decision` helpers keep this enumeration and the
/// runner's upload order from drifting), their shared dtype, and the mmap bytes the arena prices
/// them with.
pub struct DenseStreamGroup {
    /// Component tensor names in upload order. `comps[0]` is the name `bind_weight` receives for
    /// the group, and the plan's key.
    pub(crate) comps: Vec<String>,
    pub(crate) dtype: DType,
    /// Raw bytes of the group's tensors, as they sit in the file.
    pub(crate) raw: usize,
}

/// The streamable dense weight groups of a model whose per-layer projections stream, in LAYER
/// ORDER — the cyclic-sweep schedule key. A group whose tensors are missing (DeltaNet layers,
/// gemma4 V-less layers), whose tensors disagree on dtype, or whose dtype has no arena-addressed
/// dispatch ([`infr_vulkan::linear::dense_stream_supported`]) stays resident and is not listed;
/// so does the q/k pair of a NEOX-permuted model (`cfg.permute_qk_neox`), whose upload bytes are
/// load-time rewrites of the mmap (v still uploads raw and streams). `combined_gu` is the device's
/// fused-gate_up capability (`Capabilities::combined_gu`), which decides the ffn grouping; the
/// fused qkv decision also reads `ec`.
pub fn dense_stream_groups(
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    combined_gu: bool,
) -> Vec<DenseStreamGroup> {
    let fuse_gu = runner::fuse_gu_decision(combined_gu, g, cfg);
    let fuse_qkv = runner::fuse_qkv_decision(combined_gu, g, cfg, ec);
    // Candidate groups in LAYER ORDER. Key = names[0] (what `bind_weight` receives for the group).
    let mut groups: Vec<Vec<String>> = Vec::new();
    for l in 0..cfg.n_layer {
        let p = |s: &str| format!("blk.{l}.{s}");
        if !cfg.permute_qk_neox {
            if fuse_qkv {
                groups.push(vec![
                    p("attn_q.weight"),
                    p("attn_k.weight"),
                    p("attn_v.weight"),
                ]);
            } else {
                groups.push(vec![p("attn_q.weight")]);
                groups.push(vec![p("attn_k.weight")]);
                groups.push(vec![p("attn_v.weight")]);
            }
        } else if !fuse_qkv {
            // Permuted q/k stay resident (their upload bytes are load-time rewrites of the
            // mmap); v uploads raw and can still stream.
            groups.push(vec![p("attn_v.weight")]);
        }
        groups.push(vec![p("attn_output.weight")]);
        if fuse_gu {
            groups.push(vec![p("ffn_gate.weight"), p("ffn_up.weight")]);
        } else {
            groups.push(vec![p("ffn_gate.weight")]);
            groups.push(vec![p("ffn_up.weight")]);
        }
        groups.push(vec![p("ffn_down.weight")]);
    }
    let tinfo = |n: &str| g.tensors().iter().find(|t| t.name == n);
    // Eligible groups with their (dtype, raw bytes, numel) — a group whose tensors are missing
    // or whose dtype has no arena-addressed dispatch simply stays resident.
    groups
        .into_iter()
        .filter_map(|comps| {
            let infos: Vec<_> = comps.iter().map(|n| tinfo(n)).collect::<Option<_>>()?;
            let dtype = infos[0].dtype;
            if !infos.iter().all(|t| t.dtype == dtype)
                || !infr_vulkan::linear::dense_stream_supported(dtype)
            {
                return None;
            }
            let raw: usize = infos.iter().map(|t| t.nbytes).sum();
            Some(DenseStreamGroup { comps, dtype, raw })
        })
        .collect()
}

/// The dense streaming pools `groups` split into, in first-seen order: one per distinct
/// `(dtype, slot stride)` pair, with the number of blocks it holds. The stride
/// ([`infr_vulkan::linear::dense_stream_slot_stride`]) pads a group's raw bytes to a whole number
/// of quant blocks AND to the dtype's slot alignment (u32 words for the native kernels, the
/// resident arena's placement for the float ones), so every slot base is block-aligned (the
/// kernels' element-offset weight addressing needs `slot_byte_base` on whole blocks) and the arena
/// reads as `array<u32>`.
pub fn dense_stream_pools(groups: &[DenseStreamGroup]) -> Vec<(DType, usize, usize)> {
    let mut pools: Vec<(DType, usize, usize)> = Vec::new(); // (dt, stride, n_blocks)
    for grp in groups {
        let stride = infr_vulkan::linear::dense_stream_slot_stride(grp.dtype, grp.raw);
        match pools.iter_mut().find(|p| p.0 == grp.dtype && p.1 == stride) {
            Some(p) => p.2 += 1,
            None => pools.push((grp.dtype, stride, 1)),
        }
    }
    pools
}

/// Every group's `(pool, block_id)`: its slot in `pools` (as [`dense_stream_pools`] assigned over
/// the same `groups`) and its id within that pool, assigned in layer order per pool.
pub fn dense_stream_plan(
    groups: &[DenseStreamGroup],
    pools: &[(DType, usize, usize)],
) -> Vec<(usize, u32)> {
    let mut next: Vec<u32> = vec![0; pools.len()];
    groups
        .iter()
        .map(|grp| {
            let stride = infr_vulkan::linear::dense_stream_slot_stride(grp.dtype, grp.raw);
            let pool = pools
                .iter()
                .position(|&(d, s, _)| d == grp.dtype && s == stride)
                .expect("dense_stream_pools assigned a pool to every group");
            let block_id = next[pool];
            next[pool] += 1;
            (pool, block_id)
        })
        .collect()
}

/// The fewest slots a dense pool runs in: two when it has that many blocks, so the next block's
/// upload overlaps the previous block's dispatch instead of serializing on one slot, and one
/// otherwise. The floor `DensePoolSpec::n_slots` is clamped to.
pub(super) fn dense_stream_floor_slots(n_blocks: usize) -> usize {
    2.min(n_blocks).max(1)
}

/// The least arena a set of dense pools can run in: every pool at its
/// [`dense_stream_floor_slots`], in bytes.
pub fn dense_stream_floor(pools: &[(DType, usize, usize)]) -> u64 {
    pools
        .iter()
        .map(|&(_, stride, nb)| (dense_stream_floor_slots(nb) * stride) as u64)
        .sum()
}

/// Slot counts for each dense streaming pool within `budget`: reserves every pool's
/// [`dense_stream_floor_slots`] first, then splits the excess above [`dense_stream_floor`]
/// proportionally across the remaining headroom `(nb - floor) * stride`. The dense twin of
/// [`moe_pool_slots`]: guarantees `sum(slots[i] * stride[i]) <= budget` whenever
/// `budget >= dense_stream_floor(pools)`, even across heterogeneous pool strides.
pub fn dense_stream_pool_slots(pools: &[(DType, usize, usize)], budget: u64) -> Vec<usize> {
    let floors: Vec<usize> = pools
        .iter()
        .map(|&(_, _, nb)| dense_stream_floor_slots(nb))
        .collect();
    let floor_bytes: u64 = pools
        .iter()
        .zip(&floors)
        .map(|(&(_, stride, _), &floor)| stride as u64 * floor as u64)
        .sum();
    let headroom: u64 = pools
        .iter()
        .zip(&floors)
        .map(|(&(_, stride, nb), &floor)| stride as u64 * nb.saturating_sub(floor) as u64)
        .sum();
    let excess = budget.saturating_sub(floor_bytes);
    pools
        .iter()
        .zip(&floors)
        .map(|(&(_, stride, nb), &floor)| {
            if headroom == 0 {
                return floor;
            }
            let extra_bytes = (excess as u128 * stride as u128 * nb.saturating_sub(floor) as u128
                / headroom as u128) as u64;
            (floor + (extra_bytes / stride as u64) as usize).min(nb)
        })
        .collect()
}

/// The largest slot stride among a set of dense pools — what `DensePagerSession::new` floors each
/// of its ring's two halves at, so the ring a fit and the placement budget price must be
/// `max(ring_bytes, 2 * max_slot)` ([`pager_ring_bytes`]). The dense analogue of
/// [`moe_max_slot`](super::moe_fit::moe_max_slot); 0 with no pools.
pub fn dense_stream_max_slot(pools: &[(DType, usize, usize)]) -> u64 {
    pools
        .iter()
        .map(|&(_, stride, _)| stride as u64)
        .max()
        .unwrap_or(0)
}

/// The units a fully resident weight load uploads, in bytes: each tensor at the bytes the runner
/// uploads it as ([`crate::weights::tensor_resident_bytes`]), except that a layer's q/k/v
/// projections, and its gate/up projections, are one unit each wherever the runner uploads them
/// concatenated ([`runner::fuse_qkv_decision`], [`runner::fuse_gu_decision`]). Quantized MLA
/// `attn_k_b`/`attn_v_b` weights are priced at their widened `f32` size here; use
/// [`weight_upload_units_for`] when a backend is available so native `Q8_0` MLA routes price
/// their un-widened `Q8_0` size. Not covered: the small 1-D/conv tensors the runner widens to
/// f32 by name count at their file size, and the small ones-vectors some architectures upload
/// count not at all.
#[cfg(test)]
pub fn weight_upload_units(
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    combined_gu: bool,
    exl3: infr_core::Exl3Weights,
) -> Vec<u64> {
    weight_upload_units_of(g, cfg, ec, combined_gu, exl3, |_| true)
}

/// Whether `name` is a per-layer embedding tensor that stays on the host (never uploaded to
/// VRAM): `qwen4exp` (`qwen4_ple`) and `deepseek41` / `hy_v4_flash` (`dsv41_engram`) always gather
/// `per_layer_token_embd.weight` lazily on the host (and `qwen4exp` reads `.scale` on the host),
/// while Gemma 3n / Gemma 4 E2B (`has_per_layer_tok_embd`) leaves `per_layer_token_embd.weight`
/// on the host whenever [`runner::gpu_ple_active`] is `false`.
fn is_host_gathered_ple(
    name: &str,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    embed_gather: bool,
) -> bool {
    match name {
        "per_layer_token_embd.weight" => {
            (cfg.qwen4_ple.is_some() || cfg.dsv41_engram.is_some() || cfg.has_per_layer_tok_embd())
                && !runner::gpu_ple_active(cfg, ec, g, embed_gather)
        }
        "per_layer_token_embd.scale" => cfg.qwen4_ple.is_some(),
        _ => false,
    }
}

/// [`weight_upload_units`] of the tensors whose names `keep` accepts: the units a load that
/// uploads only those makes, such as the weights a streamed session keeps resident. Excludes
/// host-gathered per-layer embedding tables (`is_host_gathered_ple`).
#[cfg(test)]
pub fn weight_upload_units_of(
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    combined_gu: bool,
    exl3: infr_core::Exl3Weights,
    keep: impl Fn(&str) -> bool,
) -> Vec<u64> {
    weight_upload_units_for(
        g,
        cfg,
        ec,
        combined_gu,
        exl3,
        true,
        |_, _, _, _| false,
        keep,
    )
}

/// [`weight_upload_units_of`] with explicit `embed_gather` capability and `accepts_native_q8`
/// telling whether the target backend reads a layer's `Q8_0` MLA `attn_k_b`/`attn_v_b` natively
/// rather than widening them to `f32`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the backend capability and filter inputs of the resident/stream fit callers"
)]
pub fn weight_upload_units_for(
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    combined_gu: bool,
    exl3: infr_core::Exl3Weights,
    embed_gather: bool,
    accepts_native_q8: impl Fn(u32, u32, u32, u32) -> bool,
    keep: impl Fn(&str) -> bool,
) -> Vec<u64> {
    let fuse_qkv = runner::fuse_qkv_decision(combined_gu, g, cfg, ec);
    // The runner uploads native EXL3 linears unfused (each has its own rotation signs).
    let native = exl3 == infr_core::Exl3Weights::Native && !g.exl3_weights().is_empty();
    let fuse_gu = runner::fuse_gu_decision(combined_gu, g, cfg) && !native;
    let shexp_wgu = runner::shexp_wgu_decision(combined_gu, g, cfg) && !native;
    upload_units_of_tensors(
        g.tensors(),
        fuse_qkv,
        fuse_gu,
        shexp_wgu,
        exl3,
        accepts_native_q8,
        |name| keep(name) && !is_host_gathered_ple(name, g, cfg, ec, embed_gather),
    )
}

/// [`weight_upload_units_for`] over `tensors`, given the fusion decisions: the pricing itself,
/// with no model behind it.
pub(super) fn upload_units_of_tensors(
    tensors: &[infr_core::TensorInfo],
    fuse_qkv: bool,
    fuse_gu: bool,
    shexp_wgu: bool,
    exl3: infr_core::Exl3Weights,
    accepts_native_q8: impl Fn(u32, u32, u32, u32) -> bool,
    keep: impl Fn(&str) -> bool,
) -> Vec<u64> {
    // The fused unit a tensor belongs to, keyed by its layer and which concatenation it joins.
    let fused_unit = |name: &str| -> Option<(usize, u8)> {
        let (layer, tensor) = name.strip_prefix("blk.")?.split_once('.')?;
        let layer = layer.parse().ok()?;
        match tensor {
            "attn_q.weight" | "attn_k.weight" | "attn_v.weight" if fuse_qkv => Some((layer, 0)),
            "ffn_gate.weight" | "ffn_up.weight" if fuse_gu => Some((layer, 1)),
            "ffn_gate_shexp.weight" | "ffn_up_shexp.weight" if shexp_wgu => Some((layer, 2)),
            _ => None,
        }
    };
    let mut units = Vec::new();
    let mut fused: std::collections::BTreeMap<(usize, u8), u64> = Default::default();
    for t in tensors.iter().filter(|t| keep(&t.name)) {
        let widened = crate::weights::mla_weight_widened_f32(t, tensors, &accepts_native_q8);
        let uploads = crate::weights::upload_units_with(t, exl3, widened);
        match fused_unit(&t.name) {
            Some(key) => *fused.entry(key).or_default() += uploads.iter().sum::<u64>(),
            None => units.extend(uploads),
        }
    }
    units.extend(fused.into_values());
    // The native path's one `W_hat` scratch is a device allocation of the session beside the
    // weights.
    let scratch =
        crate::weights::exl3_scratch_bytes(tensors.iter().filter(|t| keep(&t.name)), exl3);
    if scratch > 0 {
        units.push(scratch);
    }
    units
}

/// The least device memory the resident-BDA arena can commit for upload units of `units` bytes,
/// by the placement rule [`infr_vulkan::WeightLoadCost`] documents: every unit rounded up to the
/// arena's alignment, a unit of at least a block taking a block of exactly its size, and the rest
/// sharing blocks, of which there are never fewer than their rounded total fills. A LOWER bound
/// on what the arena commits for the units it is given, whatever order they arrive in: first-fit
/// can strand a block's tail and open more blocks, never fewer. The units themselves
/// ([`weight_upload_units`]) can include `token_embd` when the GPU embedding gather is off on an
/// untied model, which over-counts it, the safe direction for a fit. Host-gathered per-layer
/// embedding tables (`qwen4_ple`, `dsv41_engram`, and gemma-4 E2B when its on-device gather is
/// off) are excluded by [`weight_upload_units_of`].
pub fn weight_arena_floor(units: &[u64], cost: infr_vulkan::WeightLoadCost) -> u64 {
    let (mut whole, mut shared) = (0u64, 0u64);
    for &unit in units {
        let rounded = unit.max(1).next_multiple_of(cost.align);
        if rounded >= cost.block_min {
            whole += rounded;
        } else {
            shared += rounded;
        }
    }
    whole + shared.div_ceil(cost.block_min) * cost.block_min
}

/// Denominator of `memory.weight_overhead_bp`, the pre-load weight/driver overhead allowance: it is
/// in parts per ten thousand, so a share below one percent is exact.
pub const PRELOAD_WEIGHT_OVERHEAD_DENOM: u64 = 10_000;

/// The allowance the load of `bytes` of weight or pager-arena allocations is priced with
/// beyond them, for both BDA first-fit arena tails past [`weight_arena_floor`] and the Vulkan
/// driver's own memory during weight/arena allocation (`docs/kernel-tuning.md` has what was
/// measured): `overhead_bp` parts per ten thousand of
/// `bytes`, rounded up. `overhead_bp` is the backend's `memory.weight_overhead_bp`
/// (`VramInfo::weight_overhead_bp`, `VulkanBackend::weight_overhead_bp`). Scaling proportionally
/// keeps small models and models with ample headroom 100% resident while preventing near-ceiling
/// loads from over-committing resident weights and forcing [`reclamp_ctx_to_live_room`] to clamp
/// context below what paging could have served.
pub fn preload_weight_overhead(bytes: u64, overhead_bp: u32) -> u64 {
    // `overhead_bp` is at most the denominator, so the quotient is at most `bytes`.
    (bytes as u128 * overhead_bp as u128).div_ceil(PRELOAD_WEIGHT_OVERHEAD_DENOM as u128) as u64
}

/// `bytes` plus its [`preload_weight_overhead`]: the pre-load VRAM cost of committing `bytes` of
/// weight or pager-arena allocations. Exact inverse of [`net_of_preload_weight_overhead`] at the
/// same `overhead_bp`: `net_of_preload_weight_overhead(with_preload_weight_overhead(x)) == x` and
/// `net_of_preload_weight_overhead(b) >= x` iff `b >= with_preload_weight_overhead(x)` at the
/// exact byte for every `x, b`.
pub fn with_preload_weight_overhead(bytes: u64, overhead_bp: u32) -> u64 {
    bytes.saturating_add(preload_weight_overhead(bytes, overhead_bp))
}

/// The largest allocation `x` whose [`with_preload_weight_overhead`] fits in `budget` bytes: the
/// exact inverse of [`with_preload_weight_overhead`] for sizing a pager or streaming arena grant
/// without letting its driver overhead eat into the room reserved for KV and activations.
pub fn net_of_preload_weight_overhead(budget: u64, overhead_bp: u32) -> u64 {
    ((budget as u128 * PRELOAD_WEIGHT_OVERHEAD_DENOM as u128)
        / (PRELOAD_WEIGHT_OVERHEAD_DENOM as u128 + overhead_bp as u128)) as u64
}

/// What a dense model's resident weight load takes from the device's room besides the KV cache and
/// what is allocated after it, priced before the load: `(weights, staging)`, the weights as the
/// resident arena commits them at the least ([`weight_arena_floor`]) plus the pre-load
/// arena-tail and driver-memory allowance ([`with_preload_weight_overhead`]), and the part of the
/// upload staging ring the post-load reserve does not already cover ([`staging_past_reserve`]:
/// the ring is freed before the re-clamp reads the room). The weights half of what the fit before
/// the load (`SeamModel::preload_held`) and the spill rung of dense placement hold back.
pub fn resident_load_held(
    vk: &infr_vulkan::VulkanBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
) -> (u64, u64) {
    let cost = vk.weight_load_cost();
    let caps = vk.capabilities();
    let units = weight_upload_units_for(
        g,
        cfg,
        ec,
        caps.combined_gu,
        caps.exl3,
        caps.embed_gather,
        |nh, kv_lora, qk_nope, v_hd| vk.mla_native_q8_weights(nh, kv_lora, qk_nope, v_hd),
        |_| true,
    );
    (
        with_preload_weight_overhead(weight_arena_floor(&units, cost), vk.weight_overhead_bp()),
        staging_past_reserve(cost.staging, vk.vram().post_kv_reserve),
    )
}

/// The resident half of a streamed dense load and its upload staging: every tensor no streamable
/// group covers ([`dense_stream_groups`]) as the arena commits them at the least
/// ([`weight_arena_floor`]) plus the pre-load arena-tail and driver-memory allowance
/// ([`with_preload_weight_overhead`]), and the part of the staging ring the uploads copy through
/// ([`infr_vulkan::VulkanBackend::weight_load_cost`]) that the post-load reserve does not cover
/// ([`staging_past_reserve`]). Shared by the streamed fit
/// ([`dense_stream_load_held`]) and placement's streaming budget, so the two hold back one set of
/// bytes — the same alignment [`moe_resident_load_held`] gives the paged fit and the pager budget.
pub(super) fn dense_stream_resident_held(
    vk: &infr_vulkan::VulkanBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    groups: &[DenseStreamGroup],
) -> (u64, u64) {
    let streamed: std::collections::HashSet<&str> = groups
        .iter()
        .flat_map(|grp| grp.comps.iter().map(String::as_str))
        .collect();
    let cost = vk.weight_load_cost();
    let caps = vk.capabilities();
    let units = weight_upload_units_for(
        g,
        cfg,
        ec,
        caps.combined_gu,
        caps.exl3,
        caps.embed_gather,
        |nh, kv_lora, qk_nope, v_hd| vk.mla_native_q8_weights(nh, kv_lora, qk_nope, v_hd),
        |name| !streamed.contains(name),
    );
    (
        with_preload_weight_overhead(weight_arena_floor(&units, cost), vk.weight_overhead_bp()),
        staging_past_reserve(cost.staging, vk.vram().post_kv_reserve),
    )
}

/// [`resident_load_held`] for a model whose per-layer dense weights stream instead of staying
/// resident: the weights that DO stay in device memory (every tensor no streamable group covers,
/// at the arena floor plus pre-load overhead, plus the streaming arenas' slot floor
/// [`dense_stream_floor`] and their counted VRAM upload ring [`pager_ring_vram_over`] at the price
/// the guard charges for it, with pre-load overhead, widened to the largest slot as
/// `DensePagerSession::new` sizes it) and the upload staging past the reserve
/// ([`staging_past_reserve`]).
/// `None` when the model has no streamable group. The fit that uses this prices the streamed
/// layers through their arena, which is what placement does when the resident footprint does not
/// fit — so a default context too large for it is still servable. The twin of
/// [`paged_load_held`].
pub fn dense_stream_load_held(
    vk: &infr_vulkan::VulkanBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
) -> Option<(u64, u64)> {
    let groups = dense_stream_groups(g, cfg, ec, vk.capabilities().combined_gu);
    if groups.is_empty() {
        return None;
    }
    let pools = dense_stream_pools(&groups);
    let floor = dense_stream_floor(&pools);
    let (resident, staging) = dense_stream_resident_held(vk, g, cfg, ec, &groups);
    let stream_min = floor.saturating_add(pager_ring_vram_over(
        floor,
        ec.paging.ring,
        dense_stream_max_slot(&pools),
        vk.staging_vram_cap(),
        vk.staging_ring_doubled(),
    ));
    Some((
        resident.saturating_add(with_preload_weight_overhead(
            stream_min,
            vk.weight_overhead_bp(),
        )),
        staging,
    ))
}
