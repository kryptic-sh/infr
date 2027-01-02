//! The dense placement: resident, spilled or streamed, and the streaming session.

use super::*;
use crate::seam::stream_fit::DenseStreamGroup;

/// A streamed group's `(pool, block id, component names)`, by the name the binder is handed.
pub(super) type DensePlan = std::collections::HashMap<String, (usize, u32, Vec<String>)>;

/// Where a dense model's weights and cache landed. Empty for a resident model.
#[derive(Default)]
pub(super) struct DensePlacement {
    pub(super) plan: DensePlan,
    /// The tier BELOW VRAM, one entry per dense pool (empty = none: every miss reads the mmap).
    pub(super) host: Vec<Option<std::sync::Arc<infr_core::hostpager::HostPager>>>,
    /// The KV cache's system-RAM part priced beside the dense host tier (`0` with none).
    pub(super) kv_spill_host: u64,
}

/// What the streaming budget and the pager install price with, read once for both.
pub struct DenseStreamParams {
    pub vram: infr_vulkan::VramInfo,
    pub kv_k: DType,
    pub kv_v: DType,
    /// The model's whole weight footprint.
    pub total: u64,
    pub stream_floor: u64,
    pub max_slot: u64,
    pub staging_vram_cap: u64,
    pub staging_ring_doubled: bool,
    pub resident_weights: u64,
    pub staging: u64,
    pub spill_armed: bool,
}

/// Decide where a dense model's weights and cache go, and install the streaming session where
/// they do not all stay resident.
pub(super) fn place_dense(cx: &Place<'_>) -> AResult<DensePlacement> {
    let Place {
        vk,
        g,
        cfg,
        ec,
        want_ctx,
        ..
    } = *cx;
    if vk.system_placement() {
        tracing::info!(
            "dense placement: layer streaming and host tier disabled under \
             memory.placement=system (weights are already in GPU-accessible system memory)"
        );
        return Ok(DensePlacement::default());
    }
    let caps = vk.capabilities();
    let groups = dense_stream_groups(g, cfg, ec, caps.combined_gu);
    let dev = DenseFitDevice::from_vk(vk);
    if should_fallback_host_ple_for_placement(
        g.tensors(),
        !g.exl3_weights().is_empty(),
        cfg,
        ec,
        &dev,
        &groups,
        want_ctx,
    ) {
        pin_host_ple();
        log_host_ple_fallback(g.tensors(), &dev.vram);
    }
    let total: u64 = weight_upload_units_for(
        g,
        cfg,
        ec,
        caps.combined_gu,
        caps.exl3,
        caps.embed_gather,
        |nh, kv_lora, qk_nope, v_hd| vk.mla_native_q8_weights(nh, kv_lora, qk_nope, v_hd),
        |_| true,
    )
    .into_iter()
    .sum();
    let vram = dev.vram;
    // Per-layer rows ring at window+ubatch rows (see `kv_rows_at`) — what lets a mostly-SWA
    // model (gemma-4-31B: 50/60 layers SWA) price its KV small enough to take the try-resident
    // tier at real contexts instead of streaming.
    let (kv_k, kv_v) = kv_fit_fmts(cfg, ec);
    let (resident, spill_armed) = dense_residency(cx, &vram, total, kv_k, kv_v);
    // Pools keyed by (dtype, stride); blocks assigned ids in layer order per pool.
    let pools = dense_stream_pools(&groups);
    let plan = dense_stream_plan(&groups, &pools);
    // The pools' slot floor (`DensePoolSpec`s below): the least arena streaming can run in.
    let stream_floor = dense_stream_floor(&pools);
    // The largest slot the pager's ring must hold (`DensePagerSession::new` floors each half
    // at it), so every ring priced here is `max(ring_bytes, 2 * max_slot)` — the same ring
    // `dense_stream_load_held` prices for the fit, not the configured fraction alone.
    let max_slot = dense_stream_max_slot(&pools);
    let staging_vram_cap = vk.staging_vram_cap();
    // The price the guard charges for each counted staging byte here, read once: the sweep
    // below prices a ring per candidate chunk.
    let staging_ring_doubled = vk.staging_ring_doubled();
    // The weights that stay resident beside the streamed ones and the upload staging past the
    // reserve, priced exactly as the streamed fit prices them (`dense_stream_resident_held`) —
    // as the arena places them (`weight_arena_price`), not the bare footprint, which first-fit's
    // block rounding leaves short. Shared so a budget and the fit hold back one set of bytes;
    // the bare footprint was short by the arena's block rounding (Qwen3-1.7B, RX 7900 XTX:
    // about 52 MB).
    let (resident_weights, staging) = dense_stream_resident_held(vk, g, cfg, ec, &groups);
    let s = DenseStreamParams {
        vram,
        kv_k,
        kv_v,
        total,
        stream_floor,
        max_slot,
        staging_vram_cap,
        staging_ring_doubled,
        resident_weights,
        staging,
        spill_armed,
    };
    let (budget, stream_spills) = dense_stream_budget(cx, &s, &groups, resident);
    match (budget, groups.is_empty()) {
        (Some(budget), false) => {
            install_dense_pager(cx, &s, &groups, &pools, &plan, budget, stream_spills)
        }
        _ => Ok(DensePlacement::default()),
    }
}

/// Whether the dense weights stay resident, and whether the KV cache may spill to system RAM.
/// On a driver with a live memory budget (`vram.live`), leaves the prefill chunk unpinned when
/// the weights stay resident so the post-load re-clamp ([`reclamp_ctx_to_live_room`]) chooses it
/// against the measured free room once the weights are uploaded; without a live budget, keeps the
/// pre-load pin because post-load `alloc_room` still reports the whole heap.
fn dense_residency(
    cx: &Place<'_>,
    vram: &infr_vulkan::VramInfo,
    total: u64,
    kv_k: DType,
    kv_v: DType,
) -> (bool, bool) {
    let Place {
        vk,
        g,
        cfg,
        ec,
        want_ctx,
        align,
    } = *cx;
    decide_dense_residency(
        cfg,
        ec,
        vram,
        total,
        want_ctx,
        align,
        kv_k,
        kv_v,
        infr_core::backend::DeviceMemory::kv_spill_armed(vk),
        || resident_load_held(vk, g, cfg, ec),
    )
}

/// Pure pre-load residency decision behind [`dense_residency`].
///
/// Decides whether the dense weights stay resident (rather than streaming) and whether
/// `kv.overflow` is armed. When `vram.live` is true (`VK_EXT_memory_budget` present), does NOT
/// pin the prefill chunk or emit a spill warning when the weights stay resident: on drivers whose
/// pre-load `VK_EXT_memory_budget` is capped below the post-load room (such as Mesa ANV on i915
/// without `CAP_PERFMON`, which caps initial `heapBudget` at 90% of heap size and raises it once
/// weights upload), pinning a shorter chunk here traps the session at that chunk even when the
/// measured post-load room fits the full chunk and whole cache in VRAM. Every resident dense
/// session runs [`reclamp_ctx_to_live_room`] right after the weight upload and before any KV
/// buffer or graph reads `ubatch_rows`, so that measured pass picks the tallest fitting chunk
/// (including for pure recurrent-state models, against their activation reserve) or lowers to
/// [`spill_ubatch`] and warns at `WARN` on a real spill.
///
/// When `!vram.live`, `VramInfo::alloc_room` does not subtract this backend's allocations after
/// the weights upload (it keeps reporting the whole heap so the allocation guard can compare its
/// own `device_used` tally against it), so the post-load pass cannot see the loaded weights and
/// would leave the chunk at 1024 rows; keep the pre-load pin and warning in that case.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is an independent term of the pre-load residency decision"
)]
pub fn decide_dense_residency(
    cfg: &Config,
    ec: &EngineConfig,
    vram: &infr_vulkan::VramInfo,
    total: u64,
    want_ctx: usize,
    align: KvAlign,
    kv_k: DType,
    kv_v: DType,
    device_spill_armed: bool,
    resident_held: impl FnOnce() -> (u64, u64),
) -> (bool, bool) {
    let cache_override = ec.paging.cache;
    // Does weights + KV + the honest activation reserve fit at this (chunk, fmt)? Through the
    // SHARED predicate, so this decision and `kv_fit_ctx_for`'s price the same session against
    // the same ceiling — the ALLOCATOR's (`VramInfo::alloc_room`), not the raw free figure.
    // Against `vram.available` this could declare a model resident while planning 256 MiB the
    // VRAM guard will refuse, and the two ladders picked different rungs (gemma-3-12b @131072:
    // the fit math validated the context at 256 rows while this went resident at 512).
    let fits = |ubatch: usize| dense_resident_fits(cfg, ec, total, vram, want_ctx, ubatch, align);
    // If `clamp_default_ctx` already rejected the resident fit and admitted this window via
    // `streamed_preload_fit`, keep that streamed decision instead of letting
    // `dense_resident_fits` (which omits the post-KV reserve) override it back to
    // resident.
    let forced_stream = dense_stream_fit_pinned();
    // Try-resident-first: a dense model goes FULLY RESIDENT (the exact pre-streaming fast path)
    // whenever weights + this session's KV + an HONEST dense activation estimate fit the
    // allocatable VRAM; only a genuine miss streams. If residency is chosen but a later
    // activation alloc still misses (fragmentation, another process grabbing VRAM), the
    // alloc-time VRAM guard fails that request cleanly — INFR_CACHE=<size> is the escape hatch
    // that forces streaming. Every check here prices the cache formats the runner will
    // allocate: the user's own, else f16 (the precision is never lowered on its own).
    //
    // Residency sweep: when the FULL-chunk reserve is what tips a big model into streaming,
    // check whether a smaller prefill chunk fits — a smaller chunk shrinks BOTH the activation
    // reserve (whole-chunk logits/gate_up scratch scale with rows) and the SWA ring rows
    // (window + chunk). Resident-with-a-512-row-chunk decodes ~10x faster than streaming at
    // the PCIe ceiling (gemma-4-31B @ d4096: 27.6 vs 2.9 t/s), so trading prefill chunk
    // height for residency is strictly the right call. An explicit INFR_UBATCH disables the
    // sweep (the user's height is authoritative). On a live budget (`vram.live`), do not pin
    // `cand` yet: post-load `reclamp_ctx_to_live_room` will pick the tallest rung that fits the
    // measured room. Without a live budget, pin `cand` here because post-load `alloc_room` still
    // reports the whole heap without subtracting the uploaded weights. Runs BEFORE the spill rung
    // below: a shorter prefill chunk costs only some prefill throughput, while a spilled cache
    // costs PCIe reads at depth — prefer the cheaper concession.
    let mut resident = !forced_stream && fits(ubatch_rows(ec));
    // `dense_resident_rung` walks the shared ladder — the SAME walk `kv_fit_ctx_for` makes
    // to decide a context fits, so the rung it lands on here is the rung that math priced.
    // Its first entry is the height `resident` above already priced and rejected.
    if !resident
        && !forced_stream
        && !user_pinned_ubatch(ec)
        && cache_override.is_none()
        && let Some(cand) = dense_resident_rung(cfg, ec, total, vram, want_ctx, align, kv_k, kv_v)
    {
        if !vram.live {
            pin_ubatch(cand);
            // Re-read through the pin (a racing earlier set wins — use whatever stuck).
            if fits(ubatch_rows(ec)) {
                tracing::warn!(
                    "dense placement: resident with a {}-row prefill chunk (the default \
                     1024-row chunk's activation reserve wouldn't fit); set INFR_UBATCH \
                     to override",
                    ubatch_rows(ec).min(want_ctx),
                );
                resident = true;
            }
        } else {
            tracing::debug!(
                pre_load_chunk = cand.min(want_ctx),
                "dense placement: keeping weights resident (pre-load estimate fits at a {}-row \
                 prefill chunk); deferring chunk height to the post-load measured fit",
                cand.min(want_ctx),
            );
            resident = true;
        }
    }
    // ── spill rung (`kv.overflow`): the session's cache format does not fit beside the weights at
    // any chunk height, but the weights fit without it, with the spill reserve (`kv_spill_reserve`:
    // the activation reserve, the driver's later allocations, the user's margin) left free at the
    // spilled session's chunk (`spill_ubatch`). Keep them resident and let the post-load measured
    // fit decide both the chunk height and whether any of the cache actually spills to system RAM
    // (`reclamp_ctx_to_live_room`): reading spilled rows costs PCIe in proportion to the depth
    // reached, where streaming re-reads every streamed weight each token. The weights are priced
    // at the least the arena commits for them plus the pre-load tail/driver allowance and the
    // upload staging past the reserve (`resident_load_held`), as the fit before the load prices
    // them; because the real tails and driver memory vary by model and driver, a session this
    // keeps resident can still be refused by the re-clamp's measured check. Only reachable with a
    // live budget (`infr_vulkan::kv_spill_armed` requires `vram.live`).
    let spill_armed = device_spill_armed && vram.live && cache_override.is_none();
    if !resident && !forced_stream && spill_armed {
        let (held, staging) = resident_held();
        let room = vram
            .alloc_room()
            .saturating_sub(held.saturating_add(staging));
        let ubatch = spill_ubatch(ec);
        let reserve = kv_spill_reserve(cfg, ec, want_ctx, ubatch, false, vram.post_kv_reserve);
        if room >= reserve {
            tracing::debug!(
                requested_ctx = want_ctx,
                pre_load_room_bytes = room,
                spill_reserve_bytes = reserve,
                spill_ubatch = ubatch,
                "dense placement: keeping weights resident (pre-load estimate leaves room for \
                 the spill reserve at a {ubatch}-row chunk); deferring chunk height and any KV \
                 spill to the post-load measured fit",
            );
            resident = true;
        }
    }
    (resident, spill_armed)
}

/// The streaming arenas' byte budget, `None` where the weights stay resident without a
/// `paging.cache` override, and whether it is the one a wholly spilled cache leaves. Lowers the
/// pinned prefill chunk where that holds more blocks.
fn dense_stream_budget(
    cx: &Place<'_>,
    s: &DenseStreamParams,
    groups: &[DenseStreamGroup],
    resident: bool,
) -> (Option<u64>, bool) {
    let Place {
        cfg,
        ec,
        want_ctx,
        align,
        ..
    } = *cx;
    decide_dense_stream_budget(cfg, ec, want_ctx, align, s, groups, resident)
}

/// Pure streaming budget decision behind [`dense_stream_budget`].
pub fn decide_dense_stream_budget(
    cfg: &Config,
    ec: &EngineConfig,
    want_ctx: usize,
    align: KvAlign,
    s: &DenseStreamParams,
    groups: &[DenseStreamGroup],
    resident: bool,
) -> (Option<u64>, bool) {
    let DenseStreamParams {
        vram,
        kv_k,
        kv_v,
        stream_floor,
        max_slot,
        staging_vram_cap,
        staging_ring_doubled,
        resident_weights,
        staging,
        spill_armed,
        ..
    } = *s;
    let cache_override = ec.paging.cache;
    // Whether a streaming budget holds the floor once its own VRAM upload ring (0 when the
    // ring exceeds a discrete GPU's BAR and falls back to uncounted host RAM) is out of it, at
    // the price the guard charges for it — the bytes `dense_stream_load_held` holds back.
    let holds_floor = |b: u64| {
        b.saturating_sub(pager_ring_vram_bytes(
            b,
            ec.paging.ring,
            max_slot,
            staging_vram_cap,
            staging_ring_doubled,
        )) >= stream_floor
    };
    // Set when the streaming budget below is the one a wholly spilled cache leaves.
    let mut stream_spills = false;
    let budget = match cache_override {
        Some(spec) => Some(paging_cache_budget(spec, &vram)),
        None if resident => None,
        None => {
            // Streaming is inevitable. Edge-aware chunk sweep — the STREAMING twin of the
            // residency sweep above: a smaller prefill chunk shrinks the activation reserve
            // and the SWA ring rows, and every byte freed is a byte of streaming budget →
            // more resident slots, fewer PCIe refetches per weight sweep. But a taller
            // chunk prefills faster (fewer whole-model weight sweeps per prompt), so don't
            // shrink past the point of gain: pick the TALLEST chunk whose budget already
            // holds EVERY streamable block resident (extra budget past that buys nothing);
            // if no chunk reaches that, take the floor — 128 rows, the maximum-budget
            // choice. An explicit INFR_UBATCH is authoritative and skips the sweep; the
            // INFR_CACHE tier above is untouched (its budget is the caller's, not derived
            // from the reserve). Pinned via `PlacementPins`, so the prefill loop, the
            // runner's ring sizing, and this budget all agree.
            // The same terms as the streamed fit (`dense_stream_fit_ctx` beside
            // `dense_stream_load_held`), on the same ceiling (`VramInfo::alloc_room`): the
            // resident half as the arena places it, the upload staging past the reserve, the
            // re-clamp's reserve, the KV cache, the activation reserve and the layer-major
            // residual stream. Every byte this over-states is an arena slot the allocator then
            // refuses, and every byte it under-states is context the fit admits and the
            // re-clamp then cuts.
            let budget_at = |ub: usize| {
                let (k, v) = (kv_k, kv_v);
                dense_stream_budget_at(
                    cfg,
                    ec,
                    resident_weights,
                    staging,
                    &vram,
                    want_ctx,
                    ub,
                    align,
                    k,
                    v,
                )
            };
            if !user_pinned_ubatch(ec) && !groups.is_empty() {
                let need: u64 = groups
                    .iter()
                    .map(|grp| {
                        infr_vulkan::linear::dense_stream_slot_stride(grp.dtype, grp.raw) as u64
                    })
                    .sum();
                // "Covers": the budget minus its own VRAM upload-ring charge holds every block.
                let covers = |b: u64| {
                    b.saturating_sub(pager_ring_vram_bytes(
                        b,
                        ec.paging.ring,
                        max_slot,
                        staging_vram_cap,
                        staging_ring_doubled,
                    )) >= need
                };
                let ub_now = ubatch_rows(ec);
                let cands = ubatch_candidates(ec);
                let pick = cands
                    .iter()
                    .copied()
                    .find(|&c| covers(budget_at(c)))
                    .unwrap_or_else(|| *cands.last().expect("cands is never empty"));
                if pick != ub_now {
                    // LOWER, not pin: a default-context fit may have pinned the rung it
                    // admitted the window at (`streamed_preload_fit`), and when the grant here
                    // covers the pools only at a shorter chunk this sweep must still take it —
                    // `pin_ubatch` would keep the taller rung and price an arena the grant
                    // cannot hold.
                    repin_ubatch_lower(pick);
                }
            }
            let budget = budget_at(ubatch_rows(ec));
            // `kv.overflow`: when the cache leaves the arenas less than their floor, stream
            // with the whole cache in system RAM instead — the spill comes after the stream.
            let spilled = spill_armed.then(|| {
                dense_stream_spill_budget_at(
                    cfg,
                    ec,
                    resident_weights,
                    staging,
                    &vram,
                    want_ctx,
                    spill_ubatch(ec),
                )
            });
            if let Some(spilled) = spilled.filter(|&b| !holds_floor(budget) && holds_floor(b)) {
                repin_ubatch_lower(spill_ubatch(ec));
                tracing::warn!(
                    requested_ctx = want_ctx,
                    "dense placement: weights streamed, KV cache spilled — the weights do not \
                     fit resident and the cache leaves the streaming arenas less than their \
                     floor, so the whole cache is placed in system RAM. Decode reads it \
                     over PCIe, which is slower; INFR_KV_OVERFLOW=0 turns the spill off"
                );
                stream_spills = true;
                Some(spilled)
            } else {
                Some(budget)
            }
        }
    };
    (budget, stream_spills)
}

/// Build the dense streaming session in `budget` bytes, host tiers included, and refuse a
/// context it cannot hold.
fn install_dense_pager(
    cx: &Place<'_>,
    s: &DenseStreamParams,
    groups: &[DenseStreamGroup],
    pools: &[(DType, usize, usize)],
    plan: &[(usize, u32)],
    mut budget: u64,
    stream_spills: bool,
) -> AResult<DensePlacement> {
    let Place {
        vk,
        g,
        cfg,
        ec,
        want_ctx,
        align,
    } = *cx;
    let DenseStreamParams {
        max_slot,
        staging_vram_cap,
        staging_ring_doubled,
        ..
    } = *s;
    let cache_override = ec.paging.cache;
    let mut dense_plan = DensePlan::new();
    // Subtract the pinned upload ring from the VRAM arena budget only when it fits a
    // counted heap ([`staging_ring_vram_charge`]): on a non-ReBAR discrete GPU whose BAR
    // is smaller than the ring, the pool falls back to uncounted host RAM. Widened
    // to `max(ring_bytes, 2 * max_slot)` exactly as `DensePagerSession::new` allocates it
    // and as `dense_stream_load_held` prices it for the fit, at the price the guard charges
    // for it.
    let ring_bytes = pager_ring_bytes(budget, ec.paging.ring, max_slot);
    let ring_vram = staging_ring_vram_charge(ring_bytes, staging_vram_cap, staging_ring_doubled);
    let grant = budget;
    budget = budget.saturating_sub(ring_vram);
    // The tier below VRAM, sized before the pools so a `Host` source can name it. Pool
    // order is preserved, so pool `i`'s host tier is `dense_host[i]`.
    let classes: Vec<(usize, usize)> = pools.iter().map(|&(_, s, nb)| (s, nb)).collect();
    // The whole cache goes to system RAM when the streaming budget is the one a wholly
    // spilled cache leaves. It is priced before the host tier, which sizes itself from
    // what the spill leaves of the same reading of host memory, and refused here, before
    // a weight is uploaded, when the two do not fit together.
    let spill = stream_spills.then(|| {
        let (k_fmt, v_fmt) = kv_fit_fmts(cfg, ec);
        let ring = placement_ring(cfg, ec, k_fmt, v_fmt);
        let split = kv_spill_split(
            cfg,
            want_ctx,
            ring,
            ubatch_rows(ec),
            align,
            k_fmt,
            v_fmt,
            1,
            0,
            0,
            kv_spill_cap(ec),
        );
        StreamedSpill {
            ctx: want_ctx,
            split,
            k_fmt,
            v_fmt,
        }
    });
    let priced = price_host_tier(
        ec,
        infr_core::hostmem::available_bytes(),
        vk.capabilities().unified_memory,
        vk.system_placement(),
        &classes,
        spill,
    )?;
    let kv_spill_host = priced.kv_spill_host;
    let dense_host = vulkan_host_tier(g, "dense", &classes, &priced)?;
    // Reserve every pool's floor before splitting excess proportionally so heterogeneous
    // pools never overshoot `budget` when `budget >= stream_floor` (`dense_stream_pool_slots`).
    // `n_slots` is bounded ONLY by the VRAM budget share and this floor: the pool arena is
    // a `bufferDeviceAddress` buffer read purely by 64-bit pointer (`DensePagerSession`),
    // never bound as a descriptor.
    let slots = dense_stream_pool_slots(pools, budget);
    let specs: Vec<infr_vulkan::pager::DensePoolSpec> = pools
        .iter()
        .zip(&slots)
        .enumerate()
        .map(
            |(i, (&(dtype, stride, nb), &n_slots))| infr_vulkan::pager::DensePoolSpec {
                dtype,
                slot_bytes: stride,
                n_slots,
                n_blocks: nb,
                host: dense_host[i].clone(),
            },
        )
        .collect();
    let alloc: u64 = specs
        .iter()
        .map(|s| (s.n_slots * s.slot_bytes) as u64)
        .sum();
    if alloc > budget.max(1) && cache_override.is_none() {
        return Err(dense_stream_refusal(cx, s, budget, alloc));
    }
    let cached: usize = specs.iter().map(|s| s.n_slots).sum();
    let n_blocks: usize = specs.iter().map(|s| s.n_blocks).sum();
    let ring_loc = if ring_vram == 0 && ring_bytes > 0 {
        " host ring"
    } else {
        " ring"
    };
    tracing::info!(
        "dense streaming: {n_blocks} weight blocks across {} pools, {cached} slots \
         cached ({:.2} GB arena + {:.2} GB{ring_loc}; budget {:.2} GB; ctx={want_ctx}; \
         chunk={})",
        specs.len(),
        alloc as f64 / 1e9,
        ring_bytes as f64 / 1e9,
        grant as f64 / 1e9,
        ubatch_rows(ec).min(want_ctx),
    );
    vk.init_dense_pager(infr_vulkan::pager::DensePagerLayout {
        pools: specs,
        ring_bytes: ring_bytes as usize,
    })
    .map_err(|e| anyhow!("{e}"))?;
    for (grp, &(pool, block_id)) in groups.iter().zip(plan) {
        dense_plan.insert(grp.comps[0].clone(), (pool, block_id, grp.comps.clone()));
    }
    Ok(DensePlacement {
        plan: dense_plan,
        host: dense_host,
        kv_spill_host,
    })
}

/// Why a context whose streaming arenas fall below their floor cannot be served.
fn dense_stream_refusal(
    cx: &Place<'_>,
    s: &DenseStreamParams,
    budget: u64,
    alloc: u64,
) -> anyhow::Error {
    let Place {
        cfg,
        ec,
        want_ctx,
        align,
        ..
    } = *cx;
    let DenseStreamParams {
        vram,
        kv_k,
        kv_v,
        total,
        stream_floor,
        max_slot,
        staging_vram_cap,
        staging_ring_doubled,
        resident_weights,
        staging,
        spill_armed,
        ..
    } = *s;
    // Auto tier only: the floors overran what's actually free — streaming can't help.
    // Name the KV cache: it is what a too-big context fills the device with, and a
    // message about the weights alone sends the user after the wrong thing.
    let (k, v) = (kv_k, kv_v);
    let ub = ubatch_rows(ec);
    let kv = kv_bytes_estimate_fmt(
        cfg,
        want_ctx,
        placement_ring(cfg, ec, k, v),
        ub,
        align,
        k,
        v,
    );
    // How the backend's allocation probe prices each KV buffer: a cache priced far
    // past its rows is that probe's figure, not the context's.
    let price = align.commit;
    if spill_armed {
        let spilled = dense_stream_spill_budget_at(
            cfg,
            ec,
            resident_weights,
            staging,
            &vram,
            want_ctx,
            spill_ubatch(ec),
        );
        let spilled = spilled.saturating_sub(pager_ring_vram_bytes(
            spilled,
            ec.paging.ring,
            max_slot,
            staging_vram_cap,
            staging_ring_doubled,
        ));
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        return anyhow!(
            "context {want_ctx} cannot be served on this device: even with its whole \
             KV cache ({:.2} GiB in {k:?}/{v:?}, each buffer priced by {price:?}) in \
             system RAM, the activation reserve and the driver's \
             own later allocations leave {:.2} GiB for streaming the {:.2} GiB of \
             dense weights, below the streaming floor ({:.2} GiB) — reduce ctx \
             (--ctx N / INFR_CTX=N), use a smaller quant of the \
             model, free device memory, or run on the CPU backend (INFR_DEV=cpu); \
             a quantized cache cannot help, the whole cache is already in system RAM",
            gib(kv),
            gib(spilled),
            gib(total),
            gib(stream_floor),
        );
    }
    anyhow!(
        "context {want_ctx} does not fit this device: after its KV cache ({:.2} GB in \
         {k:?}/{v:?}, each buffer priced by {price:?}) and the activation reserve, \
         {:.2} GB is left for streaming the {:.2} GB of dense weights, below the \
         streaming floor ({:.2} GB) — reduce ctx (--ctx N / INFR_CTX=N), use an \
         explicit q8_0 cache (INFR_KV_TYPE_K=q8_0 INFR_KV_TYPE_V=q8_0), or run on the \
         CPU backend (INFR_DEV=cpu). The KV cache could not be spilled to system RAM \
         here: kv.overflow (INFR_KV_OVERFLOW) is on by default, so it was turned off, \
         or this device cannot spill (unified memory, or no VK_EXT_memory_budget)",
        kv as f64 / 1e9,
        budget as f64 / 1e9,
        total as f64 / 1e9,
        alloc as f64 / 1e9,
    )
}
