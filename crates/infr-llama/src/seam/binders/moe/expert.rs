//! The MoE expert placement and the pager session it installs.

use super::*;

/// How many expert layers page, and the pager's byte budget: `(0, 0)` where the experts stay
/// resident, or this is not the first load of an MoE model.
pub(super) fn moe_placement(cx: &Place<'_>, first_load: bool) -> AResult<(usize, u64)> {
    let Place {
        vk,
        g,
        cfg,
        ec,
        want_ctx,
        align,
    } = *cx;
    let cache_override = ec.paging.cache;
    let mut n_paged = 0usize; // paged layer-count (0 = fully resident, or all = cfg.n_layer)
    let mut pager_budget_bytes = 0u64;
    // Placement is decided ONCE, on the session's FIRST load — the only call where `bind_weight`
    // runs (see the `state.is_none()` init block in `generate_dense_backend`) and the only moment
    // the tier-3 budget math is consistent: `vram.available` is LIVE (heapBudget − heapUsage), so
    // once this model's weights are resident a recompute would subtract `fp.dense` from an
    // `available` that ALREADY excludes it — double-counting the model against itself and
    // collapsing the budget (observed: a fully-resident 16.4 GB model "re-placed" as 5/30
    // resident on the warm second call of a bench). Warm calls leave `n_paged` at 0; nothing
    // consumes it (no binding, and the pager init below is first_load-gated anyway). A first
    // load racing ANOTHER resident model (swap mid-drain) reads reduced `available` and waits out
    // the bounded re-read below like a stale one; if the other model STAYS resident the run still
    // pages on what the device holds — never on a budget past the live reading; the alloc-time
    // VRAM budget guard is the backstop against over-commit.
    if first_load && cfg.moe.is_some() {
        if vk.system_placement() {
            tracing::info!(
                "MoE placement: paging and host tier disabled under memory.placement=system \
                 (weights are already in GPU-accessible system memory)"
            );
            return Ok((0, 0));
        }
        // No load-time dtype gate is needed for the expert banks: the id-indexed GEMV floor covers
        // every dtype a GGUF expert bank can hold (the full dense native set plus F16/F32 for float
        // banks), so `infr_vulkan::linear::moe_expert_dtype_ok` is true for all of them; the
        // invariant is pinned by `moe_expert_floor_covers_dense_set` in infr-vulkan's linear.rs
        // tests.
        match cache_override {
            Some(spec) => {
                n_paged = cfg.n_layer;
                // A percentage resolves against the allocatable room at this (first-load,
                // pre-upload) moment — the same consistent snapshot the auto tier uses below.
                pager_budget_bytes = paging_cache_budget(spec, &vk.vram());
            }
            None => {
                let mode = vk.capabilities().exl3;
                let fp = crate::weights::weight_footprint_for_backend(g, vk);
                // What the pager would serve: the banks that stay resident whatever is decided
                // here are priced with the other resident weights.
                let experts = fp.expert - unpaged_expert_bytes(g, cfg, mode);
                let mut vram = vk.vram();
                // The KV cache (SWA layers ring at window+ubatch rows, see `kv_rows_at`, and the
                // pair is the one the runner will allocate) and the activation reserve at the
                // session's chunk height (`moe_kv_and_act_at`).
                let (mut kv_bytes, mut act) =
                    moe_kv_and_act_at(cfg, ec, want_ctx, ubatch_rows(ec), align);
                // What a paged load keeps resident beside its expert banks and its upload staging
                // past the reserve, priced exactly as the default-context fit prices it
                // (`paged_load_held` → `moe_resident_load_held`): the resident weights at the
                // arena floor they commit (not their raw footprint) and `staging_past_reserve`.
                let (resident, staging) = moe_resident_load_held(vk, g, cfg, ec);
                // A first load that lands within ~150 ms of another process exiting can read that
                // process's VRAM as still in use — `available` is `heapBudget - heapUsage`, so a
                // buffer the driver has not released yet counts (`docs/internals/disk-streaming.md`
                // §3.8) — and then page the expert layers for the whole run, or refuse it on a
                // smaller card. Before deciding, re-read for a bounded time. ONLY a reading that
                // would page (no height on the placement ladder keeps the experts resident) or
                // refuse arms the wait; a reading that already keeps them resident costs no extra
                // read. When the wait finds nothing better the decision below is exactly the one
                // it would have made.
                let has_resident_rung = |v: &infr_vulkan::VramInfo| {
                    moe_resident_rung(cfg, ec, resident, staging, experts, v, want_ctx, align)
                        .is_some()
                };
                let refused = moe_expert_budget(&vram, resident, staging, kv_bytes, act).is_none()
                    && !has_resident_rung(&vram);
                // The decision a reading implies: the refusal lifted (it was refusing), or SOME
                // height on the placement ladder keeps the experts resident (it would have paged).
                let mut decided = |v: &infr_vulkan::VramInfo| -> bool {
                    if refused {
                        moe_expert_budget(v, resident, staging, kv_bytes, act).is_some()
                            || has_resident_rung(v)
                    } else {
                        has_resident_rung(v)
                    }
                };
                if !decided(&vram) {
                    let before = vram;
                    let started = std::time::Instant::now();
                    let (settled, _) = settle_vram_reading(
                        || vk.vram(),
                        &mut decided,
                        || std::thread::sleep(VRAM_SETTLE_STEP),
                    );
                    vram = settled;
                    let elapsed_ms = started.elapsed().as_millis();
                    match (refused, decided(&vram)) {
                        (true, true) => tracing::info!(
                            "MoE placement: the device released memory while this run started \
                             ({:.2} GB → {:.2} GB allocatable after {elapsed_ms} ms); deciding \
                             placement again",
                            before.alloc_room() as f64 / 1e9,
                            vram.alloc_room() as f64 / 1e9,
                        ),
                        (true, false) => tracing::warn!(
                            "MoE placement: the device stayed short for {elapsed_ms} ms ({:.2} GB \
                             allocatable); refusing to load",
                            vram.alloc_room() as f64 / 1e9,
                        ),
                        (false, true) => tracing::info!(
                            "MoE placement: the device released memory while this run started \
                             ({:.2} GB → {:.2} GB allocatable after {elapsed_ms} ms); keeping the \
                             experts resident",
                            before.alloc_room() as f64 / 1e9,
                            vram.alloc_room() as f64 / 1e9,
                        ),
                        (false, false) => tracing::warn!(
                            "MoE placement: the device stayed short for {elapsed_ms} ms ({:.2} GB \
                             allocatable); paging the expert layers",
                            vram.alloc_room() as f64 / 1e9,
                        ),
                    }
                }
                // Budgeted against the ALLOCATOR's ceiling (`VramInfo::alloc_room`), like the
                // dense sweeps in `dense.rs` and the context-fit math: the last 256 MiB of "free"
                // VRAM is the guard's headroom and can never be handed out, so an expert budget
                // sized against the raw figure hands the pager 256 MiB of arena the allocator
                // refuses.
                // `moe_expert_budget` also holds back the staging past the reserve, the post-load
                // re-clamp's reserve and the activation reserve at this context and chunk, which
                // neither `fp` nor `kv_bytes` counts: the pager then cannot consume the room the
                // fit left for the cache, so the context the clamp accepted is the one the
                // re-clamp keeps.
                //
                // Mixed oversize (an MoE model whose DENSE part alone doesn't fit) is out of
                // scope for dense layer streaming — `None`, and we fail with a clear message
                // instead of letting a degenerate expert budget stumble into the alloc-time VRAM
                // guard's generic over-commit error.
                let mut budget = moe_expert_budget(&vram, resident, staging, kv_bytes, act);
                // A shorter prefill chunk shrinks the activation reserve (the score tiles of a
                // model whose head dim is not 128, the ring rows of an SWA cache) and can keep the
                // experts resident where the session's chunk pages or refuses them: paged experts
                // never replay their decode, so the same trade the dense sweep in `dense.rs`
                // makes. An explicit INFR_UBATCH is the user's height.
                if budget.is_none_or(|b| b < experts)
                    && !user_pinned_ubatch(ec)
                    && let Some(rung) = moe_resident_rung(
                        cfg, ec, resident, staging, experts, &vram, want_ctx, align,
                    )
                {
                    let outcome = if budget.is_none() {
                        "refused"
                    } else {
                        "paged them"
                    };
                    pin_ubatch(rung);
                    // Re-read through the pin (a racing earlier set wins: use what stuck).
                    (kv_bytes, act) = moe_kv_and_act_at(cfg, ec, want_ctx, ubatch_rows(ec), align);
                    budget = moe_expert_budget(&vram, resident, staging, kv_bytes, act);
                    if budget.is_some_and(|b| b >= experts) {
                        tracing::warn!(
                            "MoE placement: experts resident with a {}-row prefill chunk (the \
                                 session's chunk would have {outcome}); set INFR_UBATCH to override",
                            ubatch_rows(ec).min(want_ctx),
                        );
                    }
                }
                let Some(budget) = budget else {
                    return Err(anyhow!(
                        "this MoE model's resident weights ({:.2} GB) + upload staging beyond the \
                         reserve ({:.2} GB) + driver reserve + KV cache ({:.2} GB) + activation \
                         reserve ({:.2} GB) exceed the allocatable VRAM ({:.2} GB, free minus the \
                         guard headroom) — dense layer streaming does not cover MoE models' \
                         dense parts; reduce ctx or run on the CPU backend (INFR_DEV=cpu)",
                        resident as f64 / 1e9,
                        staging as f64 / 1e9,
                        kv_bytes as f64 / 1e9,
                        act as f64 / 1e9,
                        vram.alloc_room() as f64 / 1e9,
                    ));
                };
                if budget < experts {
                    // Page every expert layer that can page, with the WHOLE budget (tier-2
                    // semantics), NOT "keep the first gpu_layers banks resident and page the
                    // overflow with the leftover": the leftover degenerates to a few slots and the
                    // paged layers thrash at a 0% hit rate (measured, Scout Q2_K on 24GB:
                    // resident-26-layers + 3-slot pager decoded at 3.3 t/s; all-paged with the same
                    // total VRAM = 307 slots/role, 66% hits, 6.2 t/s). A shared LRU arena keeps the
                    // hot experts of EVERY layer resident — strictly more flexible than pinning
                    // whole layer banks.
                    n_paged = cfg.n_layer;
                    pager_budget_bytes = budget;
                }
            }
        }
    }
    Ok((n_paged, pager_budget_bytes))
}

/// The host tier of one expert pool, by the pool's `(role, per-expert bytes)` key.
pub(super) type MoeHost = (
    infr_vulkan::pager::Role,
    usize,
    Option<std::sync::Arc<infr_core::hostpager::HostPager>>,
);

/// Install the MoE pager session the placement decided on. Returns the paged layer count, `0`
/// where no expert bank can be paged, and the pools' host tiers.
pub(super) fn install_moe_pager(
    cx: &Place<'_>,
    first_load: bool,
    mut n_paged: usize,
    mut pager_budget_bytes: u64,
) -> AResult<(usize, Vec<MoeHost>)> {
    let Place {
        vk,
        g,
        cfg,
        ec,
        want_ctx,
        ..
    } = *cx;
    // The session must exist (and answer `Backend::moe_paged` truthy) BEFORE `generate_dense_backend`
    // below uploads a single weight: the FIRST paged tensor the `bind_weight` closure sees still
    // has to bind a placeholder the adapter recognizes as paged the very first time a graph
    // executes — sizing (and installing) it AFTER the call, once every weight was already bound
    // to a 4-byte placeholder nobody registered, would leave `execute_static` reading that
    // placeholder as if it were the full bank (see `pager::MoePagerLayout`'s doc). Only on the
    // FIRST load of a session (`bind_weight` isn't called again once `state` already holds
    // uploaded weights, so a second `init_moe_pager` would wipe an already-warm cache for nothing;
    // `n_paged > 0` already implies `first_load` — the placement calc above is first_load-gated —
    // but keep the guard explicit).
    // The MoE twin, keyed by the `(role, per-expert bytes)` pair that identifies an expert pool —
    // the binder receives a tensor, not a pool index, and re-derives that key the same way
    // `MoePagerSession::register` does.
    let mut moe_host: Vec<MoeHost> = Vec::new();
    if first_load && n_paged > 0 {
        let moe = cfg.moe.as_ref().expect("n_paged > 0 implies MoE");
        let n_expert = moe.n_expert.max(1);
        // Every paged layer's `_exps` weight bank, one arena POOL per distinct (role, per-expert
        // bytes) pair (`moe_pool_blocks`). A uniform split-bank model (Scout) yields the classic
        // three pools; a fused-bank model (gemma-4 MoE / DiffusionGemma) yields a double-width Gate
        // pool and no Up pool; a mixed-dtype role (UD quants) yields one pool per byte size, each
        // holding exactly the layers whose banks match it (`MoePagerSession::register` re-derives
        // the same key from the tensor bytes).
        let pool_blocks = moe_pool_blocks(g, cfg, n_paged);
        if pool_blocks.is_empty() {
            // Every expert layer is one of the `unpaged_expert_layers`, or there is no `_exps`
            // weight bank at all. Nothing to page: stay fully resident and let the alloc-time
            // VRAM budget guard produce its clear error if that overflows. `n_paged = 0` also
            // turns the binder's paged divert (`bind.rs`) into a no-op (it re-checks `n_paged`).
            tracing::warn!(
                "MoE pager: no pageable `_exps` weight banks found — keeping every expert \
                 resident (the VRAM budget guard is the backstop)"
            );
            n_paged = 0;
        }
        if n_paged > 0 {
            let n_blocks = n_paged * n_expert;
            // Subtract the session's pinned upload ring (two fence-rotated halves — see
            // `MoePagerSession`'s `ring` doc) from the VRAM budget BEFORE splitting arena shares
            // ONLY when it fits a counted heap ([`staging_ring_vram_charge`]): on a non-ReBAR
            // discrete card whose BAR is smaller than the ring, the pool falls back to
            // uncounted host RAM. The pager widens the ring to hold its largest slot, so the grant
            // is priced the same way, at what the guard charges for it — the bytes
            // [`paged_load_held`] holds back for it.
            let max_slot = pool_blocks
                .iter()
                .map(|&(_, sb, _)| sb as u64)
                .max()
                .unwrap_or(0);
            let ring_bytes = pager_ring_bytes(pager_budget_bytes, vk.cfg().paging.ring, max_slot);
            let ring_vram = staging_ring_vram_charge(
                ring_bytes,
                vk.staging_vram_cap(),
                vk.staging_ring_doubled(),
            );
            pager_budget_bytes = pager_budget_bytes.saturating_sub(ring_vram);
            // No per-pool arena ceiling: each MoE pool is a `bufferDeviceAddress` buffer read by
            // pointer, so it is NOT capped by one SSBO binding's maxStorageBufferRange (~4 GiB on
            // RADV). A pool holds as many experts as its budget share allows — the point of u64
            // addressing. The only backstop is the alloc-time VRAM budget guard (`GpuPager::new` ->
            // `alloc_arena_bda`); the split below reserves every pool's floor before sharing the
            // rest, so the arenas commit no more than `pager_budget_bytes`.
            // The tier below VRAM, one host pager per expert pool, sized before the pools so a
            // `Host` bank can name it. Pool order is preserved, so pool `i`'s tier is `moe_host[i]`.
            let classes: Vec<(usize, usize)> =
                pool_blocks.iter().map(|&(_, sb, nb)| (sb, nb)).collect();
            // No spill is priced here: the MoE placement above keeps the whole cache in device
            // memory.
            let priced = price_host_tier(
                ec,
                infr_core::hostmem::available_bytes(),
                vk.capabilities().unified_memory,
                vk.system_placement(),
                &classes,
                None,
            )?;
            let host_tier = vulkan_host_tier(g, "MoE", &classes, &priced)?;
            moe_host = pool_blocks
                .iter()
                .zip(&host_tier)
                .map(|(&(role, sb, _), h)| (role, sb, h.clone()))
                .collect();
            let slots = moe_pool_slots(&pool_blocks, n_expert, pager_budget_bytes);
            let pools: Vec<infr_vulkan::pager::MoePoolSpec> = pool_blocks
                .iter()
                .zip(&host_tier)
                .zip(&slots)
                .map(
                    |((&(role, sb, _), host), &n_slots)| infr_vulkan::pager::MoePoolSpec {
                        role,
                        slot_bytes: sb,
                        n_slots,
                        host: host.clone(),
                    },
                )
                .collect();
            let cached: usize = pools.iter().map(|p| p.n_slots).sum();
            let pool_desc: Vec<String> = pool_blocks
                .iter()
                .zip(&pools)
                .map(|(&(role, sb, nb), p)| {
                    format!("{role:?}[{:.1}MB] {}/{}", sb as f64 / 1e6, p.n_slots, nb)
                })
                .collect();
            tracing::info!(
                "MoE pager: {}/{} expert layers PAGED ({cached} expert blocks cached — {}; \
             {:.2} GB budget; ctx={want_ctx})",
                n_paged - unpaged_expert_layers(g, cfg).len(),
                cfg.n_layer,
                pool_desc.join(", "),
                pager_budget_bytes as f64 / 1e9,
            );
            vk.init_moe_pager(infr_vulkan::pager::MoePagerLayout {
                n_blocks,
                pools,
                ring_bytes: ring_bytes as usize,
            })
            .map_err(|e| anyhow!("{e}"))?;
        }
    }
    Ok((n_paged, moe_host))
}
