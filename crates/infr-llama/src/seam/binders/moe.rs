//! The Vulkan binder that places MoE experts.

use super::*;
use crate::seam::stream_fit::DenseStreamGroup;

/// Decide this model's MoE expert placement, install the pager session when the decision pages
/// (FIRST load only), and return the Vulkan weight binder that implements it. Shared by every
/// Vulkan weight-uploading session — [`generate_dense_vulkan_session`] and the DiffusionGemma
/// session (`model.rs`), which drives `generate_dense_backend` directly and would otherwise
/// silently skip placement (observed: `INFR_CACHE` was a no-op on DG).
///
/// For a non-MoE model (or a warm call — `first_load == false`) this degrades to the plain
/// pad-and-upload resident binder: placement is decided ONCE per weight upload, both because
/// only the first load ever calls the binder, and because the tier-3 budget math is only
/// consistent BEFORE the upload (see the double-count note in `moe_placement`).
pub(crate) fn vulkan_moe_binder<'a>(
    vk: &'a infr_vulkan::VulkanBackend,
    g: &'a Gguf,
    cfg: &'a Config,
    ec: &EngineConfig,
    first_load: bool,
    want_ctx: usize,
) -> AResult<Box<BindWeight<'a>>> {
    // Every height this placement prices and pins is read through the current scope's pins.
    debug_assert_scope_for(vk);
    // ── MoE expert placement ─────────────────────────────────────────────────────────────────
    // The pager (`infr_vulkan::pager`) is the ONLY MoE offload mechanism — the legacy
    // host-visible (HostWeights/GTT) split and its INFR_NCMOE knob are gone. Tiers, in
    // precedence order:
    //   1. `INFR_CACHE=<size>` EXPLICIT override — force EVERY expert layer through the pager
    //      with that byte budget, regardless of whether the banks would fit resident. Lets a
    //      caller (or a test) force the paged path deterministically instead of depending on
    //      this box's free VRAM — see the `gpu_seam_paged_moe_matches_*` tests. The value is the
    //      shared size grammar (`infr_core::parse_size`): plain bytes, `k/m/g/t` 1024-suffixes
    //      (`INFR_CACHE=19g`), or a percentage of the allocatable room at first load
    //      (`INFR_CACHE=80%`; [`paging_cache_budget`]: free VRAM less the guard's headroom).
    //   2. Auto (unset): fully resident (the fast path, zero change) when the banks fit VRAM;
    //      otherwise the pager with budget = remaining VRAM after dense, KV and the activation
    //      reserve, at the tallest chunk that keeps the experts resident if one does.
    // Paging rides the adapter's paged executor split (`execute_static`'s
    // paged branch). FUSED gate_up banks (gemma-4 MoE / DiffusionGemma) page under `Role::Gate`
    // with a double-width slot, and MIXED-dtype roles (unsloth-dynamic quants bumping a subset
    // of layers' banks to a wider format) split into per-(role, slot_bytes) arena pools — see
    // `infr_vulkan::pager`'s MoE-session doc.
    // Every estimate below prices the cache this backend will allocate, rounding included.
    let align = KvAlign::of(vk);

    let cx = Place {
        vk,
        g,
        cfg,
        ec,
        want_ctx,
        align,
    };
    let (n_paged, pager_budget_bytes) = moe_placement(&cx, first_load)?;
    let (n_paged, moe_host) = install_moe_pager(&cx, first_load, n_paged, pager_budget_bytes)?;

    // ── Dense layer streaming placement ──────────────────────────────────────────────────────
    // The DENSE twin of the MoE tiers above (`infr_vulkan::pager::DensePagerSession`): when a
    // dense model's per-layer weights (minus what must stay resident) exceed the budget, stream
    // them through per-(dtype, stride) arena pools driven by the exact cyclic-sweep policy
    // (`infr_core::pager::Pager::schedule`). One block = one weight GROUP exactly as `wload`
    // uploads it (fused qkv / gate_up concats are one block — the shared `fuse_*_decision`
    // helpers keep this enumeration and the runner's upload order from drifting). Embeddings,
    // lm_head, norms and biases stay resident: norms/biases are consumed by ops without weight
    // offsets and are tiny; token_embd/lm_head are read at every token edge, so streaming them
    // adds their full bytes to every token's PCIe bill with zero locality to exploit.
    //
    //   1. `INFR_CACHE=<size>` on a DENSE model — force EVERY streamable block through the
    //      streamer with that byte budget (deterministic test hook, same grammar as the MoE tier).
    //   2. Auto (unset): TRY RESIDENT FIRST — fully resident (the fast path, zero change) when
    //      weights + KV + the honest dense activation reserve (`dense_act_reserve_at`) fit live
    //      VRAM; otherwise stream with budget = remaining VRAM after resident-weights+KV+reserve.
    //      An explicit oversized INFR_CTX whose KV can't sit beside resident weights falls back
    //      to streaming the same way (never clamped here — the ctx the caller asked for is kept).
    // Streamable = the per-layer Linear projection groups whose dtype the streamed dispatch reads
    // from an arena slot (`dense_stream_supported`: every native format, plus F16/F32, which run
    // the resident float kernels at the slot's address) and whose bytes upload unmodified from the
    // mmap (the qwen2 NEOX q/k row permute rewrites bytes at load, so those tensors stay resident).
    let DensePlacement {
        plan: dense_plan,
        host: dense_host,
        kv_spill_host,
    } = if first_load && cfg.moe.is_none() {
        place_dense(&cx)?
    } else {
        DensePlacement::default()
    };

    // What the session's host tiers take of host memory, and the spill priced beside them, for
    // the post-load re-clamp's spill check (their arenas fill on first touch, so the live host
    // probe does not see them yet).
    if first_load {
        pin_host_tier(
            host_arena_bytes(&dense_host) + host_arena_bytes(moe_host.iter().map(|(_, _, h)| h)),
            kv_spill_host,
        );
    }

    // A resident weight's mapped pages are released once its bytes are in VRAM. Not on a
    // unified-memory device: there the "VRAM" is host RAM, and nothing has been measured to say
    // releasing the source pages is worth a refault there.
    let releaser =
        (ec.paging.release_uploaded && !vk.capabilities().unified_memory).then(PageReleaser::new);

    let binder = MoeBinder {
        vk,
        g,
        cfg,
        n_paged,
        dense_plan,
        dense_host,
        moe_host,
        releaser,
    };
    Ok(Box::new(move |name, tb, dt, numel| {
        binder.bind(name, tb, dt, numel)
    }))
}

/// What every placement step reads.
#[derive(Clone, Copy)]
struct Place<'a> {
    vk: &'a infr_vulkan::VulkanBackend,
    g: &'a Gguf,
    cfg: &'a Config,
    ec: &'a EngineConfig,
    want_ctx: usize,
    align: KvAlign,
}

/// How many expert layers page, and the pager's byte budget: `(0, 0)` where the experts stay
/// resident, or this is not the first load of an MoE model.
fn moe_placement(cx: &Place<'_>, first_load: bool) -> AResult<(usize, u64)> {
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
        // NB: the load-time expert-bank dtype gate that used to live here (field report:
        // MXFP4_MOE expert banks `expect`-panicked mid-inference before it existed) is GONE —
        // the id-indexed GEMV floor now covers every dtype a GGUF expert bank can hold (the
        // full dense native set plus F16/F32 for float banks), so
        // `infr_vulkan::linear::moe_expert_dtype_ok` is true for all of them; the invariant is
        // pinned by `moe_expert_floor_covers_dense_set` in infr-vulkan's linear.rs tests.
        match cache_override {
            Some(spec) => {
                n_paged = cfg.n_layer;
                // A percentage resolves against the allocatable room at this (first-load,
                // pre-upload) moment — the same consistent snapshot the auto tier uses below.
                pager_budget_bytes = paging_cache_budget(spec, &vk.vram());
            }
            None => {
                let fp = crate::weights::weight_footprint_for(g, vk.capabilities().exl3);
                let mut vram = vk.vram();
                // The KV cache (SWA layers ring at window+ubatch rows, see `kv_rows_at`, and the
                // pair is the one the runner will allocate) and the activation reserve at the
                // session's chunk height (`moe_kv_and_act_at`).
                let (kv_bytes, act) = moe_kv_and_act_at(cfg, ec, want_ctx, ubatch_rows(ec), align);
                // What a paged load keeps resident beside its expert banks and its upload staging
                // past the reserve, priced exactly as the default-context fit prices it
                // (`paged_load_held` → `moe_resident_load_held`): the resident weights at the
                // arena floor they commit (not their raw footprint) and `staging_past_reserve`.
                let (resident, staging) = moe_resident_load_held(vk, g, cfg, ec);
                // A first load that lands within ~150 ms of another process exiting can read that
                // process's VRAM as still in use — `available` is `heapBudget - heapUsage`, so a
                // buffer the driver has not released yet counts (`docs/internals/disk-streaming.md`
                // §3.8) — and then page every expert layer for the whole run, or refuse it on a
                // smaller card. Before deciding, re-read for a bounded time. ONLY a reading that
                // would page (no height on the placement ladder keeps the experts resident) or
                // refuse arms the wait; a reading that already keeps them resident costs no extra
                // read. When the wait finds nothing better the decision below is exactly the one
                // it would have made.
                let refused = moe_expert_budget(&vram, resident, staging, kv_bytes, act).is_none();
                // The decision a reading implies: the refusal lifted (it was refusing), or SOME
                // height on the placement ladder keeps the experts resident (it would have paged).
                let mut decided = |v: &infr_vulkan::VramInfo| -> bool {
                    if refused {
                        moe_expert_budget(v, resident, staging, kv_bytes, act).is_some()
                    } else {
                        moe_resident_rung(cfg, ec, resident, staging, fp.expert, v, want_ctx, align)
                            .is_some()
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
                             allocatable); paging every expert layer",
                            vram.alloc_room() as f64 / 1e9,
                        ),
                    }
                }
                // Budgeted against the ALLOCATOR's ceiling (`VramInfo::alloc_room`), like the
                // dense sweeps below and the context-fit math: the last 256 MiB of "free" VRAM is
                // the guard's headroom and can never be handed out, so an expert budget sized
                // against the raw figure hands the pager 256 MiB of arena the allocator refuses.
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
                let Some(mut budget) = moe_expert_budget(&vram, resident, staging, kv_bytes, act)
                else {
                    return Err(anyhow!(
                        "this MoE model's resident weights ({:.2} GB) + upload staging beyond the \
                         reserve ({:.2} GB) + driver reserve + KV cache ({:.2} GB) exceed the \
                         allocatable VRAM ({:.2} GB, free minus the guard headroom) — dense layer \
                         streaming does not cover MoE models' dense parts; reduce ctx or run on \
                         the CPU backend (INFR_DEV=cpu)",
                        resident as f64 / 1e9,
                        staging as f64 / 1e9,
                        kv_bytes as f64 / 1e9,
                        vram.alloc_room() as f64 / 1e9,
                    ));
                };
                // A shorter prefill chunk shrinks the activation reserve (the score tiles of a
                // model whose head dim is not 128, the ring rows of an SWA cache) and can keep the
                // experts resident where the session's chunk pages them: paged experts never
                // replay their decode, so the same trade the dense sweep below makes. An explicit
                // INFR_UBATCH is the user's height.
                if budget < fp.expert && !user_pinned_ubatch(ec) {
                    if let Some(rung) = moe_resident_rung(
                        cfg, ec, resident, staging, fp.expert, &vram, want_ctx, align,
                    ) {
                        pin_ubatch(rung);
                        // Re-read through the pin (a racing earlier set wins: use what stuck).
                        let (kv, act) =
                            moe_kv_and_act_at(cfg, ec, want_ctx, ubatch_rows(ec), align);
                        if let Some(b) = moe_expert_budget(&vram, resident, staging, kv, act) {
                            budget = b;
                        }
                        if budget >= fp.expert {
                            tracing::warn!(
                                "MoE placement: experts resident with a {}-row prefill chunk (the \
                                 session's chunk would have paged them); set INFR_UBATCH to override",
                                ubatch_rows(ec).min(want_ctx),
                            );
                        }
                    }
                }
                if budget < fp.expert {
                    // Page EVERY expert layer with the WHOLE budget (tier-2 semantics), NOT
                    // "keep the first gpu_layers banks resident and page the overflow with
                    // the leftover": the leftover degenerates to a few slots and the paged
                    // layers thrash at a 0% hit rate (measured, Scout Q2_K on 24GB:
                    // resident-26-layers + 3-slot pager decoded at 3.3 t/s; all-paged with
                    // the same total VRAM = 307 slots/role, 66% hits, 6.2 t/s). A shared LRU
                    // arena keeps the hot experts of EVERY layer resident — strictly more
                    // flexible than pinning whole layer banks.
                    n_paged = cfg.n_layer;
                    pager_budget_bytes = budget;
                }
            }
        }
    }
    Ok((n_paged, pager_budget_bytes))
}

/// The host tier of one expert pool, by the pool's `(role, per-expert bytes)` key.
type MoeHost = (
    infr_vulkan::pager::Role,
    usize,
    Option<std::sync::Arc<infr_core::hostpager::HostPager>>,
);

/// Install the MoE pager session the placement decided on. Returns the paged layer count, `0`
/// where no expert bank can be paged, and the pools' host tiers.
fn install_moe_pager(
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
            // Defensive: an MoE config with NO pageable `_exps` weight banks (no arch this crate
            // loads ships that). Nothing to page — stay fully resident and let the alloc-time
            // VRAM budget guard produce its clear error if that overflows. `n_paged = 0` also
            // turns the binder's paged divert below into a no-op (it re-checks `n_paged`).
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
            // RADV) the way it was when the arena was a bound SSBO. A pool now holds as many experts
            // as its budget share allows — the whole point of the u64 addressing lift. The only
            // backstop is the alloc-time VRAM budget guard (`GpuPager::new` -> `alloc_arena_bda`);
            // the split below reserves every pool's floor before sharing the rest, so the arenas
            // commit no more than `pager_budget_bytes`.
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
                "MoE pager: {n_paged}/{} expert layers PAGED ({cached} expert blocks cached — {}; \
             {:.2} GB budget; ctx={want_ctx})",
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

/// A streamed group's `(pool, block id, component names)`, by the name the binder is handed.
type DensePlan = std::collections::HashMap<String, (usize, u32, Vec<String>)>;

/// Where a dense model's weights and cache landed. Empty for a resident model.
#[derive(Default)]
struct DensePlacement {
    plan: DensePlan,
    /// The tier BELOW VRAM, one entry per dense pool (empty = none: every miss reads the mmap).
    host: Vec<Option<std::sync::Arc<infr_core::hostpager::HostPager>>>,
    /// The KV cache's system-RAM part priced beside the dense host tier (`0` with none).
    kv_spill_host: u64,
}

/// What the streaming budget and the pager install price with, read once for both.
struct Streaming {
    vram: infr_vulkan::VramInfo,
    kv_k: DType,
    kv_v: DType,
    /// The model's whole weight footprint.
    total: u64,
    stream_floor: u64,
    max_slot: u64,
    staging_vram_cap: u64,
    staging_ring_doubled: bool,
    resident_weights: u64,
    staging: u64,
    spill_armed: bool,
}

/// Decide where a dense model's weights and cache go, and install the streaming session where
/// they do not all stay resident.
fn place_dense(cx: &Place<'_>) -> AResult<DensePlacement> {
    let Place { vk, g, cfg, ec, .. } = *cx;
    let groups = dense_stream_groups(g, cfg, ec, vk.capabilities().combined_gu);
    let fp = crate::weights::weight_footprint_for(g, vk.capabilities().exl3);
    let vram = vk.vram();
    // Per-layer rows ring at window+ubatch rows (see `kv_rows_at`) — what lets a mostly-SWA
    // model (gemma-4-31B: 50/60 layers SWA) price its KV small enough to take the try-resident
    // tier at real contexts instead of streaming.
    let (kv_k, kv_v) = kv_fit_fmts(cfg, ec);
    let (resident, spill_armed) = dense_residency(cx, &vram, fp.total(), kv_k, kv_v);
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
    // at the arena floor, not the bare footprint, which first-fit's block rounding leaves
    // short. Shared so a budget and the fit hold back one set of bytes; the bare footprint was
    // short by the arena's block rounding (Qwen3-1.7B, RX 7900 XTX: about 52 MB).
    let (resident_weights, staging) = dense_stream_resident_held(vk, g, cfg, ec, &groups);
    let s = Streaming {
        vram,
        kv_k,
        kv_v,
        total: fp.total(),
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
/// Pins the prefill chunk the resident answer was priced at.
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
    // try smaller prefill chunks — a smaller chunk shrinks BOTH the activation reserve
    // (whole-chunk logits/gate_up scratch scale with rows) and the SWA ring rows
    // (window + chunk). Resident-with-a-512-row-chunk decodes ~10x faster than streaming at
    // the PCIe ceiling (gemma-4-31B @ d4096: 27.6 vs 2.9 t/s), so trading prefill chunk
    // height for residency is strictly the right call. Pinned per-session (`PlacementPins`)
    // so the prefill loop and the runner's ring sizing use exactly the priced height; an
    // explicit INFR_UBATCH disables the sweep (the user's height is authoritative). Runs
    // BEFORE the spill rung below: a shorter prefill chunk costs only some prefill
    // throughput, while a spilled cache costs PCIe reads at depth — prefer the cheaper
    // concession.
    let mut resident = !forced_stream && fits(ubatch_rows(ec));
    if !resident && !forced_stream && !user_pinned_ubatch(ec) && cache_override.is_none() {
        // `dense_resident_rung` walks the shared ladder — the SAME walk `kv_fit_ctx_for` makes
        // to decide a context fits, so the rung it lands on here is the rung that math priced.
        // Its first entry is the height `resident` above already priced and rejected.
        if let Some(cand) = dense_resident_rung(cfg, ec, total, vram, want_ctx, align, kv_k, kv_v) {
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
        }
    }
    // ── spill rung (`kv.overflow`, B62): the session's cache format does not fit beside the
    // weights at any chunk height, but the weights fit without it, with the spill reserve
    // (`kv_spill_reserve`: the activation reserve, the driver's later allocations, the user's
    // margin) left free at the spilled session's chunk (`spill_ubatch`). Keep them resident and
    // let the cache take what device memory is left, the rest in system RAM (`kv_spill_split`):
    // reading the spilled rows costs PCIe in proportion to the depth reached, where streaming
    // re-reads every streamed weight each token. The weights are priced at the least the arena
    // commits for them plus the pre-load tail/driver allowance and the upload staging past the
    // reserve (`resident_load_held`), as the fit before the load prices them; because the real
    // tails and driver memory vary by model and driver, a session this keeps resident can still
    // be refused by the re-clamp's measured check.
    let spill_armed =
        infr_core::backend::DeviceMemory::kv_spill_armed(vk) && cache_override.is_none();
    if !resident && !forced_stream && spill_armed {
        let (held, staging) = resident_load_held(vk, g, cfg, ec);
        let room = vram
            .alloc_room()
            .saturating_sub(held.saturating_add(staging));
        let ubatch = spill_ubatch(ec);
        let reserve = kv_spill_reserve(cfg, ec, want_ctx, ubatch, false, vram.post_kv_reserve);
        if room >= reserve {
            repin_ubatch_lower(ubatch);
            let (k, v) = (kv_k, kv_v);
            let ring = placement_ring(cfg, ec, k, v);
            let split = kv_spill_split(
                cfg,
                want_ctx,
                ring,
                ubatch,
                align,
                k,
                v,
                1,
                // The placement also counts what the backend gives back first
                // (`VramInfo::held`, `DeviceMemory::reclaimable`).
                room.saturating_add(vram.held),
                reserve,
                kv_spill_cap(ec),
            );
            let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
            tracing::warn!(
                requested_ctx = want_ctx,
                kv_vram_bytes = split.vram,
                kv_host_bytes = split.host,
                "dense placement: weights resident, KV cache spilled — no {k:?}/{v:?} cache of \
                 {want_ctx} tokens fits beside the weights, so {:.2} GiB of it is placed in \
                 VRAM and {:.2} GiB in system RAM, at a {ubatch}-row chunk. Decode reads the \
                 host part of the cache over PCIe, which is slower; INFR_KV_OVERFLOW=0 \
                 turns the spill off",
                gib(split.vram),
                gib(split.host),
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
    s: &Streaming,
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
    let Streaming {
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
            // from the reserve). Pinned via `PlacementPins` like the residency sweep, so the
            // prefill loop, the runner's ring sizing, and this budget all agree.
            // The same terms as the streamed fit (`dense_stream_fit_ctx` beside
            // `dense_stream_load_held`), on the same ceiling (`VramInfo::alloc_room`): the
            // resident half at its arena floor, the upload staging past the reserve, the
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
                    .unwrap_or(*cands.last().expect("cands is never empty"));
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
    s: &Streaming,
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
    let Streaming {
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
fn dense_stream_refusal(cx: &Place<'_>, s: &Streaming, budget: u64, alloc: u64) -> anyhow::Error {
    let Place {
        cfg,
        ec,
        want_ctx,
        align,
        ..
    } = *cx;
    let Streaming {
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

/// What the weight binder keeps of the placement: it is called once per uploaded weight.
struct MoeBinder<'a> {
    vk: &'a infr_vulkan::VulkanBackend,
    g: &'a Gguf,
    cfg: &'a Config,
    n_paged: usize,
    dense_plan: DensePlan,
    dense_host: Vec<Option<std::sync::Arc<infr_core::hostpager::HostPager>>>,
    moe_host: Vec<MoeHost>,
    releaser: Option<PageReleaser>,
}

impl MoeBinder<'_> {
    /// Bind one weight: streamed, paged or uploaded, as the placement decided.
    fn bind(
        &self,
        name: &str,
        tb: WBytes,
        dt: DType,
        numel: usize,
    ) -> AResult<(Box<dyn Buffer>, DType)> {
        // Raw upload for EVERY dtype — the file's bytes go straight to VRAM (u32-padded) and the
        // kernel reads/dequants the native dtype in-shader. F16 → f16 coopmat GEMM / f16 GEMV;
        // F32 stays native (rmsnorm/qk_norm_rope read f32); bf16 → in-shader expand (bf16 is the
        // top 16 bits of an f32, EXACT; the warp GEMM narrows to f16 for the matrix cores like
        // every other format); quant weights → raw blocks. No host dtype conversion on any path.
        //
        // Paged: register this layer's mmap bytes with the pager and bind a tiny
        // placeholder instead of uploading the full bank — the Vulkan adapter recognizes the
        // placeholder's identity (see `infr_vulkan::pager`'s module doc) and diverts to the
        // paged executor split at execute time. `down_scale`/router/every other tensor of a
        // paged layer is unaffected — only the `_exps` weight banks divert here.
        // Dense layer streaming: bind a tiny placeholder and register the group's ZERO-COPY mmap
        // segments with the dense session instead of uploading (the adapter recognizes the
        // placeholder's identity at execute time and dispatches against the pool arena — see
        // `infr_vulkan::pager`'s dense-session doc). The `tb` byte-length check is the drift
        // guard between this plan's group enumeration and the runner's actual upload grouping
        // (`fuse_*_decision` keeps them aligned; a mismatch here is a bug, caught loudly).
        if let Some((pool, block_id, comps)) = self.dense_plan.get(name) {
            return self.bind_streamed(*pool, *block_id, comps, name, &tb, dt, numel);
        }
        if let Some(l) = exps_layer(name).filter(|&l| l < self.n_paged) {
            if let (WBytes::Mmap(bytes), Some(role)) = (&tb, moe_role_of(name)) {
                return self.bind_paged_expert(l, role, bytes, name, dt, numel);
            }
        }
        self.upload_resident(name, tb, dt, numel)
    }

    /// Register a streamed group with the dense session and bind its placeholder.
    fn bind_streamed(
        &self,
        pool: usize,
        block_id: u32,
        comps: &[String],
        name: &str,
        tb: &WBytes,
        dt: DType,
        numel: usize,
    ) -> AResult<(Box<dyn Buffer>, DType)> {
        let Self { vk, g, cfg, .. } = *self;
        // The same u32 element cap the resident upload below applies: a streamed group runs
        // the same kernels, and the float ones index their weight in u32 elements.
        check_bda_element_cap(name, "tensor", numel)?;
        if let Some((in_f, out_f)) = dense_weight_dims(g, cfg, name, numel) {
            check_bda_dense_chunk_cap(name, dt, in_f, out_f, &vk.cfg().kernels.vulkan)?;
        }
        // With a host tier under this pool, the group's bytes are read from the model file on
        // demand instead of faulted in through the mmap. `file_ranges` is `None` for bytes the
        // loader REWROTE and for a tensor `infr-gguf` built at load, neither of which is on
        // disk — those keep their in-memory source even when a tier exists. Neither is a
        // normal path here: the eligibility filter excludes rewritten groups, and the groups
        // are the projection weights, which are never built.
        let host = self.dense_host.get(pool).and_then(|h| h.as_ref());
        let (bytes, plan_bytes) = match (host, tb.file_ranges()) {
            (Some(h), Some(ranges)) => {
                let total: usize = ranges.iter().map(|(_, l)| l).sum();
                h.register(infr_core::blockio::BlockDesc {
                    id: block_id,
                    extents: ranges
                        .iter()
                        .map(|&(offset, len)| infr_core::blockio::BlockExtent { offset, len })
                        .collect(),
                })
                .map_err(|e| anyhow!("{e}"))?;
                (infr_vulkan::pager::DenseBytes::Host, total)
            }
            _ => {
                let segments: Vec<std::sync::Arc<dyn AsRef<[u8]> + Send + Sync>> = comps
                    .iter()
                    .map(|c| {
                        Ok(
                            std::sync::Arc::new(g.tensor_bytes_arc(c).map_err(|e| anyhow!("{e}"))?)
                                as std::sync::Arc<dyn AsRef<[u8]> + Send + Sync>,
                        )
                    })
                    .collect::<AResult<_>>()?;
                let total = segments.iter().map(|s| s.as_ref().as_ref().len()).sum();
                (infr_vulkan::pager::DenseBytes::Mmap(segments), total)
            }
        };
        if plan_bytes != tb.len() {
            return Err(anyhow!(
                "dense streaming plan out of sync with the upload order for {name}: plan \
                 bytes {plan_bytes} != uploaded bytes {}",
                tb.len()
            ));
        }
        let placeholder = vk
            .alloc_uninit(4, BufferUsage::Weights)
            .map_err(|e| anyhow!("{e}"))?;
        let buf_id = infr_vulkan::pager::buffer_identity(placeholder.as_ref());
        vk.register_dense_stream(
            pool,
            buf_id,
            infr_vulkan::pager::DenseSource { bytes, block_id },
        )
        .map_err(|e| anyhow!("{e}"))?;
        Ok((placeholder, dt))
    }

    /// Register one paged expert bank with the MoE session and bind its placeholder.
    fn bind_paged_expert(
        &self,
        l: usize,
        role: infr_vulkan::pager::Role,
        bytes: &TensorBytes,
        name: &str,
        dt: DType,
        numel: usize,
    ) -> AResult<(Box<dyn Buffer>, DType)> {
        let Self { vk, cfg, .. } = *self;
        let n_expert = cfg
            .moe
            .as_ref()
            .expect("a paged tensor implies an MoE config")
            .n_expert
            .max(1);
        // The ADDRESSING UNIT of a stacked bank is ONE per-expert slice, not the whole
        // bank (the arena kernels index `arena + expert * stride`), so the whole-bank
        // element count may legitimately exceed 2^32 while each slice must not.
        check_bda_element_cap(name, "per-expert slice", numel / n_expert)?;
        let stride_bytes = bytes.len() / n_expert;
        let placeholder = vk
            .alloc_uninit(4, BufferUsage::Weights)
            .map_err(|e| anyhow!("{e}"))?;
        let buf_id = infr_vulkan::pager::buffer_identity(placeholder.as_ref());
        let layer_base = (l * n_expert) as u32;
        // With a host tier under this pool, register the bank's experts INDIVIDUALLY — one
        // block per expert, at its own file offset within the bank, under the same global
        // id the arena uses. That is what lets a routed miss read one expert instead of
        // faulting in the whole bank through the mapping.
        let host = self
            .moe_host
            .iter()
            .find(|&&(r, sb, _)| r == role && sb == stride_bytes)
            .and_then(|(_, _, h)| h.as_ref());
        let source_bytes =
            match host {
                Some(h) => {
                    let (base, len) = bytes.file_range().ok_or_else(|| {
                        anyhow!("MoE host tier: {name} was built at load and is in no file")
                    })?;
                    if len != stride_bytes * n_expert {
                        return Err(anyhow!(
                            "MoE host tier: {name}'s file range is {len} bytes, but the pool \
                             expects {n_expert} x {stride_bytes}"
                        ));
                    }
                    for e in 0..n_expert {
                        h.register(infr_core::blockio::BlockDesc {
                            id: layer_base + e as u32,
                            extents: vec![infr_core::blockio::BlockExtent {
                                offset: base + (e * stride_bytes) as u64,
                                len: stride_bytes,
                            }],
                        })
                        .map_err(|e| anyhow!("{e}"))?;
                    }
                    infr_vulkan::pager::ExpertBytes::Host
                }
                None => infr_vulkan::pager::ExpertBytes::Mmap(std::sync::Arc::new(bytes.clone())
                    as std::sync::Arc<dyn AsRef<[u8]> + Send + Sync>),
            };
        let source = infr_vulkan::pager::ExpertSource {
            bytes: source_bytes,
            stride_bytes,
            layer_base,
        };
        vk.register_paged_expert(role, buf_id, source, n_expert)
            .map_err(|e| anyhow!("{e}"))?;
        // Retain the layer's identities in the order they were registered, with the bytes
        // a resident promotion of this role takes, so the safe-point policy can ask for the
        // next un-promoted layer without scanning the tensor set (plan 14 Q).
        vk.note_paged_layer(l, buf_id, stride_bytes as u64 * n_expert as u64);
        Ok((placeholder, dt))
    }

    /// Upload an ordinary weight into its own buffer.
    fn upload_resident(
        &self,
        name: &str,
        tb: WBytes,
        dt: DType,
        numel: usize,
    ) -> AResult<(Box<dyn Buffer>, DType)> {
        let Self { vk, g, cfg, .. } = *self;
        // Ordinary (non-paged, non-streamed) weight. A RESIDENT stacked expert bank addresses ONE
        // per-expert slice at a time (the arena kernels index `arena + expert * stride`), exactly
        // like the paged path above — so its whole-bank element count may legitimately exceed 2^32
        // while each per-expert slice must not. This used to take the conservative WHOLE-tensor cap
        // because the flag-off resident id kernels did whole-bank u32 element math; those kernels
        // are gone (weights are u64 BDA-addressed only), so the slice cap is now correct. Every
        // non-expert weight is still one whole-tensor addressing unit.
        if moe_role_of(name).is_some() {
            let n_expert = cfg
                .moe
                .as_ref()
                .expect("an expert-bank tensor implies an MoE config")
                .n_expert
                .max(1);
            check_bda_element_cap(name, "per-expert slice", numel / n_expert)?;
        } else if chunk_covered_dense_tensor(name) {
            // lm_head / embedding tables (issue #77): read ONLY by chunk-covered dispatches (the
            // output projection's decode GEMV + Op::EmbedGather), which split a >= 2^32-element
            // tensor into output-row chunks at DISPATCH, so the whole-tensor element cap no longer
            // applies. `bda_weight_alloc`'s 4 GiB BYTE cap still bounds the single contiguous
            // allocation (this over-cap table must fit — a quantized 256k-vocab lm_head), and a
            // multi-row lm_head GEMM (MTP verify / all-position logits) is still caught loudly at
            // dispatch (the adapter's tiled-GEMM breach guard). Every OTHER dense tensor below
            // keeps the loud whole-tensor element cap.
            if let Some((in_f, out_f)) = dense_weight_dims(g, cfg, name, numel) {
                check_bda_dense_chunk_cap(name, dt, in_f, out_f, &vk.cfg().kernels.vulkan)?;
            }
        } else {
            check_bda_element_cap(name, "tensor", numel)?;
            if let Some((in_f, out_f)) = dense_weight_dims(g, cfg, name, numel) {
                check_bda_dense_chunk_cap(name, dt, in_f, out_f, &vk.cfg().kernels.vulkan)?;
            }
        }
        let bytes = tb.materialize();
        let padded = infr_vulkan::linear::pad_to_u32_align(&bytes);
        // alloc_uninit: the `upload` right below writes the buffer's FULL extent (it is sized to
        // exactly `padded.len()`), so the calloc contract's zero-fill is dead work — and an
        // expensive kind: on the device-local path it costs a `vkCmdFillBuffer` over the whole
        // model plus a submit + `queue_wait_idle` PER TENSOR, doubling the load's stall count.
        let buf = vk
            .alloc_uninit(padded.len(), BufferUsage::Weights)
            .map_err(|e| anyhow!("{e}"))?;
        vk.upload(buf.as_ref(), &padded)
            .map_err(|e| anyhow!("{e}"))?;
        drop(padded);
        drop(bytes);
        if let Some(r) = &self.releaser {
            r.release(name, tb);
        }
        Ok((buf, dt))
    }
}

/// Hands the mapped pages of weights that now live in VRAM back to the OS file cache
/// (`paging.release_uploaded`), on a thread of its own so the trim stays off the load's critical
/// path. Measured on Windows (2026-11-16): about 0.3 s for the 3.46 GB LFM3-1.7B F16 file
/// inline, against an 8 s load. Dropping it closes the queue and joins the thread, which by then
/// (the binder lives for the whole first generation) has long finished.
///
/// Only the resident upload path sends weights here: a paged or streamed weight is read through
/// the mapping again on every miss, so its pages are the pager's to keep. `Owned` bytes have
/// nothing to release: they are a load-time rewrite with no mapped form, and the source pages that
/// rewrite read are not tracked. A host reader that touches a released weight later (a CPU leg on
/// the same model, the host embedding gather) faults it back in once and keeps it until a later
/// binder for the same model uploads, and so releases, that weight again.
struct PageReleaser {
    tx: Option<std::sync::mpsc::Sender<(String, Vec<TensorBytes>)>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl PageReleaser {
    /// Start the release thread; if the OS refuses one, releases happen inline on the caller.
    fn new() -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<(String, Vec<TensorBytes>)>();
        match std::thread::Builder::new()
            .name("infr-release-mapped".into())
            .spawn(move || {
                for (name, views) in rx {
                    release_mapped_pages(&name, &views);
                }
            }) {
            Ok(thread) => Self {
                tx: Some(tx),
                thread: Some(thread),
            },
            Err(e) => {
                tracing::debug!("no thread for releasing mapped pages, releasing inline: {e}");
                Self {
                    tx: None,
                    thread: None,
                }
            }
        }
    }

    /// Queue `tb`'s mapped views for release (or release them now, without a thread).
    fn release(&self, name: &str, tb: WBytes) {
        let views = match tb {
            WBytes::Mmap(t) => vec![t],
            WBytes::Concat(parts) => parts,
            WBytes::Owned(_) => return,
        };
        match &self.tx {
            // A send fails only once the thread is gone, which takes a panic in it; the views come
            // back in the error and are released here instead.
            Some(tx) => {
                if let Err(std::sync::mpsc::SendError((name, views))) =
                    tx.send((name.to_owned(), views))
                {
                    release_mapped_pages(&name, &views);
                }
            }
            None => release_mapped_pages(name, &views),
        }
    }
}

impl Drop for PageReleaser {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(t) = self.thread.take() {
            if t.join().is_err() {
                tracing::warn!("the mapped-page release thread panicked");
            }
        }
    }
}

/// Release one weight's mapped views (see [`PageReleaser`]). A release that fails costs host
/// memory, never correctness, so it is logged rather than failing the load; an unsupported
/// platform is logged once per weight at debug level.
fn release_mapped_pages(name: &str, views: &[TensorBytes]) {
    for v in views {
        match v.release_resident() {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::Unsupported => {
                tracing::debug!("{name}: mapped pages kept resident: {e}");
                return;
            }
            Err(e) => {
                tracing::warn!("{name}: releasing its mapped pages after the upload failed: {e}");
                return;
            }
        }
    }
}
