//! A KV cache that spills to system RAM: the split, the refusals and the re-clamp.

use super::*;

/// The device memory a spilled cache leaves free for what the run allocates after it, term by
/// term ([`kv_spill_reserve_terms`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvSpillReserve {
    /// The activation reserve the fit prices ([`dense_act_reserve_with_kv`]).
    pub(crate) activations: u64,
    /// The layer-major prefill's residual stream, where placement prices one
    /// ([`layer_major_act_bytes`]).
    pub(crate) layer_major: u64,
    /// The snapshot's `memory.post_kv_reserve_mib` (`DeviceMemory::post_kv_reserve`).
    pub(crate) driver: u64,
    /// The user's extra margin (`kv.overflow_reserve_mib`, [`infr_core::budget::reserve_bytes`]).
    pub(crate) margin: u64,
}

impl KvSpillReserve {
    pub(crate) fn total(&self) -> u64 {
        self.activations
            .saturating_add(self.layer_major)
            .saturating_add(self.driver)
            .saturating_add(self.margin)
    }
}

/// The terms of [`kv_spill_reserve`] at window `ctx` and prefill chunk `ubatch`, for a session
/// whose weights stream (`streamed`) or not. The layer-major term is the one placement prices: on
/// a streamed session unless `paging.layer_major` is off, on a resident one only when it is forced
/// on.
pub fn kv_spill_reserve_terms(
    cfg: &Config,
    ec: &EngineConfig,
    ctx: usize,
    ubatch: usize,
    streamed: bool,
    post_kv_reserve: u64,
) -> KvSpillReserve {
    let layer_major = session_layer_major_bytes(cfg, ec, ctx, ubatch, streamed);
    let (k_fmt, v_fmt) = kv_fit_fmts(cfg, ec);
    let ring = kv_ring_for(cfg, ec, k_fmt, v_fmt);
    KvSpillReserve {
        activations: dense_act_reserve_with_kv(cfg, ctx, ubatch, ring, k_fmt, v_fmt),
        layer_major,
        driver: post_kv_reserve,
        margin: infr_core::budget::reserve_bytes(ec.kv.overflow_reserve_mib),
    }
}

/// The device memory a spilled cache leaves free for what the run allocates after it
/// ([`kv_spill_reserve_terms`], summed). The one figure placement's spill rung, the re-clamp
/// after the load and the backend's KV placement (`DeviceMemory::set_kv_spill_reserve`) hold back
/// for a spill.
pub fn kv_spill_reserve(
    cfg: &Config,
    ec: &EngineConfig,
    ctx: usize,
    ubatch: usize,
    streamed: bool,
    post_kv_reserve: u64,
) -> u64 {
    kv_spill_reserve_terms(cfg, ec, ctx, ubatch, streamed, post_kv_reserve).total()
}

/// The prefill chunk a spilled session runs at: the one the user pinned (`INFR_UBATCH`), else the
/// shortest [`ubatch_candidates`] allows. A spilled cache already gave up device memory, and a
/// shorter chunk shrinks the activations it must leave room for, so it takes the cheapest height
/// prefill can run at rather than the one placement would pick for a resident cache.
pub fn spill_ubatch(ec: &EngineConfig) -> usize {
    if user_pinned_ubatch(ec) {
        ubatch_rows(ec)
    } else {
        ubatch_candidates(ec)
            .into_iter()
            .min()
            .expect("ubatch_candidates is never empty")
    }
}

/// How a spilled KV cache divides between device memory and system RAM, in bytes, each buffer at
/// what the device commits for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvSplit {
    pub(crate) vram: u64,
    pub(crate) host: u64,
}

/// How `n_slots` caches of `ctx` tokens divide under `kv.overflow` when `room` bytes of device
/// memory are free before the first buffer, `reserve` ([`kv_spill_reserve`]) must stay free and
/// `cap` ([`kv_spill_cap`]) bounds what the cache places in device memory:
/// every buffer of [`kv_slot_allocs`], slot after slot, in the order the runner allocates them,
/// through the backend's own placement rule ([`infr_core::budget::kv_vram_bytes`]), which keeps one
/// more buffer's commitment free past the reserve (the placement's granularity). The one answer to
/// "how much of this cache goes to VRAM" for the fit before the load, placement and the re-clamp
/// after it, each passing the room as it knows it; the allocation applies the same rule to the
/// live budget, buffer by buffer.
///
/// The recurrent-state snapshots come last, as in [`kv_slot_allocs`], priced against the room the
/// init buffers leave. A slot allocates them on first use, during its first generation rather than
/// at its cold init, when the run's activations may hold part of that room: a snapshot this prices
/// in device memory can land in system RAM, never the other way (the reserve it must leave is the
/// same either way).
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is an independent term of the memory budget"
)]
pub fn kv_spill_split(
    cfg: &Config,
    ctx: usize,
    ring: bool,
    ubatch: usize,
    align: KvAlign,
    k_fmt: DType,
    v_fmt: DType,
    n_slots: usize,
    room: u64,
    reserve: u64,
    cap: Option<u64>,
) -> KvSplit {
    let buffers = || {
        (0..n_slots.max(1)).flat_map(move |_| {
            kv_slot_allocs(cfg, ctx, ring, ubatch, align.rows, k_fmt, v_fmt)
                .flat_map(|(k, v)| [k, v])
                .map(move |b| (b as u64, align.commit.committed(b as u64)))
        })
    };
    let vram = infr_core::budget::kv_vram_bytes(buffers(), room, reserve, cap);
    KvSplit {
        vram,
        host: buffers().map(|(_, c)| c).sum::<u64>() - vram,
    }
}

/// The diagnostic cap `kv.overflow_vram_mib` puts on a spilled cache's device memory
/// ([`infr_core::budget::kv_overflow_vram_cap`]), which the allocation applies: every split passes it.
pub fn kv_spill_cap(ec: &EngineConfig) -> Option<u64> {
    infr_core::budget::kv_overflow_vram_cap(ec)
}

/// Refuse a spilled cache whose run cannot keep its reserve: `Err`, with the terms, when the
/// `room` a session's weights leave allocatable is under what the run needs of it beside a cache
/// kept wholly in system RAM (`terms`, [`kv_spill_reserve_terms`] at `ubatch`). `room_is` says
/// when the room was read ("after its weights are resident" for the measured one, the pre-load
/// estimate's wording before the load), so the refusal before the load is the one the re-clamp
/// would give after it.
pub fn refuse_spill_short_of_reserve(
    ctx: usize,
    ubatch: usize,
    room: u64,
    terms: &KvSpillReserve,
    room_is: &str,
) -> AResult<()> {
    let reserve = terms.total();
    if room >= reserve {
        return Ok(());
    }
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    Err(anyhow!(
        "context {ctx} cannot be served on this device even with its KV cache in system RAM: \
         {room_is} the device reports {:.2} GiB allocatable, and the run needs {:.2} GiB of it \
         after the cache ({:.2} GiB of activations at a {ubatch}-row chunk, {:.2} GiB of \
         layer-major prefill, {:.2} GiB held for the driver's own later allocations, {:.2} GiB of \
         kv.overflow_reserve_mib), {:.2} GiB more than is left. Free device memory held by other \
         applications, ask for a smaller window (--ctx N / INFR_CTX=N), run on the CPU backend \
         (INFR_DEV=cpu), or use a smaller quant of the model. A quantized cache cannot help: \
         the cache is already wholly in system RAM and this is the room the rest of the run \
         needs.",
        gib(room),
        gib(reserve),
        gib(terms.activations),
        gib(terms.layer_major),
        gib(terms.driver),
        gib(terms.margin),
        gib(reserve - room),
    ))
}

/// The device room a load that holds `held_weights` and `held_staging` leaves `n_slots` caches and
/// the run, on a device with `alloc_room` allocatable: the figure the pre-load spill checks read,
/// the split ([`spill_split_held`]) and the reserve refusal alike.
#[cfg(any(test, not(target_os = "macos")))]
pub fn spill_room_held(
    cfg: &Config,
    alloc_room: u64,
    held_weights: u64,
    held_staging: u64,
    n_slots: usize,
) -> u64 {
    alloc_room.saturating_sub(
        held_weights
            .saturating_add(held_staging)
            .saturating_add(extra_slot_logits_rows(cfg, n_slots)),
    )
}

/// The pre-load spill check's split for a load that holds `held_weights` and `held_staging` beside
/// `n_slots` caches of `ctx` tokens on a device with `alloc_room` allocatable, where `streamed` is
/// a load whose per-layer weights stream: the reserve then holds the layer-major prefill's residual
/// stream ([`kv_spill_reserve`] at `streamed`), exactly as the post-load re-clamp prices it
/// (`Backend::dense_paged`). The split the pre-load `kv.overflow` check
/// (`SeamModel::refuse_unhostable_ctx`) hands the host check.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is an independent term of the memory budget"
)]
#[cfg(any(test, not(target_os = "macos")))]
pub fn spill_split_held(
    cfg: &Config,
    ec: &EngineConfig,
    ctx: usize,
    n_slots: usize,
    align: KvAlign,
    k_fmt: DType,
    v_fmt: DType,
    alloc_room: u64,
    held_weights: u64,
    held_staging: u64,
    streamed: bool,
    post_kv_reserve: u64,
) -> KvSplit {
    let ubatch = spill_ubatch(ec);
    kv_spill_split(
        cfg,
        ctx,
        placement_ring(cfg, ec, k_fmt, v_fmt),
        ubatch,
        align,
        k_fmt,
        v_fmt,
        n_slots,
        spill_room_held(cfg, alloc_room, held_weights, held_staging, n_slots),
        kv_spill_reserve(cfg, ec, ctx, ubatch, streamed, post_kv_reserve),
        kv_spill_cap(ec),
    )
}

/// Refuse a spilled cache whose system-RAM part does not fit the host: `Err`, naming the sizes,
/// when `split.host` exceeds what the host can spare a run of `host_free`, the memory it reports
/// it could commit ([`infr_core::hostmem::available_bytes`]; `None` where it cannot say, which
/// refuses nothing). The spilled buffers are anonymous memory the OS cannot reclaim, so they take
/// the headroom the repo's host arenas leave ([`infr_core::hostmem::spare_bytes`]), after
/// `committed`: what the run already holds there that the probe does not see, the weight-streaming
/// host tier ([`host_tier_bytes`]).
#[cfg(any(test, not(target_os = "macos")))]
pub fn refuse_unhostable_kv(
    ctx: usize,
    split: KvSplit,
    host_free: Option<u64>,
    committed: u64,
    k_fmt: DType,
    v_fmt: DType,
) -> AResult<()> {
    refuse_unpriced_kv(ctx, split, host_free, committed, 0, k_fmt, v_fmt)
}

/// [`refuse_unhostable_kv`] for a cache of which `priced` bytes of the system-RAM part were already
/// checked beside the host tier against an earlier reading of host memory (placement's,
/// [`kv_spill_priced`]): those bytes are not checked again on `host_free`, a later reading that
/// may have moved, only counted as held; what the cache spills beyond them is checked against it.
/// The priced bytes are not allocated yet when this runs, so the later reading still holds them.
pub fn refuse_unpriced_kv(
    ctx: usize,
    split: KvSplit,
    host_free: Option<u64>,
    committed: u64,
    priced: u64,
    k_fmt: DType,
    v_fmt: DType,
) -> AResult<()> {
    let Some(free) = host_free else {
        return Ok(());
    };
    let credited = split.host.min(priced);
    let unpriced = split.host - credited;
    let held = committed.saturating_add(credited);
    let spare = infr_core::hostmem::spare_bytes(free, held);
    if unpriced <= spare {
        return Ok(());
    }
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let beyond = if credited > 0 {
        format!(
            " ({:.2} GiB of it was priced beside the host tier before the load; this is the \
             {:.2} GiB beyond that)",
            gib(credited),
            gib(unpriced)
        )
    } else {
        String::new()
    };
    let priced_held = if credited > 0 {
        format!(
            ", the {:.2} GiB of it priced before the load",
            gib(credited)
        )
    } else {
        String::new()
    };
    Err(anyhow!(
        "context {ctx} cannot be served even with its KV cache spilled to system RAM: \
         {:.2} GiB of its {k_fmt:?}/{v_fmt:?} cache does not fit the device \
         ({:.2} GiB does){beyond}, and of the {:.2} GiB the host reports it could commit, {:.2} \
         GiB is left for it after the {:.2} GiB the weights' host tier takes{priced_held} and the \
         {:.2} GiB kept for the rest of the machine. Ask for a smaller window (--ctx N / \
         INFR_CTX=N), use an explicit q8_0 cache (INFR_KV_TYPE_K=q8_0 INFR_KV_TYPE_V=q8_0), run on \
         the CPU backend (INFR_DEV=cpu), {}or free host memory.",
        gib(split.host),
        gib(split.vram),
        gib(free),
        gib(spare),
        gib(committed),
        gib(free.saturating_sub(held).saturating_sub(spare)),
        if committed > 0 {
            "lower the weights' host tier (INFR_DRAM_CACHE / paging.dram), "
        } else {
            ""
        },
    ))
}

/// The host-memory check for the `n_forks` slots an engine forks off `slot` once its cold init has
/// placed it (`ParallelSeam::init_slots`), taken before the first fork is allocated: under an
/// armed spill, every fork goes through the backend's placement past the reserve the cold init
/// left set, so the part of the `n_forks` caches that would spill
/// ([`kv_spill_split`] against the room the device reports now) must fit what the host can spare
/// ([`refuse_unhostable_kv`]). Nothing to check on a backend that does not spill or cannot report
/// a room. The diagnostic cap is counted from the first fork, where the allocation counts what
/// `slot` already placed against it too, so under the cap this prices the forks' host part low.
#[cfg(not(target_os = "macos"))]
pub fn refuse_unhostable_forks(
    be: &dyn Backend,
    cfg: &Config,
    ec: &EngineConfig,
    slot: &SeamKv,
    n_forks: usize,
) -> AResult<()> {
    let cache = ForkSource {
        ctx: slot.max_ctx,
        ubatch: slot.ubatch,
        ring: slot.kv_ring,
        k_fmt: slot.k_fmt,
        v_fmt: slot.v_fmt,
    };
    refuse_unhostable_forks_with_host(
        be,
        cfg,
        ec,
        cache,
        n_forks,
        infr_core::hostmem::available_bytes,
    )
}

/// What a fork copies of the slot it forks from: the shape of one KV cache.
#[cfg(not(target_os = "macos"))]
#[derive(Clone, Copy)]
pub(super) struct ForkSource {
    pub(super) ctx: usize,
    pub(super) ubatch: usize,
    pub(super) ring: bool,
    pub(super) k_fmt: DType,
    pub(super) v_fmt: DType,
}

/// [`refuse_unhostable_forks`] against a stated `host_free` (what
/// [`infr_core::hostmem::available_bytes`] reports) and the cache shape of the slot, rather than
/// the machine's own reading and a live slot, so a test of the forks' host check depends on
/// neither. `host_free` is called once, after the checks that return early and after the backend
/// gave back what it holds, where the function read it before the split: a release frees
/// host-visible blocks too, so a reading taken earlier would miss them.
#[cfg(not(target_os = "macos"))]
pub(super) fn refuse_unhostable_forks_with_host(
    be: &dyn Backend,
    cfg: &Config,
    ec: &EngineConfig,
    slot: ForkSource,
    n_forks: usize,
    host_free: impl FnOnce() -> Option<u64>,
) -> AResult<()> {
    if n_forks == 0 {
        return Ok(());
    }
    let Some(memory) = be.memory().filter(|memory| memory.kv_spill_armed()) else {
        return Ok(());
    };
    // The forks are placed by the same placement, which gives back what the backend holds first.
    let (room, reclaimable) = placement_room(memory, true);
    let room = room.saturating_add(reclaimable);
    let reserve = kv_spill_reserve(
        cfg,
        ec,
        slot.ctx,
        slot.ubatch,
        be.dense_paged(),
        memory.post_kv_reserve(),
    );
    let split = kv_spill_split(
        cfg,
        slot.ctx,
        slot.ring,
        slot.ubatch,
        KvAlign::of(be),
        slot.k_fmt,
        slot.v_fmt,
        n_forks,
        // Each fork's decode logits row lands beside its cache: the reserve prices one row, the
        // cold slot's, which is already allocated.
        room.saturating_sub(n_forks as u64 * logits_row_bytes(cfg)),
        reserve,
        kv_spill_cap(ec),
    );
    refuse_unhostable_kv(
        slot.ctx,
        split,
        host_free(),
        host_tier_bytes(),
        slot.k_fmt,
        slot.v_fmt,
    )
}

/// What [`reclamp_ctx_to_live_room`] settled on: the window and formats to allocate, and whether
/// the cache is spilled (the ladder's `Spill` rung), so the runner holds the spill reserve back
/// from this cache's own buffers only when it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveCtx {
    pub(crate) ctx: usize,
    pub(crate) k_fmt: DType,
    pub(crate) v_fmt: DType,
    pub(crate) spilled: bool,
}

/// Re-decide the session's context against what the device says is LEFT, now that the weights are
/// resident — the runner's cold init calls this between the weight upload and the KV allocation,
/// after it has ended the weight-load scope, so the upload staging ring is freed and not counted.
///
/// **Why this exists at all.** Every pre-load estimate of "will this fit?" has to model the weight
/// bytes. The fit before the load prices the arena's block rounding as a lower bound
/// ([`weight_arena_floor`]), a proportional allowance for first-fit tails and driver memory
/// ([`with_preload_weight_overhead`]), and the upload staging past the reserve
/// ([`staging_past_reserve`]), but the true tails and driver memory vary by model and driver (the
/// arena's tails alone were measured at **+2.20%** of the footprint on gemma-4-31B UD-Q5_K_XL
/// (481 MiB), +2.43% on gemma-3-12b and +1.16% on Qwen3-14B Q4_K_M). At THIS point none of that
/// has to be modelled: the weights, the tails and the driver's memory so far are all allocated,
/// and the staging freed, so the live budget query prices them exactly. What remains predicted is
/// the activation reserve ([`dense_act_reserve_with_kv`]) and the device's post-KV reserve
/// (`DeviceMemory::post_kv_reserve`).
///
/// **Only ever shrinks**, only a context the SESSION chose, and never below the minimum
/// ([`post_load_ctx`] has the rule): a window that would fall below it is spilled at the minimum
/// under `kv.overflow`, else refused with the numbers. The KV format is never lowered here: the
/// formats come back as given. A user-pinned `--ctx`/`INFR_CTX` is documented as taken verbatim
/// (never clamped), so it is warned about and honored — [`refuse_unallocatable_kv`] refuses one
/// whose KV cache alone cannot land, and the alloc-time VRAM guard stays the backstop for the
/// rest. Returns the window and formats unchanged on a backend with no budget to report
/// (`Backend::memory` → `None`: CPU, Metal today).
///
/// Also picks the prefill chunk for resident dense loads on a live budget (whose pre-load
/// placement leaves the chunk unpinned, including pure recurrent-state models; drivers without
/// `VK_EXT_memory_budget` keep their pre-load pin) and may LOWER a previously pinned chunk
/// ([`repin_ubatch_lower`]) when a shorter one serves the window or serves more context — with the
/// weight bytes and post-load room known.
pub fn reclamp_ctx_to_live_room(
    be: &dyn Backend,
    cfg: &Config,
    ec: &EngineConfig,
    want_ctx: usize,
    k_fmt: DType,
    v_fmt: DType,
) -> AResult<LiveCtx> {
    let host_free = infr_core::hostmem::available_bytes();
    reclamp_ctx_with_host(be, cfg, ec, want_ctx, k_fmt, v_fmt, host_free)
}

/// [`reclamp_ctx_to_live_room`] against a stated `host_free` (what
/// [`infr_core::hostmem::available_bytes`] reports) rather than the machine's own reading, so a
/// test of the spill's host check does not depend on the memory of the machine it runs on.
pub(super) fn reclamp_ctx_with_host(
    be: &dyn Backend,
    cfg: &Config,
    ec: &EngineConfig,
    want_ctx: usize,
    k_fmt: DType,
    v_fmt: DType,
    host_free: Option<u64>,
) -> AResult<LiveCtx> {
    let served = |ctx: usize, k_fmt: DType, v_fmt: DType| LiveCtx {
        ctx,
        k_fmt,
        v_fmt,
        spilled: false,
    };
    let Some(memory) = be.memory() else {
        return Ok(served(want_ctx, k_fmt, v_fmt));
    };
    let room = memory.alloc_room();
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    // The device's own reserve for what it commits after this cache (`memory.post_kv_reserve_mib`
    // on the snapshot), read once and held back from every budget and message below.
    let post_kv_reserve = memory.post_kv_reserve();
    let budget = room.saturating_sub(post_kv_reserve);
    let align = KvAlign::of(be);
    // Walk the chunk ladder HERE against the measured room, pricing each rung on its own: a
    // shorter chunk shrinks both the activation reserve and the SWA ring, so it buys context (or
    // lets a resident dense session keep a taller chunk when the driver reports more room after
    // weights upload). Resident dense loads on a live budget arrive unpinned (drivers without
    // VK_EXT_memory_budget keep their pre-load pin because post-load alloc_room does not subtract
    // uploaded weights); streamed and MoE loads arrive at whatever chunk their pre-load placement
    // pinned and may still be lowered here when a shorter rung serves more context (measured on
    // gemma-4-31B: 10 440 tokens at 256 rows against 15 440 at 128). Tallest-first, so a rung is
    // only lowered when the taller one cannot serve the window.
    let cands = ubatch_candidates(ec);
    // MoE: the pager's arenas are already allocated by the binder at this point, so the live room
    // has them netted out; the dense reserve is what an MoE forward's activations need beside
    // them.
    //
    // The fit prices a session the same whether or not its cache can spill (`kv.overflow` only
    // decides what happens to a window that does not fit), so arming the spill changes no window
    // served whole; a spilled one is held to the spill reserve below.
    let spill = memory.kv_spill_armed();
    let streamed = be.dense_paged();
    let at = |ub: usize, k: DType, v: DType| {
        kv_fit_ctx_in_budget_for(cfg, ec, budget, &[ub], align, k, v, streamed)
    };
    // The tallest rung that serves the whole window, else the rung that serves the most of it:
    // `(chunk, fit)` for one format pair, or `None` for a pure recurrent-state arch, which has no
    // per-token KV to size.
    let walk = |k: DType, v: DType| -> Option<(usize, usize)> {
        at(cands[0], k, v)?;
        let fits = || cands.iter().map(|&ub| (ub, at(ub, k, v).unwrap_or(0)));
        Some(fits().find(|&(_, fit)| fit >= want_ctx).unwrap_or_else(|| {
            fits()
                .max_by_key(|&(ub, fit)| (fit, ub))
                .expect("ubatch_candidates is never empty")
        }))
    };
    let before_ubatch = ubatch_rows(ec);
    let lower_ubatch = |chunk: usize, warn_fits_budget: Option<bool>| -> usize {
        if chunk < before_ubatch {
            repin_ubatch_lower(chunk);
        }
        let ubatch = ubatch_rows(ec);
        if let Some(fits_budget) = warn_fits_budget
            && let Some(msg) = lowered_chunk_warning(
                cfg,
                streamed,
                before_ubatch,
                ubatch,
                want_ctx,
                room,
                fits_budget,
            )
        {
            tracing::warn!(
                requested_ctx = want_ctx,
                ubatch,
                previous_ubatch = before_ubatch,
                "{msg}"
            );
        }
        ubatch
    };
    let ring = placement_ring(cfg, ec, k_fmt, v_fmt);
    let Some((chunk, fit)) = walk(k_fmt, v_fmt) else {
        // A pure recurrent-state arch has no per-token KV cache to size (`walk` returns `None`),
        // but its activation reserve (plus any fixed recurrent-state buffers) still depends on the
        // prefill chunk height. Pick the tallest rung whose reserve fits `budget`, applying the
        // same post-load rule as every other resident dense load.
        let need_at = |ub: usize| {
            kv_bytes_estimate_fmt(cfg, want_ctx, ring, ub, align, k_fmt, v_fmt)
                .saturating_add(dense_act_reserve_with_kv(
                    cfg, want_ctx, ub, ring, k_fmt, v_fmt,
                ))
                .saturating_add(session_layer_major_bytes(cfg, ec, want_ctx, ub, streamed))
        };
        let (chunk, fits_budget) = match cands.iter().copied().find(|&ub| need_at(ub) <= budget) {
            Some(ub) => (ub, true),
            None => (
                *cands.last().expect("ubatch_candidates is never empty"),
                false,
            ),
        };
        lower_ubatch(chunk, Some(fits_budget));
        return Ok(served(want_ctx, k_fmt, v_fmt));
    };
    let explicit = ec.device.ctx.is_some();
    let decision = post_load_ctx(want_ctx, explicit, spill, fit);
    // The chunk the chosen cache was priced at. Lowered BEFORE the KV buffers are sized: the ring
    // is `window + chunk` rows, and the reserve the fit was priced with is that height's.
    let chunk = match decision {
        // Nothing fits at any height, so the walk's pick says nothing: a spilled session runs at
        // its own chunk, and its reserve is priced there.
        CtxRung::Spill(_) => spill_ubatch(ec),
        _ => chunk,
    };
    let warn_fits_budget =
        matches!(decision, CtxRung::Serve(ctx) if ctx == want_ctx && fit >= want_ctx)
            .then_some(true);
    let ubatch = lower_ubatch(chunk, warn_fits_budget);
    tracing::debug!(
        room_bytes = room,
        post_kv_reserve_bytes = post_kv_reserve,
        act_reserve_bytes = dense_act_reserve_with_kv(cfg, fit, ubatch, ring, k_fmt, v_fmt)
            + session_layer_major_bytes(cfg, ec, fit, ubatch, streamed),
        kv_bytes = kv_bytes_estimate_fmt(cfg, fit, ring, ubatch, align, k_fmt, v_fmt),
        ubatch,
        want_ctx,
        fit,
        ?decision,
        "ctx fit against the live device room"
    );
    match decision {
        CtxRung::Serve(ctx) if ctx == want_ctx => {
            if fit < want_ctx {
                tracing::warn!(
                    requested_ctx = want_ctx,
                    fits_ctx = fit,
                    "ctx: only {fit} tokens fit the {:.2} GiB the device reports free after the \
                     weights, but the context was set explicitly — honoring it. The allocation \
                     guard will fail this session if it really does not fit; lower INFR_CTX/--ctx \
                     to pick a window that does.",
                    gib(room),
                );
            }
            Ok(served(want_ctx, k_fmt, v_fmt))
        }
        CtxRung::Serve(ctx) => {
            tracing::warn!(
                requested_ctx = want_ctx,
                fits_ctx = ctx,
                "ctx clamp (measured): {want_ctx} -> {ctx} tokens against the {:.2} GiB the device \
                 reports free after the weights are resident (KV {:.2} GiB + activation reserve \
                 {:.2} GiB at a {ubatch}-row chunk, minus {:.2} GiB held for the driver's own \
                 later allocations) — the pre-load estimate prices the weights' arena and staging \
                 but not the driver's own memory; set INFR_CTX to override",
                gib(room),
                gib(kv_bytes_estimate_fmt(
                    cfg, ctx, ring, ubatch, align, k_fmt, v_fmt
                )),
                gib(
                    dense_act_reserve_with_kv(cfg, ctx, ubatch, ring, k_fmt, v_fmt)
                        + session_layer_major_bytes(cfg, ec, ctx, ubatch, streamed)
                ),
                gib(post_kv_reserve),
            );
            Ok(served(ctx, k_fmt, v_fmt))
        }
        CtxRung::Spill(ctx) => {
            let terms = kv_spill_reserve_terms(cfg, ec, ctx, ubatch, streamed, post_kv_reserve);
            let reserve = terms.total();
            // The split is priced from the room the placement allocates from, read after the
            // backend gives back what it holds (`placement_room`); the window served above keeps
            // the guard's room, as the fit before the load does, and so does the reserve check
            // below.
            let (placed_room, reclaimable) = placement_room(memory, true);
            let split = kv_spill_split(
                cfg,
                ctx,
                ring,
                ubatch,
                align,
                k_fmt,
                v_fmt,
                1,
                placed_room.saturating_add(reclaimable),
                reserve,
                kv_spill_cap(ec),
            );
            // The room measured, not estimated: a spilled cache can give the run nothing, so the
            // weights (and on a streamed session the arenas) must have left the reserve itself.
            // Placement admitted the session against a lower bound on the weights' arena, so it
            // can land short; refuse it here, before a KV buffer is allocated, rather than have
            // an activation refused mid-forward.
            refuse_spill_short_of_reserve(
                ctx,
                ubatch,
                room,
                &terms,
                "after its weights are resident",
            )?;
            refuse_unpriced_kv(
                ctx,
                split,
                host_free,
                host_tier_bytes(),
                kv_spill_priced(),
                k_fmt,
                v_fmt,
            )?;
            tracing::warn!(
                requested_ctx = want_ctx,
                fits_ctx = fit,
                ubatch,
                kv_vram_bytes = split.vram,
                kv_host_bytes = split.host,
                kv_snapshot_bytes = (0..cfg.n_layer)
                    .filter_map(|l| kv_recurrent_alloc_bytes(cfg, l))
                    .map(|(k, v)| (k + v) as u64)
                    .sum::<u64>(),
                "ctx overflow (measured): only {fit} tokens fit the {:.2} GiB the device reports \
                 free after the weights; keeping a {ctx}-token context with {:.2} GiB of its KV \
                 cache in VRAM and {:.2} GiB in system RAM, leaving {:.2} GiB free for the \
                 activations (at a {ubatch}-row chunk) and the driver's own later allocations (a \
                 recurrent-state snapshot is priced last and placed when first taken, which can \
                 move it to system RAM). Decode reads the host part of the cache over PCIe, which \
                 is slower; INFR_KV_OVERFLOW=0 turns the spill off",
                gib(room),
                gib(split.vram),
                gib(split.host),
                gib(reserve),
            );
            Ok(LiveCtx {
                ctx,
                k_fmt,
                v_fmt,
                spilled: true,
            })
        }
        CtxRung::Refuse => {
            let floor = want_ctx.min(MIN_SESSION_CTX);
            let kv = kv_bytes_estimate_fmt(cfg, floor, ring, ubatch, align, k_fmt, v_fmt);
            let act = dense_act_reserve_with_kv(cfg, floor, ubatch, ring, k_fmt, v_fmt)
                .saturating_add(session_layer_major_bytes(cfg, ec, floor, ubatch, streamed));
            let need = kv + act + post_kv_reserve;
            Err(anyhow!(
                "this model does not fit the device's free memory: after its weights are resident \
                 the device reports {:.2} GiB allocatable, and the smallest usable context, \
                 {floor} tokens, needs {:.2} GiB ({:.2} GiB of {k_fmt:?}/{v_fmt:?} KV cache, \
                 {:.2} GiB of activations at a {ubatch}-row chunk, and {:.2} GiB held for the \
                 driver's own later allocations), {:.2} GiB more than is left. What fits: {fit} \
                 tokens in {k_fmt:?}/{v_fmt:?}. Free device memory held by other applications, \
                 ask for a smaller window (--ctx N / INFR_CTX=N), use an explicit q8_0 cache \
                 (INFR_KV_TYPE_K=q8_0 INFR_KV_TYPE_V=q8_0), run on the CPU backend \
                 (INFR_DEV=cpu), cap the expert cache (INFR_CACHE / paging.cache), or use a \
                 smaller quant of the model. The KV cache could not be spilled to system RAM \
                 here: kv.overflow (INFR_KV_OVERFLOW) is on by default, so it was turned off, or \
                 this device cannot spill (unified memory, or no VK_EXT_memory_budget).",
                gib(room),
                gib(need),
                gib(kv),
                gib(act),
                gib(post_kv_reserve),
                gib(need.saturating_sub(room)),
            ))
        }
    }
}

/// What a session's window becomes against the room it is fitted to, from the fits alone: the
/// answer of the fit before the load ([`post_load_ctx`]) and of the post-load re-clamp
/// ([`post_load_ctx`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CtxRung {
    /// Serve this many tokens in the session's formats: the window asked for when it fits or was
    /// set explicitly, else the largest that fits.
    Serve(usize),
    /// Keep this many tokens with the part of the cache that does not fit placed in system RAM
    /// (`kv.overflow`): the window a user set, or the minimum of one the session chose.
    Spill(usize),
    /// Nothing at or above the minimum fits.
    Refuse,
}

/// Whether the default context's resident rung (`resident`) cannot stand, so a footprint that
/// pages experts or streams layers is tried instead: a refusal, or a spill the room or the host
/// refuses (`resident_spill_refused`). A window served and a spill that passes both checks are
/// kept: decode re-reads every streamed weight on each token, where a spill costs PCIe in
/// proportion to depth.
#[cfg(not(target_os = "macos"))]
pub fn retake_needed(resident: CtxRung, resident_spill_refused: bool) -> bool {
    match resident {
        CtxRung::Serve(_) => false,
        CtxRung::Spill(_) => resident_spill_refused,
        CtxRung::Refuse => true,
    }
}

/// Whether the rung of the paged or streamed footprint (`retaken`) is taken: a window served, or a
/// spill that passes the room and host checks at that footprint (`retaken_spill_refused` is false),
/// the binder's "weights streamed, KV spilled" tier. A refusal, or a spill refused at the lighter
/// footprint too, is not.
#[cfg(not(target_os = "macos"))]
pub fn adopt_retake(retaken: CtxRung, retaken_spill_refused: bool) -> bool {
    match retaken {
        CtxRung::Serve(_) => true,
        CtxRung::Spill(_) => !retaken_spill_refused,
        CtxRung::Refuse => false,
    }
}

/// The rule the fit before the load and the re-clamp after the weights are resident both apply to a
/// session's window, given `fit`, the largest window the session's formats hold per cache;
/// `overflow` is whether the cache can spill (`DeviceMemory::kv_spill_armed`). It is this
/// ladder, in order:
///
/// 1. A window that fits is served as asked.
/// 2. One the user set (`explicit`) is never cut: under `kv.overflow` it is kept with the cache
///    spilled, else served as asked, where `refuse_unallocatable_kv` refuses one whose cache cannot
///    land at all.
/// 3. One the session chose is cut to the fit, never below the minimum (`MIN_SESSION_CTX`, or the
///    window itself when it asked for less); below it `kv.overflow` keeps the minimum with the
///    cache spilled, else it is refused.
///
/// The KV format is never lowered on the way: a cache that does not fit in the session's formats is
/// spilled or refused, and only a user-set `INFR_KV_TYPE_K/V` makes it q8_0. So `kv.overflow`
/// spills a session-chosen window only when nothing usable fits VRAM: the clamp comes first.
/// The two sides agree whenever their fits do, so whatever the fit before the load serves, the
/// re-clamp keeps for the same room.
pub fn post_load_ctx(want: usize, explicit: bool, overflow: bool, fit: usize) -> CtxRung {
    if fit >= want {
        return CtxRung::Serve(want);
    }
    if explicit {
        return if overflow {
            CtxRung::Spill(want)
        } else {
            CtxRung::Serve(want)
        };
    }
    let floor = want.min(MIN_SESSION_CTX);
    if fit >= floor {
        CtxRung::Serve(fit)
    } else if overflow {
        CtxRung::Spill(floor)
    } else {
        CtxRung::Refuse
    }
}

/// The warning emitted when [`reclamp_ctx_to_live_room`] lowers the prefill chunk for a resident
/// dense session that still serves its requested context whole: `None` when the chunk was not
/// lowered, or when the session is streamed or MoE (those paths were already silent here and may
/// arrive with a pre-load pin rather than the default chunk).
fn lowered_chunk_warning(
    cfg: &Config,
    streamed: bool,
    before_ubatch: usize,
    ubatch: usize,
    want_ctx: usize,
    room: u64,
    fits_budget: bool,
) -> Option<String> {
    if streamed || cfg.moe.is_some() || ubatch >= before_ubatch {
        return None;
    }
    let gib = room as f64 / (1u64 << 30) as f64;
    let rows = ubatch.min(want_ctx);
    if fits_budget {
        Some(format!(
            "dense placement (measured): resident with a {rows}-row prefill chunk (lowered from \
             {before_ubatch} rows to fit the {gib:.2} GiB the device reports free after the \
             weights); set INFR_UBATCH to override",
        ))
    } else {
        Some(format!(
            "dense placement (measured): resident with a {rows}-row prefill chunk (lowered from \
             {before_ubatch} rows to the shortest chunk; even that exceeds the {gib:.2} GiB the \
             device reports free after the weights); set INFR_UBATCH to override",
        ))
    }
}
