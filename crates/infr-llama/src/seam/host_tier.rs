//! The host DRAM tier: whether weights page from system RAM, and what it is priced at.

use super::*;

/// Build the CPU backend's host weight cache, or `None` to keep the zero-copy mmap path.
///
/// # When this turns itself on
/// **Only when the weights do not fit.** The CPU backend has no VRAM ladder to tell it that, the
/// way the Vulkan paths do (see [`vulkan_host_tier`], whose callers are already past that
/// decision), so it asks directly: do the pageable weights fit the host memory this machine can
/// actually spare? If they do, the mmap path is right and stays — it is zero-copy, the page cache
/// holds the model, and an arena would only add copies. If they do not, the page cache is about to
/// thrash on the cyclic sweep a forward pass performs (`docs/perf/results.md` measured the
/// collapse: decode 23-33x slower once the weights stop fitting), and the arena's own policy is
/// what fixes it.
///
/// An explicit `paging.dram` always wins in BOTH directions — it forces the arena on a model that
/// would have fit, and pins the size on one that would not. That is deliberate and must stay: a
/// machine with enough RAM to hold the model is exactly the machine you want to exercise the
/// streaming path on, so `INFR_DRAM_CACHE=<size>` is how a CPU run is put on it regardless of what
/// the fit test would have decided.
///
/// Returns `None` — not an error — when nothing seats, so every degraded case falls back to
/// today's behaviour rather than failing the load.
///
/// # What the automatic budget leaves
/// The arena is taken from what is available only after [`cpu_committed_bytes`] — the run's KV
/// cache, the weights that stay mapped, its activations — and after the headroom
/// [`infr_core::hostmem::auto_arena_bytes`] leaves to the rest of the machine, so the budget is
/// what the process adds on top of everything else it holds.
pub(super) fn cpu_paged_store(
    ec: &EngineConfig,
    g: &Gguf,
    cfg: &Config,
) -> AResult<Option<std::sync::Arc<infr_cpu::paged::PagedWeights>>> {
    // `0` is the explicit OFF switch, not "unset" — so it must reach `Requested` unfiltered.
    let explicit = infr_core::hostmem::Requested::from_config(
        ec.paging.dram.map(|s| s.resolve(0)),
        ec.paging.dram_bypass,
    );
    let weights = cpu_pageable(g, cfg);
    // Only the weights this backend would actually page count toward "does it fit": the sub-floor
    // tensors stay mapped either way, so counting them could page a model that fits.
    let pageable: u64 = weights
        .iter()
        .filter(|w| w.nbytes >= infr_cpu::paged::MIN_PAGED_BYTES)
        .map(|w| w.nbytes as u64)
        .sum();
    let available = infr_core::hostmem::available_bytes();
    let committed = cpu_committed_bytes(ec, g, cfg);
    let budget = match infr_core::hostmem::cpu_arena_plan(explicit, available, committed, pageable)
    {
        // Only the GPU tiers can want a reader with no cache under them (their arena IS the cache
        // on unified memory). For the CPU backend this arena is the only tier there is, so a
        // read-through with nothing behind it would be a pure regression on the mapping.
        infr_core::hostmem::ArenaPlan::StreamOnly => {
            debug_assert!(false, "cpu_arena_plan never answers StreamOnly");
            return Ok(None);
        }
        infr_core::hostmem::ArenaPlan::Take(n) => {
            // An automatic arena too small for the weights may serve a layer-major prefill, which
            // holds its carried rows beside it: that comes out of the arena, and only then. An
            // explicit budget is the user's, as before.
            let n = if explicit == infr_core::hostmem::Requested::Auto && n < pageable {
                n.saturating_sub(layer_major_carry_bytes(ec, cfg))
            } else {
                n
            };
            if explicit == infr_core::hostmem::Requested::Auto {
                tracing::info!(
                    "host paging: {:.2} GB of weights exceed the {:.2} GB of host memory \
                     available, so they stream from disk through a {:.2} GB arena instead of the \
                     OS page cache, leaving half of what is available beside the run's other \
                     {:.2} GB (set INFR_DRAM_CACHE to override)",
                    pageable as f64 / 1e9,
                    available.unwrap_or(0) as f64 / 1e9,
                    n as f64 / 1e9,
                    committed as f64 / 1e9,
                );
            }
            n as usize
        }
        infr_core::hostmem::ArenaPlan::Skip(why) => {
            use infr_core::hostmem::Skip;
            // `Fits` and `NoProbe` are the ordinary paths — the weights are mapped, exactly as
            // before this tier existed — so neither says anything. `TooLittle` is the one case
            // where the run is about to be slow for a reason the user can act on.
            if why == Skip::TooLittle {
                tracing::warn!(
                    "host paging: {:.2} GB of weights do not fit the {:.2} GB of host memory \
                     available, but too little is free to seat a useful arena — falling back to \
                     the OS page cache, which thrashes on a forward pass's cyclic sweep. Free \
                     memory, or set INFR_DRAM_CACHE explicitly",
                    pageable as f64 / 1e9,
                    available.unwrap_or(0) as f64 / 1e9,
                );
            }
            return Ok(None);
        }
    };
    let plans = infr_cpu::paged::plan_pools(budget, &weights);
    if plans.is_empty() {
        tracing::warn!(
            "host paging: a {:.2} GB budget seats no weight class of this model — keeping the \
             mmap path (raise INFR_DRAM_CACHE past one tensor's size to page)",
            budget as f64 / 1e9,
        );
        return Ok(None);
    }
    let io = std::sync::Arc::new(
        infr_core::blockio::FileBlockIo::from_handles(&g.shard_handles())
            .map_err(|e| anyhow!("{e}"))?,
    );
    let trace = infr_core::pager::trace::TraceFile::for_config(ec.paging.trace.as_deref())
        .map_err(|e| anyhow!("{e}"))?;
    let store = infr_cpu::paged::PagedWeights::new(&plans, io, trace.as_ref())
        .map_err(|e| anyhow!("{e}"))?;
    let experts: usize = plans
        .iter()
        .filter(|p| p.experts)
        .map(|p| p.n_slots * p.slot_bytes)
        .sum();
    tracing::info!(
        "host paging: {} weight class(es), {:.2} GB arena of a {:.2} GB budget ({:.2} GB of it \
         single experts)",
        plans.len(),
        store.arena_bytes() as f64 / 1e9,
        budget as f64 / 1e9,
        experts as f64 / 1e9,
    );
    Ok(Some(std::sync::Arc::new(store)))
}

/// Every weight of `g` as the CPU host tier sees it: an expert bank (see [`is_expert_bank`]) of a
/// MoE model is read `n_used` experts at a time, everything else whole. A bank whose name carries
/// no layer index is counted as one more bank of a shared layer, which can only raise its class's
/// floor.
fn cpu_pageable(g: &Gguf, cfg: &Config) -> Vec<infr_cpu::paged::Pageable> {
    use infr_cpu::paged::{Pageable, Reads};
    g.tensors()
        .iter()
        .filter(|t| !(cfg.qwen4_ple.is_some() && t.name == "per_layer_token_embd.weight"))
        .map(|t| Pageable {
            nbytes: t.nbytes,
            reads: match &cfg.moe {
                Some(m) if is_expert_bank(&t.name) => Reads::Experts {
                    n_expert: m.n_expert,
                    n_used: m.n_used,
                    layer: exps_layer(&t.name).unwrap_or(usize::MAX),
                },
                _ => Reads::Whole,
            },
        })
        .collect()
}

/// Host memory a CPU run holds besides its weight arena, which the automatic arena budget must
/// leave room for: the KV cache at the context the run will use, the weights too small to page
/// (mapped, and in the working set once a pass reads them), [`CPU_ACTIVATION_RESERVE`], and the
/// Q4_K repack cache where the run can fill it ([`cpu_repack_reserve`]).
///
/// The context is `device.ctx` when set, else the trained context capped at
/// [`CPU_BUDGET_CTX`]: a CPU cache is sized to the prompts and replies it serves, which are
/// unknown when the arena is sized once for all of them. One cache is held back, priced by
/// [`cpu_kv_bytes`]: a one-shot's, or a chat's first slot. A chat grows that slot or opens
/// others only where the host still has room (`model::CpuSession`).
fn cpu_committed_bytes(ec: &EngineConfig, g: &Gguf, cfg: &Config) -> u64 {
    let ctx = crate::chat::cfg_ctx(ec, cfg.n_ctx_train)
        .unwrap_or_else(|| cfg.n_ctx_train.min(CPU_BUDGET_CTX));
    let kv = cpu_kv_bytes(cfg, ec, ctx);
    let small: u64 = g
        .tensors()
        .iter()
        .filter(|t| t.nbytes < infr_cpu::paged::MIN_PAGED_BYTES)
        .map(|t| t.nbytes as u64)
        .sum();
    kv + small
        + CPU_ACTIVATION_RESERVE
        + cpu_repack_reserve(ec, g.tensors(), infr_cpu::q4k_expert_repack_available())
}

/// The KV cache a CPU run of `ctx` tokens allocates, as the arena budget holds it back: in the
/// formats the runner resolves on the CPU backend ([`kv_ladder_fmts`]), without the sliding-window
/// ring, which only shrinks it. No backend
/// exists when the arena is budgeted; the CPU backend rounds its cache neither way, which
/// `cpu_kv_alloc_is_the_estimate_without_the_snapshot` checks on `CpuBackend` itself.
pub(super) fn cpu_kv_bytes(cfg: &Config, ec: &EngineConfig, ctx: usize) -> u64 {
    let (k, v) = kv_ladder_fmts(cfg, ec, "cpu");
    kv_bytes_estimate_fmt(cfg, ctx, false, 1, KvAlign::NONE, k, v)
}

/// What a layer-major prefill over the CPU's host arena holds between layers at most: one
/// segment of carried rows (`layer_major_segment_rows`) at the run's context, on a family that
/// takes the order there ([`host_layer_major`]); 0 for every other family.
fn layer_major_carry_bytes(ec: &EngineConfig, cfg: &Config) -> u64 {
    if !host_layer_major(cfg, usize::MAX, false) {
        return 0;
    }
    let ctx = crate::chat::cfg_ctx(ec, cfg.n_ctx_train)
        .unwrap_or_else(|| cfg.n_ctx_train.min(CPU_BUDGET_CTX));
    let rows = ctx.min(layer_major_segment_rows(ec, cfg)) as u64;
    rows * layer_major_row_bytes(cfg)
}

/// The CPU repack cache's budget (`kernels.cpu.repack_mib`) when this run can fill it, else 0.
///
/// The fused Q4_K expert path keeps a pack of every routed expert it multiplies, up to that budget
/// (`CpuBackend::q4k_pack_for`), on CPUs where `has_path` ([`infr_cpu::q4k_expert_repack_available`])
/// and for models with a fused Q4_K gate_up bank (qwen35moe, gemma4's MoE). Those packs are
/// anonymous memory beside the arena, so they are priced at the whole budget: the cache keeps
/// what it built until the budget is spent.
pub(super) fn cpu_repack_reserve(
    ec: &EngineConfig,
    tensors: &[infr_core::loader::TensorInfo],
    has_path: bool,
) -> u64 {
    let fused_q4k = tensors
        .iter()
        .any(|t| t.name.ends_with("ffn_gate_up_exps.weight") && t.dtype == DType::Q4K);
    if has_path && fused_q4k {
        (ec.kernels.cpu.repack_mib as u64) << 20
    } else {
        0
    }
}

/// The context a CPU run's KV cache is priced at when `device.ctx` does not name one — the same
/// default the Metal chat opens its sessions at.
const CPU_BUDGET_CTX: usize = 8192;

/// Host memory set aside for what a CPU forward allocates per pass — activations, the MoE pair
/// buffers of a prefill chunk, the interpreter's recycled scratch — which nothing prices per model.
const CPU_ACTIVATION_RESERVE: u64 = 1 << 30;

/// Build the host DRAM tier under a set of Vulkan arena pools — one
/// [`infr_core::hostpager::HostPager`] per pool, since a pool is already exactly a block-size class,
/// which is the uniform-slot shape the host tier needs.
///
/// `classes` is `(slot stride, block count)` per pool, in pool order; the result matches that
/// order, `None` where the budget seated nothing. `what` names the caller in the log line — the
/// dense streaming pools and the MoE expert pools both come through here, and a run reporting one
/// arena should say which. A budget too small to seat a pool leaves that pool on the mmap path
/// rather than failing the load.
///
/// # Where the budget comes from
/// **Both call sites are already past the point where the model did not fit VRAM** — dense
/// streaming and the paged MoE cache are each only reached when residency was rejected — so
/// reaching here IS the signal that this run has to stream. An explicit `paging.dram` still wins;
/// otherwise the budget is sized from what the host can actually spare
/// ([`infr_core::hostmem`]), because a tier that is off by default helps nobody on the one run
/// that needs it, and the alternative is a user guessing a number that is worth 1.6x
/// (`docs/perf/results.md`).
///
/// # Forcing this path on hardware that would not take it
/// Auto-sizing never REPLACES the two knobs, because a machine big enough to hold the model
/// resident is exactly the machine you want to test streaming on. `INFR_CACHE` (`paging.cache`)
/// caps the VRAM paging budget, which is what forces residency to be rejected and this function to
/// be reached at all; `INFR_DRAM_CACHE` (`paging.dram`) then pins this arena's size instead of
/// letting it be measured. Both together are how every figure in `docs/perf/results.md` was taken
/// on a card that would otherwise have kept the model resident — e.g. `--cache 2g --dram 3g`.
///
/// # Unified memory has only ONE host tier, and it is the arena above this one
/// `unified` is `DeviceCaps::unified_memory` — an iGPU or APU whose "VRAM" IS system RAM. There the
/// arena above already sits in host memory, so a host tier beneath it would hold extra blocks in
/// the same RAM that the GPU CANNOT read directly: every hit would still be copied through the
/// staging ring, while the identical bytes spent on the arena above are read in place. It is not
/// merely double-counted, it is strictly worse than making that arena bigger. So auto-sizing
/// declines on unified memory and says why; an explicit `paging.dram` is still honoured, because a
/// user asking for it by name may be working around something this does not model.
///
/// # The live KV spill comes first
/// The tier is priced before it is built ([`price_host_tier`]): a KV cache spilled to system RAM
/// (`kv.overflow`) is mandatory and the arena elastic, so an automatic budget is what the spill
/// leaves, and the spill is refused beside the arena when the two do not fit together.
#[cfg(not(target_os = "macos"))]
pub(super) fn vulkan_host_tier(
    g: &Gguf,
    what: &str,
    classes: &[(usize, usize)],
    priced: &HostTierPlan,
) -> AResult<Vec<Option<std::sync::Arc<infr_core::hostpager::HostPager>>>> {
    let unpaged = || vec![None; classes.len()];
    if priced.system_placement {
        tracing::info!(
            "{what} host tier: disabled under memory.placement=system (weights are already in \
             GPU-accessible system memory)"
        );
        return Ok(unpaged());
    }
    let available = priced.available;
    let budget = match priced.plan {
        // Unified memory: the arena above is already GPU-accessible RAM, so there is nothing
        // to cache down here — but its misses still come from BLOCK reads instead of the
        // mapping, which is what lets a big model run on these machines at all.
        infr_core::hostmem::ArenaPlan::StreamOnly => {
            let io = std::sync::Arc::new(
                infr_core::blockio::FileBlockIo::from_handles(&g.shard_handles())
                    .map_err(|e| anyhow!("{e}"))?,
            );
            tracing::info!(
                "{what} host tier: streaming DISK -> GPU-accessible RAM with no host cache — \
                     this device's memory IS host memory, so the {} pool(s) above are already the \
                     only useful cache and a second one would hold bytes the GPU cannot read in \
                     place. Raise INFR_CACHE to cache more; INFR_DRAM_CACHE forces a host arena",
                classes.len(),
            );
            let mut out = Vec::with_capacity(classes.len());
            for &(slot_bytes, _) in classes {
                let p = infr_core::hostpager::HostPager::stream_only(slot_bytes, io.clone())
                    .map_err(|e| anyhow!("{e}"))?;
                out.push(Some(std::sync::Arc::new(p)));
            }
            return Ok(out);
        }
        infr_core::hostmem::ArenaPlan::Take(n) => {
            if priced.explicit == infr_core::hostmem::Requested::Auto {
                let after_spill = if priced.kv_spill_host > 0 {
                    format!(
                        ", after the {:.2} GB of KV cache spilled to it",
                        priced.kv_spill_host as f64 / 1e9
                    )
                } else {
                    String::new()
                };
                tracing::info!(
                    "{what} host tier: sized automatically to {:.2} GB of {:.2} GB available host \
                     memory{after_spill} (set INFR_DRAM_CACHE to override)",
                    n as f64 / 1e9,
                    available.unwrap_or(0) as f64 / 1e9,
                );
            }
            n
        }
        infr_core::hostmem::ArenaPlan::Skip(why) => {
            use infr_core::hostmem::Skip;
            match why {
                Skip::NoProbe => tracing::warn!(
                    "{what} host tier: this model must stream, but there is no host-memory probe \
                     on this platform, so the arena cannot be sized automatically — set \
                     INFR_DRAM_CACHE to page weights through DRAM instead of leaving them to the \
                     OS page cache"
                ),
                // The spill comes first, so a spill that leaves too little is not helped by a
                // named tier: one would only be refused beside it.
                Skip::TooLittle if priced.kv_spill_host > 0 => {
                    let free = available.unwrap_or(0);
                    tracing::warn!(
                        "{what} host tier: this model must stream, and of the {:.2} GB of host \
                         memory available the {:.2} GB of KV cache spilled to it leaves {:.2} GB \
                         for this run — too little to seat a useful arena, so the weights stream \
                         from the OS page cache. For a host tier, ask for a smaller window \
                         (--ctx N / INFR_CTX=N) or quantize the cache (INFR_KV_TYPE_K=q8_0 \
                         INFR_KV_TYPE_V=q8_0)",
                        free as f64 / 1e9,
                        priced.kv_spill_host as f64 / 1e9,
                        infr_core::hostmem::spare_bytes(free, priced.kv_spill_host) as f64 / 1e9,
                    )
                }
                Skip::TooLittle => tracing::warn!(
                    "{what} host tier: this model must stream, but only {:.2} GB of host memory \
                     is available — too little to seat a useful arena, so the weights stay on the \
                     OS page cache. Free memory, or set INFR_DRAM_CACHE explicitly",
                    available.unwrap_or(0) as f64 / 1e9,
                ),
                // Off by name: say so once, because a user who set it and then wonders why
                // streaming is slow should find the reason in the log.
                Skip::Disabled => tracing::info!(
                    "{what} host tier: disabled by paging.dram=0 — weights stream from the OS \
                     page cache instead of an arena"
                ),
                // Unreachable here by construction: `streaming_arena_plan` is for callers already
                // past the fit decision, so it never answers `Fits`.
                Skip::Fits => tracing::warn!("{what} host tier: not built (weights fit)"),
            }
            return Ok(unpaged());
        }
    };
    if priced.arena == 0 {
        tracing::warn!(
            "{what} host tier: a {:.2} GB budget seats no block class of this model — keeping \
             the mmap path (raise INFR_DRAM_CACHE past one block's size to page)",
            budget as f64 / 1e9,
        );
        return Ok(unpaged());
    }
    let io = std::sync::Arc::new(
        infr_core::blockio::FileBlockIo::from_handles(&g.shard_handles())
            .map_err(|e| anyhow!("{e}"))?,
    );
    let mut arena = 0u64;
    let mut out = Vec::with_capacity(classes.len());
    for (&n_slots, &(slot_bytes, _)) in priced.slots.iter().zip(classes) {
        if n_slots == 0 {
            out.push(None);
            continue;
        }
        let p = infr_core::hostpager::HostPager::new(n_slots, slot_bytes, io.clone())
            .map_err(|e| anyhow!("{e}"))?;
        arena += p.arena_bytes() as u64;
        out.push(Some(std::sync::Arc::new(p)));
    }
    if arena != priced.arena {
        return Err(anyhow!(
            "{what} host tier: built a {arena}-byte arena where {} bytes were priced",
            priced.arena
        ));
    }
    tracing::info!(
        "{what} host tier: {} of {} pool(s) paged, {:.2} GB arena of a {:.2} GB budget",
        priced.slots.iter().filter(|&&n| n > 0).count(),
        classes.len(),
        arena as f64 / 1e9,
        budget as f64 / 1e9,
    );
    Ok(out)
}

/// A KV cache placement put wholly or partly in system RAM beside streamed weights: the window,
/// how it divides ([`kv_spill_split`]) and its formats.
#[cfg(any(test, not(target_os = "macos")))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StreamedSpill {
    pub(super) ctx: usize,
    pub(super) split: KvSplit,
    pub(super) k_fmt: DType,
    pub(super) v_fmt: DType,
}

/// The weights' host tier as priced before it is built ([`price_host_tier`]).
#[cfg(any(test, not(target_os = "macos")))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct HostTierPlan {
    /// What the user asked (`paging.dram`, `paging.dram_bypass`).
    explicit: infr_core::hostmem::Requested,
    /// The arena that gives ([`infr_core::hostmem::streaming_arena_plan`]).
    pub(super) plan: infr_core::hostmem::ArenaPlan,
    /// Slots per block class ([`infr_core::hostpager::plan_slots`] of a `Take` budget; all zero
    /// otherwise).
    pub(super) slots: Vec<usize>,
    /// What those slots take of host memory: the bytes the arena is built with.
    pub(super) arena: u64,
    /// The reading of host memory the tier and the spill were priced against.
    available: Option<u64>,
    /// The spill's system-RAM part, priced first.
    pub(super) kv_spill_host: u64,
    /// True when the Vulkan backend resolved `memory.placement = system`, disabling the host tier
    /// even if `paging.dram` was set.
    system_placement: bool,
}

/// Price a streamed session's host memory in order, against one reading of it (`available`): the
/// spilled KV cache first (`spill`, mandatory), then the weights' host tier over `classes`
/// (`(slot stride, block count)` per pool) from what it leaves, then the spill checked beside the
/// arena that tier will be built with ([`refuse_unhostable_kv`]). An explicit `paging.dram` keeps
/// its size, and a spill that does not fit beside it is refused naming both. Under
/// `system_placement`, the host tier is always disabled (weights are already in GPU-accessible
/// system memory).
#[cfg(any(test, not(target_os = "macos")))]
pub(super) fn price_host_tier(
    ec: &EngineConfig,
    available: Option<u64>,
    unified: bool,
    system_placement: bool,
    classes: &[(usize, usize)],
    spill: Option<StreamedSpill>,
) -> AResult<HostTierPlan> {
    // `0` is the explicit OFF switch, not "unset" — so it must reach `Requested` unfiltered.
    let explicit = infr_core::hostmem::Requested::from_config(
        ec.paging.dram.map(|s| s.resolve(0)),
        ec.paging.dram_bypass,
    );
    let kv_spill_host = spill.map_or(0, |s| s.split.host);
    let pageable: u64 = classes.iter().map(|&(s, n)| (s * n) as u64).sum();
    let plan = if system_placement {
        infr_core::hostmem::ArenaPlan::Skip(infr_core::hostmem::Skip::Disabled)
    } else {
        infr_core::hostmem::streaming_arena_plan(
            explicit,
            available,
            unified,
            kv_spill_host,
            pageable,
        )
    };
    let slots = match plan {
        infr_core::hostmem::ArenaPlan::Take(n) => {
            infr_core::hostpager::plan_slots(usize::try_from(n).unwrap_or(usize::MAX), classes)
        }
        _ => vec![0; classes.len()],
    };
    let arena = slots
        .iter()
        .zip(classes)
        .map(|(&n, &(stride, _))| (n * stride) as u64)
        .sum();
    if let Some(s) = spill {
        refuse_unhostable_kv(s.ctx, s.split, available, arena, s.k_fmt, s.v_fmt)?;
    }
    Ok(HostTierPlan {
        explicit,
        plan,
        slots,
        arena,
        available,
        kv_spill_host,
        system_placement,
    })
}

/// `paging.stats` (`INFR_PAGER_STATS=1`): what the host tier actually did, per size class, since
/// the store opened — on a model's [`CpuResident`], since its first CPU generation, so each
/// report includes every earlier request's counts.
///
/// The hit rate alone cannot distinguish a tier that is working from one that was never asked, so
/// the read count and the bytes moved are reported beside it: those are what a run's throughput is
/// bounded by, and what the mmap baseline in `docs/perf/results.md` is compared against.
pub fn report_host_paging(store: &infr_cpu::paged::PagedWeights) {
    for p in store.pool_stats() {
        let s = p.stats;
        let what = if p.experts { "expert" } else { "whole" };
        tracing::info!(
            "[host pager] {what} {:.1}MB x {} slots: {} hits, {} misses ({:.1}% hit), {} \
             evictions, {} reads, {:.2} GB from disk in {:.1}s of reads ({} re-reads in {:.1}s)",
            p.slot_bytes as f64 / 1e6,
            p.n_slots,
            s.pager.hits,
            s.pager.misses,
            s.pager.hit_rate() * 100.0,
            s.pager.evictions,
            s.reads,
            s.bytes_read as f64 / 1e9,
            s.read_ns as f64 / 1e9,
            s.rereads,
            s.reread_ns as f64 / 1e9,
        );
    }
    tracing::info!(
        "[host pager] {:.1}s waiting for weights to become resident",
        store.wait().as_secs_f64()
    );
}

/// The host memory the arenas of `tiers` take ([`infr_core::hostpager::HostPager::arena_bytes`]).
#[cfg(not(target_os = "macos"))]
pub(super) fn host_arena_bytes<'a>(
    tiers: impl IntoIterator<Item = &'a Option<std::sync::Arc<infr_core::hostpager::HostPager>>>,
) -> u64 {
    tiers
        .into_iter()
        .flatten()
        .map(|t| t.arena_bytes() as u64)
        .sum()
}
