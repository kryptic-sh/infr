//! CPU model runner — builds and drives the agnostic decode [`infr_core::graph::Graph`] through [`CpuBackend`].
//! The backend itself lives in `infr-cpu`; this module is the model-specific "glue" that
//! assembles the layer graph, uploads weights, and steps the KV cache.
//!
//! Split into submodules (pure move, zero behavior change): `weights` holds the per-layer
//! weight-handle structs and the persistent seam session state; `sc` holds the DiffusionGemma
//! self-conditioning pieces; `runner` holds the giant backend-generic `generate_dense_backend`
//! and its `DecodeHandles`. This file keeps the thin per-backend entry wrappers, the `verify_*`
//! family, and the small shared helpers every submodule reaches into.
#![allow(clippy::too_many_arguments)]

use crate::{dequant_block, Config, EngineConfig, GenStats, PerLayerEmbd};
use anyhow::{anyhow, Result as AResult};
use infr_core::backend::{Backend, Buffer, BufferUsage, KvAllocCost, KvRowAlign, PagedMoeLayer};
use infr_core::tensor::DType;
use infr_core::WeightSource;
use infr_cpu::CpuBackend;
use infr_gguf::{Gguf, TensorBytes};

mod dsv4_emit;
mod dsv4_plan;
mod exl3;
pub(crate) mod logits;
pub mod model;
mod routing;
mod runner;
mod sc;
mod weights;
pub(crate) mod wshape;

pub use routing::Routing;
pub(crate) use runner::generate_dense_backend;
pub(crate) use runner::{is_norm_weight, widen_to_f32_bytes};
pub(crate) use sc::DenoiseReq;
pub use sc::{DenoiseOutcome, EbReduced};
pub(crate) use weights::SeamKv;

/// A LAZILY-dequantized host f32 token-embedding table, threaded through the seam runners in place
/// of a `&[f32]`.
///
/// `token_embd.weight` blown up to f32 is enormous — Qwen3-14B's 151936×5120 Q4_K table becomes
/// 3.1 GiB of host RAM and costs ~4s of dequant, which used to be paid EAGERLY by every
/// `SeamModel::load`, i.e. by every model load on every backend. But the Vulkan and Metal dense
/// paths upload `token_embd.weight` to the device in its NATIVE dtype and gather embeddings ON
/// DEVICE (`Op::EmbedGather` / the tied-lm_head `Op::Linear`), so they never look at the host
/// table. Only the host-gather consumers touch it: the CPU runner's embed, the DiffusionGemma SC
/// soft-embed, and the MTP heads.
///
/// Passing this handle instead of a materialized slice keeps the dequant OFF the GPU load path
/// while leaving every host consumer byte-for-byte identical — they call [`get`](Self::get), which
/// dequantizes once into the owning [`model::SeamModel`]'s cache and returns the cached table on
/// every later call.
#[derive(Clone, Copy)]
pub(crate) struct TokenEmbd<'a> {
    cell: &'a std::sync::OnceLock<Vec<f32>>,
    gguf: &'a Gguf,
    cfg: &'a Config,
}

impl<'a> TokenEmbd<'a> {
    pub(crate) fn new(
        cell: &'a std::sync::OnceLock<Vec<f32>>,
        gguf: &'a Gguf,
        cfg: &'a Config,
    ) -> Self {
        Self { cell, gguf, cfg }
    }

    /// The dequantized `[vocab, n_embd]` row-major table — dequantized on first call, cached after.
    /// `Config::from_gguf` already validated the tensor exists at load, but a wrong `ne0`/rank or
    /// truncated/corrupt GGUF can still fail here (the first host gather, lazily). FALLIBLE so
    /// that a real non-programmer input surfaces a clear error at the call site instead of
    /// aborting the process.
    pub(crate) fn get(&self) -> AResult<&'a [f32]> {
        if let Some(v) = self.cell.get() {
            return Ok(v);
        }
        let t = self
            .gguf
            .tensors()
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .ok_or_else(|| anyhow!("tensor not found: token_embd.weight"))?;
        wshape::check_weight_shape(self.cfg, "token_embd.weight", &t.shape)?;
        let (v, _) =
            crate::quant::load_tensor_dequant(self.gguf, "token_embd.weight").map_err(|e| {
                anyhow!("token_embd.weight: dequant failed (corrupt/truncated GGUF?): {e}")
            })?;
        // Race-safe cache fill: another thread may have won the init; `set` drops ours if so, then
        // `get` returns whichever value stuck (get_or_init semantics without a fallible init).
        let _ = self.cell.set(v);
        Ok(self
            .cell
            .get()
            .expect("cell was just set or already initialized"))
    }
}

/// The CPU seam weight binder, hoisted so the CPU runner and every CPU `verify_*` entry share one
/// copy: map an mmap slice zero-copy; alloc+upload owned bytes (the combined gate+up concat — never
/// produced for CPU since `combined_gu` is false there, but stays correct if it ever is).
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
fn cpu_paged_store(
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

/// The layer index of a `blk.{l}.…_exps…` tensor name.
fn exps_layer(name: &str) -> Option<usize> {
    if !name.contains("_exps") {
        return None;
    }
    name.strip_prefix("blk.")
        .and_then(|r| r.split('.').next())
        .and_then(|l| l.parse::<usize>().ok())
}

/// Host memory a CPU run holds besides its weight arena, which the automatic arena budget must
/// leave room for: the KV cache at the context the run will use, the weights too small to page
/// (mapped, and in the working set once a pass reads them), [`CPU_ACTIVATION_RESERVE`], and the
/// Q4_K repack cache where the run can fill it ([`cpu_repack_reserve`]).
///
/// The context is `device.ctx` when set, else the trained context capped at
/// [`CPU_BUDGET_CTX`] — a CPU generation sizes its cache to its own prompt and output, which is
/// unknown when the arena is sized once for every generation the model will serve. The cache is
/// priced by [`cpu_kv_bytes`].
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
fn cpu_kv_bytes(cfg: &Config, ec: &EngineConfig, ctx: usize) -> u64 {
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

/// The CPU repack cache's budget (`kernels.cpu.repack_mb`) when this run can fill it, else 0.
///
/// The fused Q4_K expert path keeps a pack of every routed expert it multiplies, up to that budget
/// (`CpuBackend::q4k_pack_for`), on CPUs where `has_path` ([`infr_cpu::q4k_expert_repack_available`])
/// and for models with a fused Q4_K gate_up bank (qwen35moe, gemma4's MoE). Those packs are
/// anonymous memory beside the arena, so they are priced at the whole budget: the cache keeps
/// what it built until the budget is spent.
fn cpu_repack_reserve(
    ec: &EngineConfig,
    tensors: &[infr_core::loader::TensorInfo],
    has_path: bool,
) -> u64 {
    let fused_q4k = tensors
        .iter()
        .any(|t| t.name.ends_with("ffn_gate_up_exps.weight") && t.dtype == DType::Q4K);
    if has_path && fused_q4k {
        (ec.kernels.cpu.repack_mb as u64) << 20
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
fn vulkan_host_tier(
    g: &Gguf,
    what: &str,
    classes: &[(usize, usize)],
    priced: &HostTierPlan,
) -> AResult<Vec<Option<std::sync::Arc<infr_core::hostpager::HostPager>>>> {
    let unpaged = || vec![None; classes.len()];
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StreamedSpill {
    ctx: usize,
    split: KvSplit,
    k_fmt: DType,
    v_fmt: DType,
}

/// The weights' host tier as priced before it is built ([`price_host_tier`]).
#[derive(Clone, Debug, PartialEq, Eq)]
struct HostTierPlan {
    /// What the user asked (`paging.dram`, `paging.dram_bypass`).
    explicit: infr_core::hostmem::Requested,
    /// The arena that gives ([`infr_core::hostmem::streaming_arena_plan`]).
    plan: infr_core::hostmem::ArenaPlan,
    /// Slots per block class ([`infr_core::hostpager::plan_slots`] of a `Take` budget; all zero
    /// otherwise).
    slots: Vec<usize>,
    /// What those slots take of host memory: the bytes the arena is built with.
    arena: u64,
    /// The reading of host memory the tier and the spill were priced against.
    available: Option<u64>,
    /// The spill's system-RAM part, priced first.
    kv_spill_host: u64,
}

/// Price a streamed session's host memory in order, against one reading of it (`available`): the
/// spilled KV cache first (`spill`, mandatory), then the weights' host tier over `classes`
/// (`(slot stride, block count)` per pool) from what it leaves, then the spill checked beside the
/// arena that tier will be built with ([`refuse_unhostable_kv`]). An explicit `paging.dram` keeps
/// its size, and a spill that does not fit beside it is refused naming both.
fn price_host_tier(
    ec: &EngineConfig,
    available: Option<u64>,
    unified: bool,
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
    let plan = infr_core::hostmem::streaming_arena_plan(
        explicit,
        available,
        unified,
        kv_spill_host,
        pageable,
    );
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
    })
}

fn cpu_upload_bind(be: &CpuBackend) -> Box<BindWeight<'_>> {
    cpu_bind_with(be, None, None)
}

/// The CPU binder. With a `store`, a weight whose bytes come straight off disk (no load-time
/// rewrite) and whose size class has a pool is registered and read on demand; everything else takes
/// the same paths as before.
fn cpu_bind_with<'a>(
    be: &'a CpuBackend,
    store: Option<std::sync::Arc<infr_cpu::paged::PagedWeights>>,
    n_expert: Option<usize>,
) -> Box<BindWeight<'a>> {
    Box::new(move |name, tb, dt, _n| {
        if let Some(store) = &store {
            // `file_ranges` is `None` for bytes the loader REWROTE (the qwen2 q/k permute, the
            // BitNet dequant) and for a tensor `infr-gguf` built at load (a Hugging Face
            // directory's `rope_freqs`): neither is on disk, so neither can be re-read.
            if let Some(ranges) = tb.file_ranges() {
                // An expert bank goes to the per-expert pool when there is one, so that a pass
                // reads only its routed experts; a bank that pool declines is offered whole below.
                if let Some(n) = n_expert.filter(|_| is_expert_bank(name)) {
                    if let Some(bank) = store
                        .register_experts(&ranges, n)
                        .map_err(|e| anyhow!("{e}"))?
                    {
                        let nbytes = ranges.iter().map(|(_, l)| l).sum();
                        return Ok((be.paged_experts_weight(store.clone(), bank, nbytes), dt));
                    }
                }
                if let Some(id) = store.register(&ranges).map_err(|e| anyhow!("{e}"))? {
                    let nbytes = ranges.iter().map(|(_, l)| l).sum();
                    return Ok((be.paged_weight(store.clone(), id, nbytes), dt));
                }
            }
        }
        cpu_bind_resident(be, tb, dt)
    })
}

/// The non-paged half of the CPU binder: map an mmap slice zero-copy, or materialize owned/fused
/// bytes into one host buffer.
fn cpu_bind_resident(be: &CpuBackend, tb: WBytes, dt: DType) -> AResult<(Box<dyn Buffer>, DType)> {
    match tb {
        WBytes::Mmap(tb) => Ok((be.map_weight(tb), dt)),
        // Owned bytes (a load-time rewrite) and a fused group both become one host buffer here.
        // The concat is materialized only on this arm — a binder that pages the group never
        // reaches it.
        other => {
            let v = other.materialize();
            let buf = be
                .alloc(v.len().max(1), BufferUsage::Weights)
                .map_err(|e| anyhow!("{e}"))?;
            be.upload(buf.as_ref(), &v).map_err(|e| anyhow!("{e}"))?;
            Ok((buf, dt))
        }
    }
}

/// The Metal seam weight binder (raw native-dtype upload; the backend dequantizes lazily), hoisted
/// so the Metal session runner and `verify_dense_metal2` share one copy.
#[cfg(target_os = "macos")]
fn metal_upload_bind(be: &infr_metal::MetalBackend) -> Box<BindWeight<'_>> {
    Box::new(move |_name, tb, dt, _n| {
        let buf = be
            .alloc(tb.len().max(1), BufferUsage::Weights)
            .map_err(|e| anyhow!("{e}"))?;
        be.upload(buf.as_ref(), &tb.materialize())
            .map_err(|e| anyhow!("{e}"))?;
        Ok((buf, dt))
    })
}

// ─── Qwen3 dense CPU decode runner ───────────────────────────────────────────────
//
// Builds the n=1 decode Graph and drives it through `CpuBackend`, one token at a time, for BOTH
// prompt ingestion (looped) and generation — so no GEMM/flash prefill kernels are needed on CPU.
// The KV cache grows one row per step. Validates the agnostic seam end-to-end against the GPU path.

/// A CPU backend kept with what it costs to rebuild: its paged-weight store (`paging.dram`) and the
/// weights bound for it. A [`crate::SeamModel`] holds one between generations, so the bound
/// weights, the backend's derived-weight caches (keyed by those buffers' uids, which stay the
/// same) and the host arena's resident blocks all carry over to the next request instead of being
/// rebuilt by it. The spin pool does not: each generation releases it
/// ([`CpuBackend::release_pool`]) and the next builds its own.
///
/// One generation at a time: a caller takes the resident out of its model for the whole call and
/// puts it back afterwards (`SeamModel::with_cpu`), so nothing in it is ever used by two
/// generations at once. A generation that finds none there opens its own.
pub(crate) struct CpuResident {
    be: CpuBackend,
    store: Option<std::sync::Arc<infr_cpu::paged::PagedWeights>>,
    /// Set by the first generation whose cold init got as far as binding every weight.
    bound: Option<weights::BoundWeights>,
}

impl CpuResident {
    /// A resident on `be` with nothing bound yet. The paged store is sized here, once, from the
    /// host memory available now.
    pub(crate) fn open(be: CpuBackend, ec: &EngineConfig, g: &Gguf, cfg: &Config) -> AResult<Self> {
        Ok(Self {
            store: cpu_paged_store(ec, g, cfg)?,
            be,
            bound: None,
        })
    }

    /// Whether a generation bound the weights. Only then is the resident worth keeping: a cold init
    /// that failed part of the way may have registered some weights with the paged store, and the
    /// next attempt would register them again.
    pub(crate) fn is_bound(&self) -> bool {
        self.bound.is_some()
    }

    /// The bound weights' identity, for a test to see that a later generation reused them.
    #[cfg(test)]
    pub(crate) fn weights_ptr(&self) -> Option<*const weights::SeamWeights> {
        self.bound.as_ref().map(|b| b.weights_ptr())
    }

    /// The paged store's `(hits, bytes read from the model file)` since it opened; `None` without
    /// one.
    #[cfg(test)]
    pub(crate) fn paged_counts(&self) -> Option<(u64, u64)> {
        self.store.as_ref().map(|st| {
            st.pool_stats().iter().fold((0, 0), |(h, b), p| {
                (h + p.stats.pager.hits, b + p.stats.bytes_read)
            })
        })
    }

    /// The paged store's identity; `None` without one.
    #[cfg(test)]
    pub(crate) fn store_ptr(&self) -> Option<*const infr_cpu::paged::PagedWeights> {
        self.store.as_ref().map(std::sync::Arc::as_ptr)
    }
}

/// Greedy CPU generation for a decoder (Qwen3 / Llama / Gemma 3 / Gemma 4 dense+E2B / qwen3moe). The
/// attention block is shared; the FFN is either a dense gated FFN or a routed-expert MoE bank; gemma4
/// E2B adds per-layer input embeddings + KV-layer sharing. `prompt` is the full token prefix; returns
/// the generated continuation. Stops at EOS or `max_new`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn generate_dense_cpu(
    res: &mut CpuResident,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    max_new: usize,
    req: Option<&crate::sampling::RequestCtx>,
    on_token: impl FnMut(u32),
) -> AResult<(Vec<u32>, GenStats)> {
    generate_dense_cpu_mode(
        res, g, cfg, ec, token_embd, ple, prompt, max_new, None, // constraint
        req, on_token,
    )
}

/// [`generate_dense_cpu`] with an optional grammar constraint, on a caller-supplied
/// [`CpuResident`], so a comparison can pick one on the REFERENCE backend
/// ([`CpuBackend::reference`]) instead of the production int8-activation kernels. The distinction
/// matters at low bit-widths: the int8 activation quant carries ~4e-3 relative error on every quant
/// dtype, which flips greedy tokens at Q2_K and can still flip a near tie at Q4_K — so a
/// backend-vs-backend token comparison must be scored against the reference mode.
///
/// Each call allocates its own KV cache, sized to `prompt + max_new + 1`, and starts it empty: the
/// resident carries the backend and its weights between calls, never a conversation.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn generate_dense_cpu_mode(
    res: &mut CpuResident,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    max_new: usize,
    constraint: Option<&mut crate::grammar::Constraint>,
    req: Option<&crate::sampling::RequestCtx>,
    on_token: impl FnMut(u32),
) -> AResult<(Vec<u32>, GenStats)> {
    generate_dense_cpu_session(
        res,
        g,
        cfg,
        ec,
        token_embd,
        ple,
        prompt,
        max_new,
        constraint,
        req,
        on_token,
        &mut None,
        prompt.len() + max_new + 1,
    )
}

/// [`generate_dense_cpu_mode`] with a caller-held [`SeamKv`], the CPU twin of
/// [`generate_dense_vulkan_session`]: hold `state` (and a `want_ctx` capacity every call fits)
/// across calls and each one prefills only the suffix that differs from the tokens the KV holds.
/// `infr bench --ngl 0` warms a depth this way and times what follows it.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn generate_dense_cpu_session(
    res: &mut CpuResident,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    max_new: usize,
    constraint: Option<&mut crate::grammar::Constraint>,
    req: Option<&crate::sampling::RequestCtx>,
    on_token: impl FnMut(u32),
    state: &mut Option<SeamKv>,
    want_ctx: usize,
) -> AResult<(Vec<u32>, GenStats)> {
    // Thin CPU wrapper over the backend-generic runner: a CpuBackend + a weight binder that maps
    // each tensor straight from the GGUF mmap (no alloc, no memcpy) — or, when `paging.dram` asks
    // for a host weight cache, registers the big ones to be read from the file on demand. Once
    // the resident holds bound weights the binder is never called.
    let out = {
        let bind = cpu_bind_with(
            &res.be,
            res.store.clone(),
            cfg.moe.as_ref().map(|m| m.n_expert),
        );
        runner::generate_dense_backend_bound(
            res.bound.as_ref(),
            &res.be,
            &bind,
            g,
            cfg,
            ec,
            token_embd,
            ple,
            prompt,
            max_new,
            on_token,
            state,
            want_ctx,
            constraint,
            None, // verify
            None, // verify_ids
            None, // logits_out
            None, // h_out
            None, // denoise_req
            req,
            None, // prefill_logits
            None, // route
        )
    };
    // A cold init that got as far as building `state` left the bound weights in it, whole, even
    // when the generation failed after that; they are kept. One that failed earlier (a weight that
    // would not bind, a refused KV allocation) left `state` empty, so nothing is kept, and
    // `SeamModel::with_cpu` drops a resident that never got bound weights.
    match (&res.bound, &*state) {
        (None, _) => res.bound = state.as_ref().map(SeamKv::bound),
        (Some(b), Some(kv)) => debug_assert!(
            kv.shares(b),
            "the generation bound its own weights beside the resident's"
        ),
        (Some(_), None) => {}
    }
    // Kept: the caches. Not kept: the spin pool, which measured slower across requests than
    // built per request (`CpuBackend::release_pool`).
    res.be.release_pool();
    if let Some(store) = &res.store {
        // Flushed where the stats are taken, so the trace on disk covers what they report.
        if let Err(e) = store.flush_trace() {
            tracing::warn!("[host pager] {e}");
        }
        if ec.paging.stats {
            report_host_paging(store);
        }
    }
    out
}

/// `paging.stats` (`INFR_PAGER_STATS=1`): what the host tier actually did, per size class, since
/// the store opened — on a model's [`CpuResident`], since its first CPU generation, so each
/// report includes every earlier request's counts.
///
/// The hit rate alone cannot distinguish a tier that is working from one that was never asked, so
/// the read count and the bytes moved are reported beside it: those are what a run's throughput is
/// bounded by, and what the mmap baseline in `docs/perf/results.md` is compared against.
fn report_host_paging(store: &infr_cpu::paged::PagedWeights) {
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

/// GPU seam runner: the SAME dense forward as [`generate_dense_cpu`], but on the Vulkan backend
/// through the agnostic [`Graph`] adapter (weights padded + uploaded to VRAM instead of mmap-mapped).
/// This is the end-to-end GPU parity/perf path — running it and diffing the CPU oracle proves the
/// adapter, and its decode tok/s (still recompiling the graph per token) is the baseline
/// record-once replay must close. Prefill's batched attention is decode-only on the seam, so the
/// caller may pass short prompts to force the per-token path.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn generate_dense_vulkan(
    vk: &infr_vulkan::VulkanBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    max_new: usize,
    on_token: impl FnMut(u32),
) -> AResult<(Vec<u32>, GenStats)> {
    let _scope = enter_model_scope(vk, cfg);
    generate_dense_vulkan_session(
        vk,
        g,
        cfg,
        ec,
        token_embd,
        ple,
        prompt,
        max_new,
        on_token,
        &mut None,
        prompt.len() + max_new + 1,
        None, // constraint
        None, // req: the one-shot runner is a sole sequence — config sampling, no gate
    )
}

/// The binder of a WARM call: every weight is already bound, so asking it for one is a broken
/// invariant, reported by name.
fn warm_binder<'a>() -> Box<BindWeight<'a>> {
    Box::new(|name: &str, _tb, _dt, _n| Err(anyhow!("warm session must not re-bind {name}")))
}

/// [`generate_dense_vulkan`] with a caller-held [`SeamKv`]: hold `state` (+ a `want_ctx` capacity)
/// across calls and each turn prefills only the suffix that differs from the cached tokens —
/// ChatSession-style KV reuse on the agnostic seam.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn generate_dense_vulkan_session(
    vk: &infr_vulkan::VulkanBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    max_new: usize,
    on_token: impl FnMut(u32),
    state: &mut Option<SeamKv>,
    want_ctx: usize,
    constraint: Option<&mut crate::grammar::Constraint>,
    req: Option<&crate::sampling::RequestCtx>,
) -> AResult<(Vec<u32>, GenStats)> {
    // A caller-held `state` was sized against the pins of the scope it was made in, so the caller
    // must hold that scope across calls: a fresh one here would forget a chunk placement pinned.
    debug_assert_scope_for(vk);
    // The model's chunk cap, for a caller whose scope was made without it. Before placement,
    // which prices the chunk.
    pin_model_chunk_cap(cfg, vk);
    // Placement can allocate + upload (the pager arenas, a weight re-bind), i.e. it RECORDS on the
    // Vulkan command pool — so it takes a turn on the baton like any other GPU region. Scoped: the
    // baton is released before the runner starts stepping. See `StepGate`.
    //
    // A WARM call (`state.is_some()`) has every weight already resident, and the runner never calls
    // `bind_weight` again (see the `state.is_none()` init block in `generate_dense_backend`), so
    // building the full `vulkan_moe_binder` — which re-resolves the placement tiers and allocs a
    // Box — is pure per-turn waste. Skip it: a no-op binder that errors loudly if the invariant
    // ever breaks.
    let bind = if state.is_some() {
        warm_binder()
    } else {
        let _gp = req.and_then(|r| r.gate_pass());
        vulkan_moe_binder(vk, g, cfg, ec, true, want_ctx)?
    };
    let out = generate_dense_backend(
        vk, &*bind, g, cfg, ec, token_embd, ple, prompt, max_new, on_token, state, want_ctx,
        constraint, None, None, None, None, None, req,
    )?;
    // INFR_PAGER_STATS=1: cumulative hit/miss/eviction counters since this pager was installed
    // (persists across calls on the same session — see `MoePagerSession`). A no-op when no paged
    // model is loaded. Printed every call rather than gated to "last call only" since neither the
    // CLI's run/serve loop nor this function know which call is the process's last one.
    vk.print_moe_pager_stats();
    vk.print_dense_pager_stats();
    Ok(out)
}

/// Honest activation/scratch reservation for a DENSE model's placement decision: the transient
/// VRAM a resident session needs BEYOND weights + KV, at the largest shape it will ever run — a
/// full prefill chunk of `rows = min(ubatch, want_ctx)` rows (the runner chunks batched prefill at
/// INFR_UBATCH, default 1024; decode's single row is dwarfed by this).
///
/// Every term but one is per ROW of the prefill chunk (the exception is the decode logits row, a
/// fixed term below), and the whole estimate is now checked against the backend's own high-water
/// mark of live activation bytes at the end of every generation (see `Backend::activation_peak`
/// and the runner's `activation reserve too low` warning), so the numbers below are a fit to
/// measurements rather than an argument:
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
///   2-byte tile, which is no larger), so the term stops at [`NONFA_TILE_BIND_CAP`] a chunk.
///   Uniform-hd-128 no-SWA models (llama/qwen3) ride the single-pass flash tier: no score
///   tiles, only the (negligible) flash_pm/pl partials — term skipped.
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
///
/// Always taken at an EXPLICIT chunk height: every caller (the try-resident sweep, the streaming
/// budget, the context-fit math) walks [`ubatch_candidates`] rather than assuming the default
/// 1024-row chunk — assuming it is what let the KV-format decision and the placement decision
/// disagree.
pub(crate) fn dense_act_reserve_at(cfg: &Config, want_ctx: usize, ubatch: usize) -> u64 {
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
    let attn_s = if cfg.swa_window == 0 && cfg.max_head_dim() == 128 {
        0
    } else {
        let kv_span = if cfg.max_head_dim() == 128 {
            want_ctx.min(cfg.swa_window + ubatch)
        } else {
            want_ctx
        };
        (4 * cfg.n_head * kv_span.next_multiple_of(256)).min((NONFA_TILE_BIND_CAP / rows) as usize)
    };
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
    // Plus its attention out-gate pair (`qg` + `gate_a`), which every arch declares but only this
    // one makes big: qwen35 interleaves q and gate in one projection, so `qg` is DOUBLE the q
    // width and the umbrella's n_embd term no longer covers the three of them.
    let deltanet = if cfg.qwen35 {
        4 * (2 * cfg.q35_conv_channels()
            + cfg.ssm_d_inner
            + 2 * cfg.q35_num_k_heads() * cfg.q35_head_k_dim()
            + 2 * cfg.q35_num_v_heads() * cfg.q35_head_v_dim()
            + 2 * cfg.q35_num_v_heads())
            + 12 * cfg.n_head * cfg.max_head_dim()
    } else {
        0
    };
    // LFM's scratch (the runner's `lfm_scratch`): the B | C | X
    // in-projection (three n_embd), the conv output (n_embd) and the per-head gate logits.
    let shortconv = if cfg.lfm3 {
        4 * (4 * cfg.n_embd + cfg.n_head)
    } else {
        0
    };
    let per_row =
        (12 * cfg.n_ff + 96 * cfg.n_embd + attn_pv + attn_s + moe + deltanet + shortconv) as u64;
    (rows * per_row * ACT_RESERVE_PAD.0 / ACT_RESERVE_PAD.1).saturating_add(logits_row_bytes(cfg))
}

/// The device bytes of one session's decode logits row: the device-local buffer
/// [`logits::HostLogits::session_row`] gives the LM head, none when the session's pins say the
/// row is written to the host buffer directly (`logits.decode_row = direct`). Priced otherwise
/// even where the buffer is mapped device-local memory (the Intel Xe1 iGPU) and the head writes
/// it directly anyway, which only a live buffer can say; so a one-shot scope
/// ([`enter_backend_scope`], default pins, a multi-device wrapper) prices a row it places direct.
pub(crate) fn logits_row_bytes(cfg: &Config) -> u64 {
    if with_placement_pins(|p| p.logits_direct) {
        0
    } else {
        cfg.vocab as u64 * std::mem::size_of::<f32>() as u64
    }
}

/// The decode logits rows of `n_slots` sessions on one backend beyond the first, whose row
/// [`dense_act_reserve_at`] already prices: each slot holds a row of its own, while the activation
/// reserve is taken once per backend.
pub(crate) fn extra_slot_logits_rows(cfg: &Config, n_slots: usize) -> u64 {
    (n_slots.max(1) as u64 - 1).saturating_mul(logits_row_bytes(cfg))
}

/// What a forced layer-major prefill (`paging.layer_major = true`) holds on top of the
/// activation reserve: [`layer_major_act_bytes`] when the user forced it, else nothing. Unset
/// means "layer-major iff streaming", and the budgets that add this price a session that does not
/// stream. Every place that prices a session's reserve adds it, so they agree.
pub(crate) fn forced_layer_major_bytes(
    cfg: &Config,
    ec: &EngineConfig,
    want_ctx: usize,
    ubatch: usize,
) -> u64 {
    if ec.paging.layer_major == Some(true) {
        layer_major_act_bytes(cfg, want_ctx, ubatch)
    } else {
        0
    }
}

/// Activation bytes LAYER-MAJOR prefill holds ON TOP of [`dense_act_reserve_at`]: the residual
/// stream for the WHOLE prompt at once — one `[ubatch, n_embd]` f32 buffer per chunk, all live
/// across the layer boundary — where chunk-major keeps only the chunk it is running.
///
/// Priced at the full context because that is the longest prompt the session can be handed, and
/// these buffers are allocated mid-prefill out of whatever the arenas left: an under-reserve
/// surfaces as a VRAM-guard refusal on a long prompt, not as a smaller cache. A short prompt
/// really does allocate less, so on a session that never fills its window this is held back and
/// unused — the price of sizing an arena before the prompts arrive.
///
/// Zero when the session prefills chunk-major ([`layer_major_prefill`]).
pub(crate) fn layer_major_act_bytes(cfg: &Config, want_ctx: usize, ubatch: usize) -> u64 {
    let ctx = want_ctx.max(1);
    let ub = ubatch.clamp(1, ctx);
    ctx.div_ceil(ub) as u64 * ub as u64 * cfg.n_embd as u64 * 4
}

/// May this session prefill LAYER-MAJOR — every chunk through layer L before any chunk reaches
/// L+1 — instead of running the whole model per chunk? Whether a given prompt then does is
/// [`layer_major_this_prompt`].
///
/// The two orders compute the same thing; they differ in what they re-read. Chunk-major sweeps the
/// entire weight set once PER CHUNK, which is free when the weights are resident and is the whole
/// prefill cost when they stream: measured on Qwen3-14B Q8_0 at ctx 4096, the 1024-row default read
/// 25.26 GB against a single sweep's 6.32 GB, and prefilled 3.08x slower for it. Layer-major reads
/// one sweep regardless of chunk count, at the cost of holding every chunk's residual stream at once
/// ([`layer_major_act_bytes`]) — a trade that only pays when there is I/O to save, hence the default
/// of "on exactly when the weights stream" (and, per prompt, only when it can save a read).
///
/// `paging.layer_major` overrides in both directions (A/B, and the only way to put a RESIDENT model
/// on this path). Either way it needs a backend that carries a bound `Input` from one execute to the
/// next, which is what threads the residual stream between two layers' dispatches, and an
/// architecture whose layer stack can be entered past layer 0 at all (`spannable`).
pub(crate) fn layer_major_prefill(
    ec: &EngineConfig,
    caps: &infr_core::backend::Capabilities,
    streaming: bool,
    spannable: bool,
) -> bool {
    let want = ec.paging.layer_major.unwrap_or(streaming);
    if want && !spannable {
        // gemma4-E2B: its layer stack reads `per_layer_inp`, which the graph PROLOGUE builds, so a
        // span starting past layer 0 would read an unbound tensor. This is the gate — the matching
        // `assert!` in `build` is an internal invariant, and a streamed E2B model reached it as a
        // PANIC on an ordinary `bench`/`run` until this arm existed. (DeepSeek V4's wider residual
        // is carried by the spans themselves: `DecodeHandles::hc_resid`.)
        tracing::warn!(
            "layer-major prefill cannot split this architecture's layer stack (gemma4-E2B's \
             per-layer inputs are built by the graph prologue) — prefilling chunk-major"
        );
        return false;
    }
    if want && !caps.graph_input_inplace {
        // Only reachable through the explicit override on a wrapper backend (TP/EP/pipeline) —
        // the auto rule needs a dense pager, which those do not host. Say so rather than silently
        // running the other order.
        tracing::warn!(
            backend = caps.name,
            "layer-major prefill needs a backend that carries a bound graph Input across \
             executes; this one does not — prefilling chunk-major"
        );
        return false;
    }
    want
}

/// Does THIS prompt prefill layer-major, given whether the session would
/// ([`layer_major_prefill`])?
///
/// The auto rule runs it only where it can save a read: a prompt of more than one chunk, on a
/// cache that cannot hold every block. One chunk is one sweep in either order, and a cache with a
/// slot per block reads each block once per session whatever the order, so layer-major there only
/// adds a span per layer, each paying its own graph build, compile, scratch and blocking submit.
/// `paging.layer_major = true` still forces it (the A/B arm); `false` never arrives as wanted.
///
/// The activation reserve does not follow this per-prompt answer: it is priced for the session
/// ([`layer_major_act_bytes`]) because the arenas are sized before any prompt arrives, so a prompt
/// that runs chunk-major leaves it unused rather than short.
pub(crate) fn layer_major_this_prompt(
    ec: &EngineConfig,
    wanted: bool,
    n_chunks: usize,
    holds_every_block: bool,
) -> bool {
    wanted && (ec.paging.layer_major == Some(true) || (n_chunks > 1 && !holds_every_block))
}

/// Whether a prompt whose first prefill chunk is `first_chunk_rows` tall prefills layer-major
/// when `cfg`'s weights stream through the CPU's host arena (`Backend::host_streams`);
/// [`layer_major_this_prompt`] still asks for more than one chunk. `paging.layer_major`
/// overrides it either way.
///
/// **DeepSeek V4 only, deliberately.** It is the family this was built and measured for, and no
/// other family has been checked bit for bit against its chunk-major prefill on the CPU.
///
/// **A sole request only** (`shared` is a request that takes turns with others,
/// `RequestCtx::shares_gpu`, as `infr serve --parallel` makes). Only sole requests were
/// measured; a shared one prefills in shorter chunks (`device.ubatch_parallel`), and the
/// layer-major residency hints (hot-end inserts, the demotion of each finished layer) assume one
/// prefill owns the pool's recency order, where chunk-major's cold-end inserts were chosen to
/// leave other sessions' decode working sets alone.
///
/// **A first chunk of at least [`HOST_LAYER_MAJOR_MIN_ROWS`] only.** The gate reads the FIRST
/// chunk, whose height `dsv4_emit::prefill_chunk_rows` derives from the session's chunk height
/// and the prefill's START position: on a file with a CSA layer it shrinks the chunk as the
/// context grows. So a prompt prefilled from position 0 at the default height qualifies at any
/// length (its later chunks may shrink below the minimum and still run layer-major), while a turn
/// that extends a session from deep in its context may get a first chunk below the minimum and
/// prefill chunk-major (`layer_major_gate_follows_the_first_chunk` pins where). Measured on V4-Flash with a 12 GB
/// arena (`docs/perf/cpu.md` § "DeepSeek V4 prefill on the CPU"): at the default 1024-row chunk a
/// 1443-token prompt prefilled in 206.8 s layer-major, where chunk-major had spent 209.5 s on its
/// first chunk alone; in 32-row chunks a 69-token prompt was SLOWER layer-major (98.96 and 114.89
/// s against 91.59 s). A small chunk routes to a small part of each bank, so chunk-major re-reads
/// little per chunk, and what it re-reads it had read seconds before, which the OS file cache
/// largely still holds; layer-major's reads are all first reads.
pub(crate) fn host_layer_major(cfg: &Config, first_chunk_rows: usize, shared: bool) -> bool {
    cfg.deepseek4 && !shared && first_chunk_rows >= HOST_LAYER_MAJOR_MIN_ROWS
}

/// The shortest first prefill chunk [`host_layer_major`] runs layer-major. The two measured
/// heights are 32 rows (slower) and 1024 (faster); nothing between them was run, and this sits
/// between them so that a sole request keeps the order while V4's long-context shrink
/// (`dsv4_emit::prefill_chunk_rows`) leaves its first chunk at least this tall.
pub(crate) const HOST_LAYER_MAJOR_MIN_ROWS: usize = 256;

/// What a layer-major prefill may hold between layers for its whole segment of the prompt: the
/// residual stream (DeepSeek V4's `hc_mult` streams wide) and the chunk's embedded input rows.
/// Taken out of an automatic CPU arena too small for the weights ([`layer_major_carry_bytes`]);
/// `layer_major_segments_carry_one_gib_at_v4_flash_geometry` pins the rows it gives V4-Flash.
pub(crate) const LAYER_MAJOR_CARRY_BYTES: u64 = 1 << 30;

/// The bytes one prompt row costs a layer-major prefill between layers: the f32 residual stream
/// (`hc_mult` streams of `n_embd` on DeepSeek V4, one elsewhere), the embedded input row the first
/// span reads, and its token id and position.
pub(crate) fn layer_major_row_bytes(cfg: &Config) -> u64 {
    let streams = if cfg.deepseek4 { cfg.hc_mult as u64 } else { 1 };
    (streams + 1) * cfg.n_embd as u64 * 4 + 8
}

/// The most prompt rows one layer-major SEGMENT carries ([`layer_major_segments`]):
/// `paging.layer_major_rows` when set, else, on DeepSeek V4, as many as
/// [`LAYER_MAJOR_CARRY_BYTES`] holds at [`layer_major_row_bytes`]. Every other family carries the
/// whole prompt, as it always has (its residual is priced for the whole context by
/// [`layer_major_act_bytes`]).
pub(crate) fn layer_major_segment_rows(ec: &EngineConfig, cfg: &Config) -> usize {
    match ec.paging.layer_major_rows {
        Some(n) => n.max(1),
        None if cfg.deepseek4 => {
            usize::try_from(LAYER_MAJOR_CARRY_BYTES / layer_major_row_bytes(cfg))
                .unwrap_or(usize::MAX)
                .max(1)
        }
        None => usize::MAX,
    }
}

/// Group consecutive prefill `chunks` (`(start, end)` positions) into segments of at most
/// `max_rows` rows, as ranges of chunk indices; a chunk taller than `max_rows` is a segment alone.
/// A layer-major prefill runs each segment through every layer before the next segment starts, so
/// it holds one segment's residual streams at a time and sweeps the weights once per segment.
pub(crate) fn layer_major_segments(
    chunks: &[(usize, usize)],
    max_rows: usize,
) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let (mut first, mut rows) = (0, 0usize);
    for (i, &(s, e)) in chunks.iter().enumerate() {
        let r = e - s;
        if i > first && rows + r > max_rows {
            out.push(first..i);
            (first, rows) = (i, 0);
        }
        rows += r;
    }
    if first < chunks.len() {
        out.push(first..chunks.len());
    }
    out
}

/// The most one chunk's non-flash score tile allocates: Vulkan's `maxStorageBufferRange` is a
/// `u32`, so no device binds more, and the adapter takes another route (split-K, or the 2-byte
/// tile) where the 4-byte tile would pass it. A device with a smaller range only makes the
/// reserve an over-estimate.
pub(crate) const NONFA_TILE_BIND_CAP: u64 = u32::MAX as u64;

/// Safety pad on [`dense_act_reserve_at`]'s per-row terms, as `(numerator, denominator)`.
///
/// **What it covers.** The terms above name the pools a forward allocates, but WHICH pools it
/// allocates is a tier decision the Vulkan adapter takes per layer, per op, on row count / head
/// dim / mask / KV dtype / coopmat capability — and the per-arch algebra is fit to the graphs that
/// have been measured, not to the ones that have not. This pad is that distance.
///
/// **Sized by measurement, against the backend's own high-water mark** (`Backend::activation_peak`
/// — every row below is reproducible with `RUST_LOG=infr_llama=debug` on the run named, and the
/// runner warns when a peak lands above the reserve). Unpadded model against measured peak, all on
/// a 24 GiB 7900 XTX:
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
/// set it: their DeltaNet mixer and double-width q projection are named terms now, and the residue
/// is still the largest — which is the argument for deriving these bytes from the graph the runner
/// already builds rather than re-deriving them here (backlog B8).
const ACT_RESERVE_PAD: (u64, u64) = (3, 2);

/// Batched-prefill micro-batch: rows per prefill chunk (`device.ubatch` / `INFR_UBATCH`, else what
/// placement pinned, else the default for the backend class the current [`PlacementPins`] were
/// made for — [`default_ubatch_rows`], smaller on an INTEGRATED GPU). ONE reader funnel — the
/// prefill loop, the activation reserve, and the SWA ring sizing below all derive from this,
/// because the ring's correctness bound is "window + one whole prefill chunk".
///
/// **`ubatch_specified` IS needed.**
/// `INFR_UBATCH` is a two-consumer knob — the VALUE here, and the PRESENCE the placement
/// sweeps read ([`user_pinned_ubatch`]) — and the two DISAGREE about an unusable value, exactly as
/// the KV dtypes do. The old value site was
/// `.parse().ok().filter(|&v| v > 0).unwrap_or_else(pin/default)` and the old presence site was a
/// bare `is_err()` on the raw variable, so `INFR_UBATCH=0` (and `=abc`) yielded NO height
/// while still disabling the sweep. That is not a corner case: `infr … -u 0` is the DOCUMENTED
/// "stay adaptive" spelling and the CLI publishes it verbatim. Collapsing both readers onto
/// `device.ubatch.is_some()` would silently re-enable the residency sweep for it, so `DeviceCfg`
/// carries the presence flag separately and every input — valid value, `0`, garbage, unset — keeps
/// today's behaviour bit-for-bit (R1).
///
/// Whatever the height, the scope's model cap ([`moe_small_m_chunk_cap`], pinned by
/// [`enter_model_scope`] / [`PlacementPins::for_model`]) bounds it — an explicit `INFR_UBATCH`
/// included, since the cap keeps a chunk inside the range the small-m expert path was measured at
/// rather than tuning throughput.
pub(crate) fn ubatch_rows(ec: &EngineConfig) -> usize {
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
/// without a tuning layer, read as the parameter's default, on). The batched and paged expert
/// GEMMs are dp4a only, so this is the one fact [`moe_small_m_chunk_cap`] needs.
pub(crate) fn moe_experts_run_int8(be: &dyn Backend) -> bool {
    be.capabilities().i8_dot && be.moe_experts_int8().unwrap_or(true)
}

/// The prefill chunk cap a model needs on a Vulkan backend whose `moe.int8_experts` fact is
/// `moe_experts_int8` ([`moe_experts_run_int8`]), or `None`: an MoE model runs every `Op::MoeFfn`
/// through the small-m expert path, at any chunk height, when its expert widths fail
/// [`infr_core::tensor::moe_expert_gemm_widths_ok`] or when the backend runs no batched/paged int8
/// expert GEMM (`moe_experts_int8` false: `caps.i8_dot` off, or the `moe.int8_experts` tuning
/// switch turned off), so its chunks are held to
/// [`infr_core::tensor::MOE_SMALL_M_CHUNK_CAP`], the rows that path was measured at. Gate/up are
/// one GEMM of twice `n_ff_exp` when fused ([`Config::dual_moe`], as the runner emits them).
pub(crate) fn moe_small_m_chunk_cap(cfg: &Config, moe_experts_int8: bool) -> Option<usize> {
    let mc = cfg.moe.as_ref()?;
    let gate_up_width = if cfg.dual_moe() {
        2 * mc.n_ff_exp
    } else {
        mc.n_ff_exp
    };
    (!moe_experts_int8 || !infr_core::tensor::moe_expert_gemm_widths_ok(gate_up_width, cfg.n_embd))
        .then_some(infr_core::tensor::MOE_SMALL_M_CHUNK_CAP)
}

/// Pin [`moe_small_m_chunk_cap`] of `cfg` on a backend `be` on the current scope's pins: for a
/// Vulkan run of `cfg` whose scope was made without it. A scope serves one model; the cap only ever
/// lowers. Outside any scope it does nothing: the process-wide [`FALLBACK_PINS`] serve the CPU and
/// Metal, which this cap is not for, and every Vulkan entry point runs in a scope of its own.
pub(crate) fn pin_model_chunk_cap(cfg: &Config, be: &dyn Backend) {
    CURRENT_PINS.with(|c| {
        if let Some(p) = c.borrow().as_ref() {
            pin_moe_chunk_cap(p, cfg, moe_experts_run_int8(be));
        }
    });
}

/// Pin on `pins` the [`moe_small_m_chunk_cap`] of `cfg` on a backend whose `moe.int8_experts` fact
/// is `moe_experts_int8` (a no-op for a model that needs none).
fn pin_moe_chunk_cap(pins: &PlacementPins, cfg: &Config, moe_experts_int8: bool) {
    if let Some(cap) = moe_small_m_chunk_cap(cfg, moe_experts_int8) {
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
pub(crate) fn user_pinned_ubatch(ec: &EngineConfig) -> bool {
    ec.device.ubatch_specified
}

/// The SHRINK ladder the dense placement sweeps walk when the default prefill chunk's activation
/// reserve is what tips a model out of residency: 512 → 256 → 128 rows. A shorter chunk shrinks
/// both the activation reserve (whole-chunk scratch scales with rows) and the SWA ring rows
/// (`window + chunk`), and resident-at-512 decodes ~10x faster than streaming at the PCIe ceiling
/// — so trading prefill chunk height for residency is strictly the right call.
///
/// 128 is the floor: below it the per-dispatch launch overhead dominates prefill entirely.
pub(crate) const DENSE_UBATCH_LADDER: [usize; 3] = [512, 256, 128];

/// Every prefill chunk height a dense placement decision is allowed to settle on, TALLEST FIRST:
/// the current/default height ([`ubatch_rows`]) followed by the [`DENSE_UBATCH_LADDER`] rungs
/// BELOW it. A user-pinned `INFR_UBATCH` is authoritative — the sweeps skip themselves — so the
/// list is then just that one height.
///
/// **One ladder, two readers.** `vulkan_moe_binder`'s residency / streaming sweeps walk
/// this to pick a height, and `SeamModel::kv_fit_ctx` walks the SAME list to decide how much
/// context fits: a context is accepted when it fits at ANY height placement could settle on.
/// Before this was shared, the fit math priced the DEFAULT 1024-row chunk's reserve while
/// placement went on to pick 512 — the KV format was chosen against an assumption the very next
/// step abandoned (gemma-3-12b: an unnecessary q8 cache at ctx 131072, while f16 at a 512-row
/// chunk fits with room to spare). `dense_ubatch_ladder_is_the_only_one` guards the drift.
///
/// Filtering to heights `< ubatch_rows(ec)` matters on an INTEGRATED GPU, whose default chunk is
/// already below 512 ([`default_ubatch_rows`]): an unfiltered ladder would let a "shrink" sweep
/// RAISE the chunk past the watchdog-safe default and trip `VK_ERROR_DEVICE_LOST`.
pub(crate) fn ubatch_candidates(ec: &EngineConfig) -> Vec<usize> {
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
fn default_ubatch_rows(caps: &infr_core::backend::Capabilities) -> usize {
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
fn backend_chunk_scope(be: &dyn Backend, cfg: &Config) -> PlacementScope {
    use std::sync::atomic::Ordering::Relaxed;
    let pins = PlacementPins::for_model(&be.capabilities(), cfg, moe_experts_run_int8(be));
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
pub(crate) fn ubatch_rows_parallel(ec: &EngineConfig) -> usize {
    ec.device.ubatch_parallel
}

/// The placement decision the VRAM ladder pins for a session and then keeps STABLE for its whole
/// lifetime (set before the first KV allocation, never changed after — warm calls and rebuilt
/// graphs must agree with the buffers they were sized with): `ubatch`, the pinned prefill chunk
/// (rows) when the dense try-resident sweep found a smaller chunk is what makes a big model fully
/// resident (residency at a 512-row chunk decodes ~10x faster than streaming at the PCIe ceiling —
/// see `vulkan_moe_binder`'s dense tier). Read by [`ubatch_rows`] when INFR_UBATCH is unset, so the
/// prefill loop, the activation reserve, and the SWA ring sizing all agree on the same height. The
/// KV precision is not pinned: it is never lowered on its own, only by `INFR_KV_TYPE_K/V`.
///
/// Beside it, the session's DEFAULT prefill chunk (`default_ubatch`): what
/// [`ubatch_rows`] answers when nothing above pinned one, fixed when the pins are made
/// ([`PlacementPins::for_caps`]) from the class of the backend the session runs on. It used to be
/// a process-global published by the first Vulkan device the process opened, so a second backend
/// of another class (a CPU run beside an iGPU, a test binary that opened the iGPU first) took the
/// first one's chunk.
///
/// These were process-global `OnceLock`s, which LEAKED across models in a multi-model process
/// (`infr multi` hosts N models, each its own `DenseVulkanSession`, and the server runs their
/// generations CONCURRENTLY): a second model's `.set()` was a silent no-op, so it inherited model
/// A's pinned chunk height — which may not fit B's VRAM. They now live PER SESSION
/// (owned by `DenseVulkanSession`, entered via [`PlacementScope`] around each placement + generate),
/// so each model's ladder decision is isolated.
/// The chunk height has ONE exception to "set once, then stable": the runner's post-load
/// re-clamp ([`reclamp_ctx_to_live_room`]) may LOWER it, because the sweep that pinned it decided
/// against an estimate of the weight bytes and the re-clamp knows the real ones. It still runs
/// before the first KV allocation, so everything that reads the height — the prefill loop, the
/// activation reserve, the SWA ring sizing — still sees one value for the session's whole life.
/// `0` = unpinned (see [`repin_ubatch`]).
///
/// No `Default` outside tests: every set of pins names the backend it is for, so a Vulkan entry
/// point cannot silently take the discrete chunk on an integrated GPU.
pub(crate) struct PlacementPins {
    ubatch: std::sync::atomic::AtomicUsize,
    /// The model's prefill chunk cap ([`moe_small_m_chunk_cap`]), `0` for none: [`ubatch_rows`]
    /// answers at most this, whoever set the height, so the prefill loop, the activation reserve,
    /// the SWA ring and every fit estimate see the capped chunk. Set when the scope is made for a
    /// model ([`PlacementPins::for_model`], [`enter_model_scope`]) and only ever lowered.
    moe_chunk_cap: std::sync::atomic::AtomicUsize,
    /// The prefill chunk when nothing pinned one ([`default_ubatch_rows`] of the backend these
    /// pins were made for). Never changes after construction.
    default_ubatch: usize,
    /// Set by `SeamModel::clamp_default_ctx` when the resident default-context fit refused and
    /// `streamed_preload_fit` admitted a streamed dense window instead. Placement then takes the
    /// dense streaming tier rather than letting `dense_resident_fits` (which deliberately omits
    /// the post-KV reserve to keep resident-admitted sessions from flapping on small room
    /// jitter) override the streamed fit back to resident.
    dense_stream_fit: std::sync::OnceLock<()>,
    /// Has this session already reported an activation peak above what it reserved (the runner's
    /// `activation reserve too low` warning)? The condition persists for the session's whole life —
    /// the peak is a high-water mark and the reserve is fixed — so without a latch a server would
    /// repeat the same line on every request for as long as it runs.
    act_over_reserve_reported: std::sync::atomic::AtomicBool,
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
    host_tier_bytes: std::sync::atomic::AtomicU64,
    /// The system-RAM part of the KV cache placement checked beside that tier against its own
    /// reading of host memory (`0` when placement priced no spill), set with it. The re-clamp
    /// does not check that part again on its later reading ([`refuse_unpriced_kv`]): the tier was
    /// sized to leave exactly it, so a reading lower by a few MB would refuse a load placement
    /// already admitted, after the weights were uploaded.
    kv_spill_priced: std::sync::atomic::AtomicU64,
    /// The session's decode logits row is written to its host buffer directly
    /// (`logits.decode_row = direct`), so it holds no device bytes and the fit prices none
    /// ([`logits_row_bytes`]). `false` where the backend is not a known Vulkan one: priced.
    logits_direct: bool,
}

impl PlacementPins {
    /// Fresh pins (nothing pinned) for a session on a backend reporting `caps`: its default prefill
    /// chunk is that backend class's ([`default_ubatch_rows`]).
    pub(crate) fn for_caps(caps: &infr_core::backend::Capabilities) -> Self {
        Self {
            ubatch: Default::default(),
            moe_chunk_cap: Default::default(),
            default_ubatch: default_ubatch_rows(caps),
            dense_stream_fit: Default::default(),
            act_over_reserve_reported: Default::default(),
            host_tier_bytes: Default::default(),
            kv_spill_priced: Default::default(),
            logits_direct: false,
        }
    }

    /// These pins for a session on `vk`, whose `logits.decode_row` says whether its decode logits
    /// row takes device bytes ([`logits_row_bytes`]).
    pub(crate) fn with_decode_logits_of(mut self, vk: &infr_vulkan::VulkanBackend) -> Self {
        self.logits_direct = infr_vulkan::decode_logits_direct(vk);
        self
    }

    /// [`for_caps`](Self::for_caps) for a Vulkan session of the model `cfg` on a backend whose
    /// `moe.int8_experts` fact is `moe_experts_int8` ([`moe_experts_run_int8`]): its prefill chunk
    /// is capped as that model needs ([`moe_small_m_chunk_cap`]).
    pub(crate) fn for_model(
        caps: &infr_core::backend::Capabilities,
        cfg: &Config,
        moe_experts_int8: bool,
    ) -> Self {
        let pins = Self::for_caps(caps);
        pin_moe_chunk_cap(&pins, cfg, moe_experts_int8);
        pins
    }

    /// Whether `SeamModel::clamp_default_ctx` admitted this session via `streamed_preload_fit`.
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
fn in_placement_scope() -> bool {
    CURRENT_PINS.with(|c| c.borrow().is_some())
}

/// Debug check that the pins the current thread reads its default prefill chunk from were made for
/// a backend of `be`'s class: the scope's, or the fallback's when `be` is of the CPU's class. A
/// Vulkan entry point that forgot its scope runs an integrated GPU at the discrete chunk, which can
/// trip the GPU watchdog; this turns that into a failure in debug builds. Asks `be` for its
/// capabilities only in debug builds, so a release build pays nothing.
pub(crate) fn debug_assert_pins_for(be: &dyn Backend) {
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
    }
}

/// [`debug_assert_pins_for`], and that a [`PlacementScope`] is active at all: the check for the
/// Vulkan-only paths (placement, a session's generation), which never run on the fallback pins.
pub(crate) fn debug_assert_scope_for(be: &dyn Backend) {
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
pub(crate) fn enter_backend_scope(be: &dyn Backend) -> Option<PlacementScope> {
    if in_placement_scope() {
        debug_assert_pins_for(be);
        None
    } else {
        Some(PlacementScope::enter(std::sync::Arc::new(
            PlacementPins::for_caps(&be.capabilities()),
        )))
    }
}

/// [`enter_backend_scope`] for a Vulkan run of the model `cfg`: the scope in force (the caller's,
/// or a fresh one for `be`) gets that model's prefill chunk cap ([`moe_small_m_chunk_cap`]) before
/// anything reads a chunk height. A scope serves one model; the cap only ever lowers it.
pub(crate) fn enter_model_scope(be: &dyn Backend, cfg: &Config) -> Option<PlacementScope> {
    let scope = enter_backend_scope(be);
    pin_model_chunk_cap(cfg, be);
    scope
}

/// RAII guard binding `pins` as the current thread's placement scope. Every seam entry that runs a
/// placement decision or a runner step for a session (`DenseVulkanSession::generate*`, the
/// default-ctx clamp) enters one around its work so the free-function readers
/// ([`ubatch_rows`]) resolve against THAT session's pins. Restores the previous
/// scope on drop (scopes may nest — the clamp runs inside session construction).
pub(crate) struct PlacementScope {
    prev: Option<std::sync::Arc<PlacementPins>>,
}

impl PlacementScope {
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
fn pin_ubatch(rows: usize) {
    with_placement_pins(|p| {
        let _ = p.ubatch.compare_exchange(
            0,
            rows,
            std::sync::atomic::Ordering::Relaxed,
            std::sync::atomic::Ordering::Relaxed,
        );
    });
}

/// LOWER the pinned prefill chunk, overriding whatever the placement sweeps pinned — the runner's
/// post-load re-clamp only. A shorter chunk shrinks both the activation reserve and the SWA ring,
/// so it buys context; the sweeps chose their height against an ESTIMATE of the weight bytes,
/// and by here the real ones are known. Refuses to RAISE a height (that could outgrow buffers a
/// pre-load decision already sized, and on an integrated GPU it is the watchdog bound).
fn repin_ubatch_lower(rows: usize) {
    with_placement_pins(|p| {
        let cur = p.ubatch.load(std::sync::atomic::Ordering::Relaxed);
        if cur == 0 || rows < cur {
            p.ubatch.store(rows, std::sync::atomic::Ordering::Relaxed);
        }
    });
}

/// Claim the one-shot "activation reserve too low" report for the current session scope: `true`
/// exactly once, for the first caller that finds the peak above the reserve.
pub(crate) fn claim_act_over_reserve_report() -> bool {
    with_placement_pins(|p| {
        !p.act_over_reserve_reported
            .swap(true, std::sync::atomic::Ordering::Relaxed)
    })
}

/// Record the host memory the current session's weight-streaming host tier takes and the spilled
/// KV cache placement priced beside it (see [`PlacementPins`]'s `host_tier_bytes` and
/// `kv_spill_priced`).
fn pin_host_tier(tier_bytes: u64, kv_spill_priced: u64) {
    with_placement_pins(|p| {
        p.host_tier_bytes
            .store(tier_bytes, std::sync::atomic::Ordering::Relaxed);
        p.kv_spill_priced
            .store(kv_spill_priced, std::sync::atomic::Ordering::Relaxed);
    });
}

/// The system-RAM part of the KV cache placement priced beside the host tier for the current
/// session (`0` before any placement, or with no priced spill).
pub(crate) fn kv_spill_priced() -> u64 {
    with_placement_pins(|p| p.kv_spill_priced.load(std::sync::atomic::Ordering::Relaxed))
}

/// The host memory the current session's weight-streaming host tier takes, as placement recorded
/// it (`0` before any placement, or with no tier).
pub(crate) fn host_tier_bytes() -> u64 {
    with_placement_pins(|p| p.host_tier_bytes.load(std::sync::atomic::Ordering::Relaxed))
}

/// Whether `SeamModel::clamp_default_ctx` admitted this session through `streamed_preload_fit`.
pub(crate) fn dense_stream_fit_pinned() -> bool {
    with_placement_pins(PlacementPins::is_dense_stream_fit)
}

/// Pin the current session scope to the dense streaming tier (called when `clamp_default_ctx`
/// fell through from a refused resident fit to `streamed_preload_fit`). Idempotent (`OnceLock`).
pub(crate) fn pin_dense_stream_fit() {
    with_placement_pins(|p| {
        let _ = p.dense_stream_fit.set(());
    });
}

/// Does this model's V cache format follow its K format, whatever `INFR_KV_TYPE_V` says?
///
/// True for deepseek4: it has no V cache at all (its attention reads the K cache as V, see
/// [`kv_row_elems`]), so a V format would describe nothing. Every place a V format is chosen or
/// gates something — the runner's format pick, the SWA ring gate, Metal's mixed-format clamp, the
/// fit estimates — reads it through [`kv_v_fmt`] or this predicate, so the setting is
/// ignored the same way everywhere rather than half-honoured.
pub(crate) fn kv_v_follows_k(cfg: &Config) -> bool {
    cfg.deepseek4
}

/// The format the V side takes for `cfg`: `k_fmt` when [`kv_v_follows_k`], else `v_fmt`.
pub(crate) fn kv_v_fmt(cfg: &Config, k_fmt: DType, v_fmt: DType) -> DType {
    if kv_v_follows_k(cfg) {
        k_fmt
    } else {
        v_fmt
    }
}

/// Per-token (K, V) ELEMENT counts for layer `l` — the one answer to "how wide is a row of this
/// layer's KV cache", shared by the runner's allocation, the graph declaration, the fork/seed
/// copies and every footprint estimate. Multiply by a row count for a whole cache side.
///
/// DeepSeek2 MLA caches ONE compressed row per token (`kv_lora_rank + qk_rope_dim` — 576 on
/// V2-Lite) and has **no V cache at all**: V is an aliased prefix view of that same row, so the V
/// side is 0 elements and its buffer/tensor is a placeholder ([`kv_side_elems`]). Every other arch
/// stores `n_kv * head_dim` per side. Reading it off `layer_n_kv * layer_head_dim` for an MLA model
/// yields `1 * 192` — a third of what the kernels index — which is exactly what `SeamKv::fork`,
/// `SeamKv::seed_from` and the VRAM estimate each did while the allocation carried its own copy of
/// the branch (docs/backlog.md B41).
///
/// **deepseek32 (V3.2) puts its lightning indexer's SECOND cache on that free V side**: one
/// `indexer_head_size`-wide row per token per layer, on top of the compressed MLA row. It is a
/// genuinely independent per-token cache written by its own `Op::WriteKv` and read by
/// `Op::LightningIndexer`, and it is carried here — rather than as a third per-layer buffer — so
/// that the SIX sites this helper feeds (allocation, graph declaration, `SeamKv::fork`,
/// `SeamKv::seed_from`, and both VRAM estimates) size and copy it without any of them growing a
/// private branch. Under-reserving it is exactly the failure B41 records. The precedent is
/// `MixerW::DeltaNet`, which puts a qwen35 layer's recurrent `S` state in the same `v_cache[l]`
/// slot; the difference is that DeltaNet's state is fixed-size and this one is per-token, which is
/// what makes it fit the K side's own geometry.
///
/// The indexer cache **must never ring**: `Op::LightningIndexer` masks causally only, so position 0
/// stays eligible for every query row and every backend refuses a cache holding fewer rows than
/// `kv_len`. That is why it is sized off [`kv_rows_at`] like any full-context side — V3.2 has no
/// sliding-window layer, so `kv_rows_at` returns the whole context — and why the allocation asserts it
/// (see `generate_dense_backend`'s KV loop).
///
/// Recurrent-state layers (qwen35 DeltaNet, LFM short convolution) cache nothing per token, so
/// both counts are 0: their two buffers hold a fixed-size state instead
/// ([`Config::recurrent_state_elems`]), which the allocation and the graph declaration size
/// before they would read a row width.
///
/// **deepseek4 (V4) caches ONE `head_dim`-wide MQA row per token and has no V cache**: its raw
/// attention is `build_attn_mha(q, k_all, k_all, …)`, so K and V are the same rows. The emit writes
/// the row once and points `Op::Attention`'s `k_cache` and `v_cache` at the same tensor, which every
/// backend accepts (the CPU arm reads an aliased pair through one guard and dequantizes it once).
/// The V side has no rows: the graph declares no V tensor for a V4 layer (its `v_cache` handle IS
/// the K cache's) and the session's V buffer is an unbound placeholder. Its format follows K
/// ([`kv_v_follows_k`]).
///
/// The compressed caches (CSA/HCA/LID) and the compressor state rings a ratio-4 / ratio-128 layer
/// owns are NOT modelled here: they are per-layer (a ratio-0 layer has none), one row per BLOCK
/// rather than per token, and the rings are fixed-size. [`dsv4_comp_bufs`] owns their geometry.
pub(crate) fn kv_row_elems(cfg: &Config, l: usize) -> (usize, usize) {
    if cfg.deepseek2 {
        return (cfg.kv_lora_rank + cfg.qk_rope_dim, cfg.indexer_head_size);
    }
    if cfg.is_recurrent_layer(l) {
        return (0, 0);
    }
    if cfg.deepseek4 {
        // Read straight off `head_dim` rather than through `layer_head_dim`/`layer_n_kv`: those
        // route via `is_swa_layer`, which is TRUE for every V4 layer, and so would answer with
        // gemma4's `head_dim_swa`/`n_kv_swa` fields. They happen to equal `head_dim`/`n_kv` for
        // every non-gemma4 model, which is an accident this arch should not depend on.
        return (cfg.head_dim, 0);
    }
    let row = cfg.layer_n_kv(l) * cfg.layer_head_dim(l);
    (row, row)
}

/// One persistent buffer a DeepSeek V4 compressed layer owns beside its raw cache: a compressed
/// cache (`kv_hca`, `kv_csa`, `kv_lid` in `llama_kv_cache_dsv4`) or one half of a compressor's
/// state ring (`llama_dsv4_comp_state`'s kv or score tensor).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Dsv4CompBuf {
    pub(crate) dtype: DType,
    pub(crate) elems: usize,
    /// A state ring (f32, fixed size, reset with the session); `false` for a compressed cache.
    pub(crate) ring: bool,
}

impl Dsv4CompBuf {
    /// Bytes the session allocates for it.
    pub(crate) fn bytes(&self) -> usize {
        kv_side_bytes(self.dtype, self.elems)
    }
}

/// Buffers per compressor tier in [`dsv4_comp_bufs`]: the compressed cache, then the ring's kv
/// half, then its score half.
pub(crate) const DSV4_TIER_BUFS: usize = 3;

/// Layer `l`'s compressed-tier buffers for a `want_ctx`-token session whose raw cache is `k_fmt`,
/// in the order the graph declares and the session allocates them; empty for a ratio-0 layer and
/// for every other arch. The ONE answer to their geometry, shared by the allocation, the graph
/// declaration, `SeamKv::fork`, the reset and every footprint estimate.
///
/// Each compressor tier contributes [`DSV4_TIER_BUFS`] buffers:
/// - its compressed cache, one `width`-wide row per block of `ratio` positions,
///   `ceil(want_ctx / ratio)` rows (`dsv4_comp_size`), in `k_fmt`: the CPU attention's compressed
///   segment shares the raw cache's dtype (`check_attention`), as `llama_kv_cache_dsv4` builds
///   every tier with the same `type_k`. infr skips the reference's 256-row padding, which only
///   widens a masked view;
/// - the ring's kv and score halves, f32 `[state_rows, state_width]` each: `ratio` rows of `width`
///   for the non-overlapping HCA compressor, `2*ratio` rows of `2*width` for the overlapping
///   CSA and LID ones (`llama_kv_cache_dsv4`'s `csa_state` / `hca_state` / `lid_state`).
///
/// An HCA layer (ratio 128) has one tier at `head_dim`. A CSA layer (ratio 4) has two: its own at
/// `head_dim`, then the lightning indexer's at `indexer_head_size`.
pub(crate) fn dsv4_comp_bufs(
    cfg: &Config,
    l: usize,
    want_ctx: usize,
    k_fmt: DType,
) -> Vec<Dsv4CompBuf> {
    if !cfg.deepseek4 {
        return Vec::new();
    }
    let ratio = cfg.layer_compress_ratio(l);
    let tier = |ratio: usize, width: usize, overlap: bool| {
        let (state_rows, state_width) = if overlap {
            (2 * ratio, 2 * width)
        } else {
            (ratio, width)
        };
        let ring = Dsv4CompBuf {
            dtype: DType::F32,
            elems: state_rows * state_width,
            ring: true,
        };
        [
            Dsv4CompBuf {
                dtype: k_fmt,
                elems: want_ctx.div_ceil(ratio).max(1) * width,
                ring: false,
            },
            ring,
            ring,
        ]
    };
    match ratio as u32 {
        0 => Vec::new(),
        dsv4_plan::DSV4_HCA_RATIO => tier(ratio, cfg.head_dim, false).to_vec(),
        dsv4_plan::DSV4_CSA_RATIO => [
            tier(ratio, cfg.head_dim, true),
            tier(ratio, cfg.indexer_head_size, true),
        ]
        .concat(),
        _ => unreachable!("Config::from_gguf accepts compress ratios 0, 4 and 128 only"),
    }
}

/// Elements a KV side that the arch does NOT cache still allocates: MLA's V and deepseek4's V,
/// whose [`kv_row_elems`] count is 0. No backend ever indexes it (the MLA kernels read V as a
/// prefix of the K row; deepseek4's attention reads its K cache as V). MLA still declares and binds
/// a graph Input for the side; deepseek4 declares none (its layer's `v_cache` handle is the K
/// cache's) and leaves the buffer unbound. A zero-size allocation is not portable, so the
/// placeholder is a handful of elements, sized identically at the allocation and any declaration.
pub(crate) const KV_PLACEHOLDER_ELEMS: usize = 4;

/// A KV side's element count as DECLARED in the graph: `elems`, or the placeholder when the arch
/// does not cache that side at all (see [`KV_PLACEHOLDER_ELEMS`]).
pub(crate) fn kv_side_elems(elems: usize) -> usize {
    if elems == 0 {
        KV_PLACEHOLDER_ELEMS
    } else {
        elems
    }
}

/// Smallest KV-side allocation any backend will accept.
///
/// The floor has to be in BYTES rather than elements, because a block-quant format prices
/// [`KV_PLACEHOLDER_ELEMS`] at zero bytes (`kv_fmt_bytes(Q8_0, 4)` is `4 / 32 * 34`) and a
/// zero-size allocation is refused outright by the Vulkan allocator.
const KV_MIN_SIDE_BYTES: usize = 4;

/// Bytes to ALLOCATE for one KV side holding [`kv_side_elems`]`(elems)` values of `fmt`, floored at
/// [`KV_MIN_SIDE_BYTES`]. A side the arch really caches is far past that floor at any usable
/// context; only the placeholder ever meets it.
pub(crate) fn kv_side_bytes(fmt: DType, elems: usize) -> usize {
    kv_fmt_bytes(fmt, kv_side_elems(elems)).max(KV_MIN_SIDE_BYTES)
}

/// Layout half of the Q8_0 / block-quant KV gate — every layer's KV row must be whole 32-elem
/// blocks. Pure geometry: it says the format *fits* the rows, not that this model may use it (an
/// MLA session is held to f16 by [`mla_kv_fmt`]).
pub(crate) fn kv_row_align_ok(cfg: &Config) -> bool {
    (0..cfg.n_layer).all(|l| {
        let (k, v) = kv_row_elems(cfg, l);
        // A V4 compressed cache takes the raw cache's format, so its rows are held to it too; at
        // a one-token context each compressed cache is exactly one row.
        let comp_ok = dsv4_comp_bufs(cfg, l, 1, DType::F32)
            .iter()
            .filter(|b| !b.ring)
            .all(|b| b.elems.is_multiple_of(32));
        k.is_multiple_of(32) && v.is_multiple_of(32) && comp_ok
    })
}

/// Layout half of the TurboQuant KV gate: every layer's cache row is whole 128-element groups
/// (a WHT group is a 128-element slice of the row). A V4 compressed cache takes the raw cache's
/// format, so its rows are held to it too, the LID cache's indexer-wide row among them.
pub(crate) fn kv_turbo_align_ok(cfg: &Config) -> bool {
    (0..cfg.n_layer).all(|l| {
        let comp_ok = dsv4_comp_bufs(cfg, l, 1, DType::F32)
            .iter()
            .filter(|b| !b.ring)
            .all(|b| b.elems.is_multiple_of(128));
        cfg.layer_head_dim(l).is_multiple_of(128) && comp_ok
    })
}

/// The KV formats an MLA (deepseek2) session may actually run with on `backend`, given the pair
/// the dtype ladder resolved.
///
/// The GPU MLA kernels type the cache f16 UNCONDITIONALLY — `mla.comp`'s `kread` is
/// `unpackHalf2x16`, Metal's `mla_f16kv_one` takes `device const half*` — so any other dtype is
/// REINTERPRETED rather than converted: silent wrong output, no error. (The CPU `Op::Mla` arm
/// dequantizes through its own closure and is dtype-correct, which is why a CPU-vs-GPU parity run
/// would show a correct oracle beside a wrong GPU and read as a kernel bug — docs/backlog.md B42.)
///
/// So on every backend but `cpu`, a deepseek2 session is f16 on both sides. A format the USER named
/// is REFUSED rather than downgraded behind their back; a format nothing asked for (the ladder's
/// own default) is forced.
pub(crate) fn mla_kv_fmt(
    cfg: &Config,
    backend: &str,
    ec: &EngineConfig,
    k_fmt: DType,
    v_fmt: DType,
) -> AResult<(DType, DType)> {
    if !cfg.deepseek2 || backend == "cpu" {
        return Ok((k_fmt, v_fmt));
    }
    let named = |dt: Option<DType>| matches!(dt, Some(dt) if dt != DType::F16);
    if named(ec.kv.type_k) || named(ec.kv.type_v) {
        return Err(anyhow!(
            "deepseek2 (MLA) KV cache is f16-only on the {backend} backend: its attention kernel \
             reads the compressed KV row as f16 and would reinterpret any other dtype. Requested \
             k={:?} (INFR_KV_TYPE_K), v={:?} (INFR_KV_TYPE_V) — unset them, ask for f16, or \
             run this model on the CPU backend, which dequantizes every KV dtype.",
            ec.kv.type_k,
            ec.kv.type_v
        ));
    }
    Ok((DType::F16, DType::F16))
}

/// Row capacity of layer `l`'s K/V cache at context `want_ctx`, for prefill chunk height
/// `ubatch`. With `ring` (SWA ring sizing on for this session — see [`kv_ring_wanted`] + the
/// backend's `Capabilities::kv_swa_ring`), a sliding-window layer allocates only
/// `min(want_ctx, round64(window + ubatch))` rows and the backends write/read position `p` at row
/// `p % rows` (WriteKv/Attention ring semantics).
///
/// Correctness bound: during one forward of `B <= ubatch` rows starting at position `p0`, the
/// oldest position any query's window reaches is `p0 + 1 - window` and the newest written is
/// `p0 + B - 1` — at most `window + B - 1 <= window + ubatch` distinct live positions, so a ring
/// of `window + ubatch` rows never recycles a row the sliding-window mask hasn't ALREADY excluded
/// (that mask discards everything older than `pos - window`); attention output is therefore
/// identical to the full-context cache. Global (non-SWA) layers keep full `want_ctx` rows.
///
/// A live slot passes the height its rings were sized with (`SeamKv::ubatch`); placement passes
/// [`ubatch_rows`] or the candidate height it is pricing.
///
/// `row_align` is the backend's `Backend::kv_row_align`: from the context length it names
/// (`KvRowAlign::from_ctx`) the capacity is rounded up to its multiple, so a backend whose
/// attention reads whole KV blocks finds every row it reads allocated; a shorter `want_ctx` keeps
/// the rows it asked for, rings included. The extra rows are capacity only (the session's context
/// stays `want_ctx`).
pub(crate) fn kv_rows_at(
    cfg: &Config,
    l: usize,
    want_ctx: usize,
    ring: bool,
    ubatch: usize,
    row_align: KvRowAlign,
) -> usize {
    let rows = if ring && cfg.is_swa_layer(l) {
        want_ctx.min((cfg.swa_window + ubatch).next_multiple_of(64))
    } else {
        want_ctx
    };
    row_align.capacity(want_ctx, rows)
}

/// The rows the shortest sliding-window ring holds in a slot of `max_ctx` tokens whose prefill
/// chunk is `ubatch` rows, on a backend whose cache rows align to `row_align`
/// (`Backend::kv_row_align`), or `None` for a model with no window layer. A slot that has written
/// past that many positions has wrapped the ring and recycled its earliest rows.
pub fn window_ring_rows(
    cfg: &Config,
    max_ctx: usize,
    ubatch: usize,
    row_align: KvRowAlign,
) -> Option<usize> {
    (0..cfg.n_layer)
        .filter(|&l| cfg.is_swa_layer(l))
        .map(|l| kv_rows_at(cfg, l, max_ctx, true, ubatch, row_align))
        .min()
}

/// How the backend a session runs on sizes its KV cache: every layer's row capacity rounded up to
/// `rows` (`Backend::kv_row_align`, see [`kv_rows_at`]), and what the device commits for each
/// buffer, `commit` (`Backend::kv_alloc_cost`). The footprint estimates take both; the allocation
/// itself asks for the padded rows and leaves the rest to the allocator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KvAlign {
    pub(crate) rows: KvRowAlign,
    pub(crate) commit: KvAllocCost,
}

impl KvAlign {
    /// No rounding at all: the CPU backend's, and what a sizing decision without a backend prices.
    pub(crate) const NONE: KvAlign = KvAlign {
        rows: KvRowAlign::NONE,
        commit: KvAllocCost::IDENTITY,
    };

    /// How `be` sizes a KV cache.
    pub(crate) fn of(be: &(impl Backend + ?Sized)) -> KvAlign {
        KvAlign {
            rows: be.kv_row_align(),
            commit: be.kv_alloc_cost(),
        }
    }
}

/// Bytes of device memory one session slot's KV cache takes: every buffer of [`kv_slot_allocs`],
/// each priced at what the device commits for it (`align.commit`), so the figure every fit and
/// placement decision compares against a budget is the allocation itself and not a model of it.
/// `align` is the [`KvAlign`] of the backend the session will run on.
///
/// The recurrent-state snapshot is in it although a slot allocates that on first use: a context
/// sized to fill the device has to leave room for it. That is where this differs from the refuse
/// rung's floor ([`kv_floor_alloc_bytes`]), which lists only what the runner's init allocates.
///
/// On Vulkan every KV buffer has its own allocation, and `align.commit` is the driver's rounding
/// and per-allocation cost as the backend measured them off its own heap usage. Measured on the
/// integrated GPU only, where they match each buffer exactly; the device's free memory still drops
/// by a few KB a buffer more than that, unexplained and unpriced (docs/backlog.md B13), and a
/// driver the probe cannot measure is priced by a guess.
pub(crate) fn kv_bytes_estimate_fmt(
    cfg: &Config,
    want_ctx: usize,
    ring: bool,
    ubatch: usize,
    align: KvAlign,
    k_fmt: DType,
    v_fmt: DType,
) -> u64 {
    let committed = |bytes: usize| align.commit.committed(bytes as u64);
    kv_slot_allocs(cfg, want_ctx, ring, ubatch, align.rows, k_fmt, v_fmt)
        .map(|(a, b)| committed(a) + committed(b))
        .sum()
}

/// The `BufferUsage::KvCache` allocations the runner's cold init makes for one slot, in bytes, in
/// the `(bytes, bytes)` form the KV guard reads ([`refuse_unallocatable_kv`]), in the order the
/// cold init makes them:
///
/// - first `cfg.n_layer` entries, layer by layer: its two cache buffers
///   ([`kv_layer_alloc_bytes`]), which `SeamKv::fork` also allocates through;
/// - then a DeepSeek V4 compressed layer's block caches and rings ([`dsv4_comp_allocs`]), layer by
///   layer.
///
/// The cold init allocates its K/V pairs from the leading `cfg.n_layer` entries of this list.
pub(crate) fn kv_init_allocs(
    cfg: &Config,
    want_ctx: usize,
    ring: bool,
    ubatch: usize,
    row_align: KvRowAlign,
    k_fmt: DType,
    v_fmt: DType,
) -> impl Iterator<Item = (usize, usize)> + '_ {
    (0..cfg.n_layer)
        .map(move |l| kv_layer_alloc_bytes(cfg, l, want_ctx, ring, ubatch, row_align, k_fmt, v_fmt))
        .chain((0..cfg.n_layer).flat_map(move |l| dsv4_comp_allocs(cfg, l, want_ctx, k_fmt)))
}

/// Every `BufferUsage::KvCache` allocation one session slot can make, in the form
/// [`kv_init_allocs`] gives: those, then the snapshot of each recurrent layer's state
/// ([`kv_recurrent_alloc_bytes`]), which `snapshot_delta` allocates on first use.
pub(crate) fn kv_slot_allocs(
    cfg: &Config,
    want_ctx: usize,
    ring: bool,
    ubatch: usize,
    row_align: KvRowAlign,
    k_fmt: DType,
    v_fmt: DType,
) -> impl Iterator<Item = (usize, usize)> + '_ {
    kv_init_allocs(cfg, want_ctx, ring, ubatch, row_align, k_fmt, v_fmt)
        .chain((0..cfg.n_layer).filter_map(|l| kv_recurrent_alloc_bytes(cfg, l)))
}

/// Config/env-level gate for SWA ring KV sizing, shared by the runner's allocation and the
/// KV-footprint ESTIMATES (ctx clamp, dense/MoE placement) so they price the same allocation the
/// runner will make. The runner additionally requires the backend capability
/// (`Capabilities::kv_swa_ring`) and the FINAL per-side KV formats; this checks the env-requested
/// formats (a format the runner gates back to f16 stays ring-capable, so the estimate is only
/// ever conservative). Gated OFF for:
///   - non-SWA models (no window — nothing to ring);
///   - DiffusionGemma (its canvas denoise attends a fixed bidirectional `[lo, kv_len)` range that
///     is NOT a per-query sliding window, so the ring's mask-already-excludes-it argument doesn't
///     hold there);
///   - non-f16/q8 KV formats (the low-bit block quants / bf16 / f32 / turbo read the cache
///     through a dequant-the-prefix prepass sized in positions, and their static-only writes
///     never learned the ring split — they keep full-context caches, documented scope gate);
///   - `kv.ring = false` (`INFR_NO_KV_RING=1`, A/B and escape hatch).
pub(crate) fn kv_ring_wanted(cfg: &Config, ec: &EngineConfig) -> bool {
    // Not-supplied = the f16 default = ring-capable; otherwise the requested format must PARSE to
    // f16 or q8 (a name the runner would not recognize either is not ring-capable — the
    // `specified && dtype.is_none()` case). The dtype comes from the ONE shared
    // spelling table (`budget::parse_kv_dtype`, now applied in the config's env layer), so adding
    // an alias cannot make this gate and the runner disagree.
    let fmt_ok = |specified: bool, dt: Option<DType>| {
        !specified || matches!(dt, Some(DType::F16 | DType::Q8_0))
    };
    cfg.swa_window > 0
        && !cfg.diffusion_gemma
        && ec.kv.ring
        && fmt_ok(ec.kv.type_k_specified, ec.kv.type_k)
        && (kv_v_follows_k(cfg) || fmt_ok(ec.kv.type_v_specified, ec.kv.type_v))
}

/// The smallest context a session is worth opening with. A window below this is useless for any
/// real prompt, so it is the line between "clamp the default context" and "this model cannot be
/// served on this device at all" (`SeamModel::clamp_default_ctx`'s refuse rung), and the floor
/// every derived per-slot / fractional window is held to.
pub(crate) const MIN_SESSION_CTX: usize = 1024;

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
pub(crate) fn placement_ring(cfg: &Config, ec: &EngineConfig, k_fmt: DType, v_fmt: DType) -> bool {
    kv_ring_wanted(cfg, ec)
        && matches!(k_fmt, DType::F16 | DType::Q8_0)
        && matches!(kv_v_fmt(cfg, k_fmt, v_fmt), DType::F16 | DType::Q8_0)
}

/// Bytes a FULLY-RESIDENT dense session needs at one EXPLICIT prefill chunk height and KV format
/// pair: weights + the exact KV allocation ([`kv_bytes_estimate_fmt`]) + the activation reserve
/// ([`dense_act_reserve_at`]). The arithmetic both the fit math and the placement sweep compare
/// against the ceiling, in one place so the two cannot price a session differently.
pub(crate) fn dense_resident_need(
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
pub(crate) fn dense_placement_fits(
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
pub(crate) fn dense_resident_fits(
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
/// none of them does (the caller streams). The rung the placement sweep settles on — and the same
/// walk [`kv_fit_ctx_for`] makes when it decides a context fits.
pub(crate) fn dense_resident_rung(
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
pub(crate) fn dense_stream_budget_at(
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
pub(crate) fn stream_layer_major_bytes(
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
/// past the reserve ([`staging_past_reserve`]) and the snapshot's `post_kv_reserve`), the layer-major
/// prefill's residual stream ([`stream_layer_major_bytes`] — a streamed session prefills
/// layer-major unless `paging.layer_major = false`, and those buffers are allocated AFTER the
/// arenas out of the same VRAM), the KV cache ([`kv_bytes_estimate_fmt`]) and the per-chunk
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
pub(crate) fn dense_stream_fit_ctx(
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
pub(crate) fn dense_stream_fit_rung(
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
#[allow(clippy::too_many_arguments)]
pub(crate) fn pin_streamed_fit_rung(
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
pub(crate) fn dense_stream_spill_budget_at(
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
pub(crate) struct DenseStreamGroup {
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
pub(crate) fn dense_stream_groups(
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
pub(crate) fn dense_stream_pools(groups: &[DenseStreamGroup]) -> Vec<(DType, usize, usize)> {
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
pub(crate) fn dense_stream_plan(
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
fn dense_stream_floor_slots(n_blocks: usize) -> usize {
    2.min(n_blocks).max(1)
}

/// The least arena a set of dense pools can run in: every pool at its
/// [`dense_stream_floor_slots`], in bytes.
pub(crate) fn dense_stream_floor(pools: &[(DType, usize, usize)]) -> u64 {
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
pub(crate) fn dense_stream_pool_slots(pools: &[(DType, usize, usize)], budget: u64) -> Vec<usize> {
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
/// [`moe_max_slot`]; 0 with no pools.
pub(crate) fn dense_stream_max_slot(pools: &[(DType, usize, usize)]) -> u64 {
    pools
        .iter()
        .map(|&(_, stride, _)| stride as u64)
        .max()
        .unwrap_or(0)
}

/// Bytes left for the MoE expert banks after the bytes a paged placement holds back beside them:
/// the resident weights at the arena floor plus pre-load overhead ([`moe_resident_load_held`],
/// not their raw footprint), the upload staging past the reserve ([`staging_past_reserve`]), the
/// reserve the post-load re-clamp holds for the driver's own later allocations
/// (`vram.post_kv_reserve`), this model's KV cache (`kv`) and
/// its activation reserve (`act`, [`dense_act_reserve_at`] at the session's context and chunk,
/// the same reserve the dense placement charges, its expert scratch included), against the
/// allocator's ceiling like every other budget here, with [`net_of_preload_weight_overhead`]
/// netted out so the expert banks or pager arenas do not over-commit past the arena-tail and
/// driver-memory overhead. The pager's upload ring is not charged here: a paged placement takes
/// it out of this budget before splitting the arenas (at the price the guard charges for it,
/// [`staging_ring_vram_charge`]), and the fit holds it ([`paged_load_held`]), so a grant spent
/// whole leaves exactly what the fit held back. `None` when those bytes and the cache do not fit,
/// which is not a paging decision but a hard error (dense layer streaming does not cover an MoE
/// model's dense part).
pub(crate) fn moe_expert_budget(
    vram: &infr_vulkan::VramInfo,
    resident: u64,
    staging: u64,
    kv: u64,
    act: u64,
) -> Option<u64> {
    let room = vram.alloc_room();
    let base = resident
        .saturating_add(staging)
        .saturating_add(vram.post_kv_reserve)
        .saturating_add(kv);
    (base <= room).then(|| {
        net_of_preload_weight_overhead(
            room.saturating_sub(base.saturating_add(act)),
            vram.weight_overhead_bp,
        )
    })
}

/// Plan 14 Q's safe-point promotion: the slack a promotion must leave beyond the layer's banks
/// and the observed activation peak — allocator block tails, driver-side memory and the next
/// forward's small allocations.
const MOE_PROMOTE_SLACK: u64 = 64 << 20;

/// How long after a qualifying room reading a second reading must confirm it before a layer is
/// promoted, so a one-off figure (another process freeing and re-taking memory, a transient
/// allocator block) cannot promote a layer the next forward then has to do without. Paid only when
/// a layer actually fits, at a safe point in a generate call's tail — never in a forward.
const MOE_PROMOTE_CONFIRM: std::time::Duration = std::time::Duration::from_millis(25);

/// How long a refused promotion backs the policy off before it asks the allocator again. Promotion
/// is an optimization a run may never get; a driver that refuses once is not worth asking on every
/// safe point.
const MOE_PROMOTE_RETRY: std::time::Duration = std::time::Duration::from_secs(5);

/// The next paged MoE layer a live room of `room` bytes can promote: the first layer whose banks
/// fit beside the observed activation peak and `slack`, at the exact byte. `layer_banks` is the
/// resident bytes of each candidate (the backend's still-paged layers, in layer order). `None`
/// when none fits. Pure, so the boundary is tested on scripted rooms without a GPU.
pub(crate) fn next_promotable(
    room: u64,
    layer_banks: &[u64],
    act_peak: u64,
    slack: u64,
) -> Option<usize> {
    let hold_back = act_peak.saturating_add(slack);
    layer_banks
        .iter()
        .position(|&banks| banks.saturating_add(hold_back) <= room)
}

/// Two room readings a [`MOE_PROMOTE_CONFIRM`] apart: the candidate the second reading still
/// admits, or `None` when either reading does not. `sleep` is injected so the policy's tests run
/// the interval instantly; production passes [`std::thread::sleep`] at [`MOE_PROMOTE_CONFIRM`].
fn confirm_promotion(
    mut read: impl FnMut() -> u64,
    mut candidate: impl FnMut(u64) -> Option<usize>,
    mut sleep: impl FnMut(),
) -> Option<usize> {
    candidate(read())?;
    sleep();
    candidate(read())
}

/// The session's safe-point promotion state (plan 14 Q), built once at cold init when — and only
/// when — the policy is allowed to run. `None` is the disarmed case: unified memory, no live VRAM
/// budget, an explicit `paging.cache` (which pins paging), or no expert layer paged.
#[derive(Clone)]
pub(crate) struct MoePromotion {
    /// [`room_with_reclaimable`] when the load finished. A promotion budgets the DELTA above this,
    /// read the same way, so a release of held memory in between (which turns reclaimable bytes
    /// into room) is not counted as freed, and it only spends room freed since the load — never
    /// room the placement decision already reserved. Recomputing `moe_expert_budget` here instead
    /// would double-count the resident weights, staging, reserve and KV a live `available` has
    /// already had taken out.
    baseline: u64,
    /// After a refused allocation, the next instant the policy may ask the allocator again.
    retry_at: Option<std::time::Instant>,
}

impl MoePromotion {
    /// The state a cold init arms, or `None` when the policy must stay off.
    pub(crate) fn load(be: &dyn Backend, ec: &EngineConfig) -> Option<Self> {
        Self::new(
            be.moe_paged_layers().len(),
            be.capabilities().unified_memory,
            be.live_budget(),
            ec.paging.cache.is_some(),
            room_with_reclaimable(be),
        )
    }

    /// [`Self::load`] over its inputs, split out so the disarms are tested without a backend.
    fn new(
        paged_layers: usize,
        unified_memory: bool,
        live: bool,
        explicit_cache: bool,
        baseline: Option<u64>,
    ) -> Option<Self> {
        if paged_layers == 0 || unified_memory || !live || explicit_cache {
            return None;
        }
        Some(Self {
            baseline: baseline?,
            retry_at: None,
        })
    }

    /// Whether a refused allocation still backs off at `now`.
    fn may_ask(&self, now: std::time::Instant) -> bool {
        self.retry_at.is_none_or(|at| now >= at)
    }

    /// Record a refused allocation: no further attempt before [`MOE_PROMOTE_RETRY`].
    fn refused(&mut self, now: std::time::Instant) {
        self.retry_at = Some(now + MOE_PROMOTE_RETRY);
    }
}

/// One safe-point evaluation: the layer to promote, when the room freed since load holds its banks
/// beside the observed peak and a slack, confirmed by a second reading. `room` and `layers` are
/// read through the backend at call time; `sleep` is the confirmation interval.
fn plan_promotion(
    promo: &mut MoePromotion,
    now: std::time::Instant,
    mut room: impl FnMut() -> Option<u64>,
    act_peak: Option<u64>,
    layers: Vec<PagedMoeLayer>,
    mut sleep: impl FnMut(),
) -> Option<PagedMoeLayer> {
    if layers.is_empty() || !promo.may_ask(now) {
        return None;
    }
    let act_peak = act_peak?;
    let banks: Vec<u64> = layers.iter().map(|l| l.bytes).collect();
    let baseline = promo.baseline;
    let picked = confirm_promotion(
        || room().unwrap_or(baseline).saturating_sub(baseline),
        |room| next_promotable(room, &banks, act_peak, MOE_PROMOTE_SLACK),
        &mut sleep,
    )?;
    layers.into_iter().nth(picked)
}

/// Plan 14 Q at a safe point: promote the next paged MoE expert layer the room freed since load
/// can hold. Called at the end of a generate call and once between a bench's warm-up and its timed
/// reps — never inside a forward. The request's step gate is taken around the promotion (the
/// backend does not serialise executes itself), so a promotion cannot land between another
/// request's snapshot and its paged-or-resident decision.
pub(crate) fn promote_moe_expert_layer(
    be: &dyn Backend,
    promotion: &mut Option<MoePromotion>,
    req: Option<&crate::sampling::RequestCtx>,
) {
    let Some(promo) = promotion.as_mut() else {
        return;
    };
    let now = std::time::Instant::now();
    let Some(layer) = plan_promotion(
        promo,
        now,
        || room_with_reclaimable(be),
        be.activation_peak(),
        be.moe_paged_layers(),
        || std::thread::sleep(MOE_PROMOTE_CONFIRM),
    ) else {
        return;
    };
    let _gp = req.and_then(|r| r.gate_pass());
    match be.promote_paged_moe_layer(layer.layer, &layer.buf_ids) {
        Ok(()) => {
            promo.retry_at = None;
            tracing::info!(
                "MoE placement: promoted expert layer {} into VRAM ({:.2} GB); {} expert layer(s) \
                 still paged",
                layer.layer,
                layer.bytes as f64 / 1e9,
                be.moe_paged_layers().len(),
            );
        }
        Err(e) => {
            promo.refused(now);
            tracing::warn!(
                "MoE placement: could not promote expert layer {} ({e}); leaving it paged",
                layer.layer
            );
        }
    }
}

/// How long the first-load MoE placement re-reads the device's free VRAM before deciding to page or
/// refuse, and the interval between those reads. The reading is `heapBudget - heapUsage`, which
/// counts a process that has just exited until its driver releases the memory; a run started within
/// ~150 ms of one can see a stale figure and page every expert layer for its whole life, or be
/// refused outright on a smaller card (`docs/internals/disk-streaming.md` §3.8). The wait is
/// entered only when the first reading would page or refuse, so a healthy load never pays it.
const VRAM_SETTLE_BOUND: std::time::Duration = std::time::Duration::from_millis(1000);
const VRAM_SETTLE_STEP: std::time::Duration = std::time::Duration::from_millis(25);

/// The number of reads [`settle_vram_reading`] may make: the first one plus one per
/// [`VRAM_SETTLE_STEP`] inside [`VRAM_SETTLE_BOUND`]. Derived from the two so they cannot drift.
fn vram_settle_reads() -> usize {
    (VRAM_SETTLE_BOUND.as_millis() / VRAM_SETTLE_STEP.as_millis()) as usize + 1
}

/// Re-read a short VRAM reading until the placement decision it implies improves, returning the
/// accepted reading and how many reads it took — or the last reading once [`VRAM_SETTLE_BOUND`]
/// (or [`vram_settle_reads`]) runs out. `improved` is the decision itself: the caller checks the
/// budget / rung it is about to decide on, so "improved" means the outcome, not a byte figure.
/// `sleep` is injected so a test can run the whole bound instantly; production passes
/// [`std::thread::sleep`] at [`VRAM_SETTLE_STEP`].
fn settle_vram_reading(
    mut read: impl FnMut() -> infr_vulkan::VramInfo,
    mut improved: impl FnMut(&infr_vulkan::VramInfo) -> bool,
    mut sleep: impl FnMut(),
) -> (infr_vulkan::VramInfo, usize) {
    let started = std::time::Instant::now();
    let mut reads = 0usize;
    loop {
        let vram = read();
        reads += 1;
        // `reads` bounds a device whose reads take no time (and the tests' no-op sleeper); the
        // wall clock bounds one whose reads are slow.
        if improved(&vram) || reads >= vram_settle_reads() || started.elapsed() >= VRAM_SETTLE_BOUND
        {
            return (vram, reads);
        }
        sleep();
    }
}

/// An MoE session's KV cache and activation reserve at a prefill chunk of `ubatch` rows, the two
/// things [`moe_expert_budget`] charges beside the resident weights: the cache at the ring rows
/// that chunk gives ([`moe_kv_estimate`]), and [`dense_act_reserve_at`] plus, when the user forced
/// layer-major prefill, its whole-prompt residual stream, as [`dense_placement_fits`] prices them.
pub(crate) fn moe_kv_and_act_at(
    cfg: &Config,
    ec: &EngineConfig,
    want_ctx: usize,
    ubatch: usize,
    align: KvAlign,
) -> (u64, u64) {
    let kv = moe_kv_estimate(cfg, ec, want_ctx, kv_ring_wanted(cfg, ec), ubatch, align);
    (
        kv,
        dense_act_reserve_at(cfg, want_ctx, ubatch)
            .saturating_add(forced_layer_major_bytes(cfg, ec, want_ctx, ubatch)),
    )
}

/// The tallest [`ubatch_candidates`] rung at which an MoE session's `experts` bytes fit beside the
/// resident weights and staging ([`moe_expert_budget`] at [`moe_kv_and_act_at`] that rung), or
/// `None` when none does and its experts page. The MoE twin of [`dense_resident_rung`]: a model
/// whose activation reserve grows with the context (score tiles, at a head dim other than 128 or
/// with SWA) can keep its experts resident at a shorter chunk where the default chunk would page
/// them.
pub(crate) fn moe_resident_rung(
    cfg: &Config,
    ec: &EngineConfig,
    resident: u64,
    staging: u64,
    experts: u64,
    vram: &infr_vulkan::VramInfo,
    want_ctx: usize,
    align: KvAlign,
) -> Option<usize> {
    ubatch_candidates(ec).into_iter().find(|&ub| {
        let (kv, act) = moe_kv_and_act_at(cfg, ec, want_ctx, ub, align);
        moe_expert_budget(vram, resident, staging, kv, act).is_some_and(|b| b >= experts)
    })
}

/// The pager budget an explicit `paging.cache` (`INFR_CACHE`) sets: an absolute size as given, and
/// a percentage of the allocator's ceiling ([`VramInfo::alloc_room`](infr_vulkan::VramInfo::alloc_room)),
/// the room every other budget here is held to, so `100%` is a budget the guard can admit (plan 13
/// S3).
pub(crate) fn paging_cache_budget(spec: infr_core::SizeSpec, vram: &infr_vulkan::VramInfo) -> u64 {
    spec.resolve(vram.alloc_room())
}

/// Hard ceiling on [`kv_fit_ctx_for`]'s search. Reached only by a model whose KV bytes AND
/// activation reserve both PLATEAU with context — every attention layer sliding-window (so the
/// ring caps its rows) and head_dim 128 with no score tile. There the fit is bounded by nothing
/// physical, and a number is still needed; 4 Mi tokens is past any trained window in existence.
const CTX_FIT_SEARCH_CAP: usize = 1 << 22;

/// The EXACT largest context whose KV cache + activation reserve fit `available` bytes alongside
/// `weights` — the arithmetic half of [`SeamModel::kv_fit_ctx`], split out so it is testable
/// without a GPU (`kv_fit_*` in `seam_helper_tests`). `weights` is everything the device holds
/// beside the cache and the reserve: `SeamModel::preload_held` passes the weights as the arena
/// commits them, the upload staging past the reserve ([`staging_past_reserve`]) and the snapshot's
/// post-KV reserve (`VramInfo::post_kv_reserve`, `memory.post_kv_reserve_mib`).
///
/// Two things make it exact where the old estimator was not:
///
///  - **KV bytes are the real allocation**, not a bytes-per-token rate divided into a budget:
///    [`kv_bytes_estimate_fmt`] prices each layer's K and V buffers through the same
///    `kv_fmt_bytes` sizer the runner hands `Backend::alloc`, including the SWA ring's row cap
///    and each side's own dtype. A `0.95` fudge factor used to stand in for the block-quant
///    rounding and the ring split that this now computes directly.
///  - **The reserve is priced at the chunk height placement will ACTUALLY settle on.** A context
///    is accepted when it fits at ANY height in [`ubatch_candidates`], because the dense
///    placement sweep walks that same ladder and will shrink the prefill chunk to keep the
///    session resident. Pricing only the default 1024-row chunk here made the KV-format decision
///    against an assumption placement then abandoned — which is exactly how gemma-3-12b talked
///    itself into an unnecessary q8 cache at ctx 131072.
///
/// Returns the RAW fit, which may be below [`MIN_SESSION_CTX`] (or `0`) — that is the signal the
/// refuse rung reads. `None` for a pure recurrent-state arch: no per-token KV to size.
///
/// An MoE model whose experts stay resident is priced here, against the ladder placement's
/// residency sweep ([`moe_resident_rung`]) walks. One whose banks page is priced by
/// [`paged_fit_ctx`] instead, at the session's chunk alone: the paged placement never sweeps the
/// ladder, so pricing every rung here would admit a context the pager's grant cannot host.
pub(crate) fn kv_fit_ctx_for(
    cfg: &Config,
    ec: &EngineConfig,
    weights: u64,
    vram: &infr_vulkan::VramInfo,
    align: KvAlign,
    k_fmt: DType,
    v_fmt: DType,
) -> Option<usize> {
    // The ALLOCATOR's ceiling, derived by the same function the placement sweeps use, so the two
    // decide against one budget (see the `budgets_agree_with_the_allocator_ceiling` drift test).
    kv_fit_ctx_in_budget(
        cfg,
        ec,
        vram.alloc_room().saturating_sub(weights),
        &ubatch_candidates(ec),
        align,
        k_fmt,
        v_fmt,
    )
}

/// The prefill-chunk rungs a default-context fit prices for a model whose expert banks PAGE:
/// exactly one — the session's chunk ([`ubatch_rows`]). The paged branch of the placement
/// ([`moe_expert_budget`] at [`moe_kv_and_act_at`]) prices that chunk and never walks the ladder:
/// it pins a shorter rung only when that rung makes the experts RESIDENT, which the fit's refusal
/// has ruled out. So a context admitted at a shorter rung would be one the pager's grant cannot
/// host, and the fit admits it only where placement prices it.
pub(crate) fn paged_fit_candidates(ec: &EngineConfig) -> Vec<usize> {
    vec![ubatch_rows(ec)]
}

/// The default-context fit for a model whose expert banks page: the device holds `held` — the
/// resident half at its arena floor, the pager's arena floor and upload ring, the upload staging
/// past the reserve and the re-clamp's reserve ([`paged_load_held`]) — and the pager's grant is
/// priced at the session's chunk ([`paged_fit_candidates`]), so the context this admits is one the
/// grant hosts.
pub(crate) fn paged_fit_ctx(
    cfg: &Config,
    ec: &EngineConfig,
    held: u64,
    vram: &infr_vulkan::VramInfo,
    align: KvAlign,
    k_fmt: DType,
    v_fmt: DType,
) -> Option<usize> {
    kv_fit_ctx_in_budget(
        cfg,
        ec,
        vram.alloc_room().saturating_sub(held),
        &paged_fit_candidates(ec),
        align,
        k_fmt,
        v_fmt,
    )
}

/// The largest context at which `fits` holds, by double-then-bisect: the caller's terms are
/// monotone in the context, so doubling finds a bound and bisecting the boundary. Reaching
/// [`CTX_FIT_SEARCH_CAP`] means the terms plateaued, and the cap is the answer.
fn largest_fitting_ctx(fits: impl Fn(usize) -> bool) -> usize {
    if !fits(0) {
        return 0;
    }
    let (mut lo, mut hi) = (0usize, 1usize);
    while hi < CTX_FIT_SEARCH_CAP && fits(hi) {
        lo = hi;
        hi = (hi * 2).min(CTX_FIT_SEARCH_CAP);
    }
    if fits(hi) {
        return hi; // plateaued: the cap IS the answer.
    }
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// The search half of [`kv_fit_ctx_for`], against a budget that is ALREADY net of the weights:
/// the largest context whose KV cache plus its activation reserve fit `budget` bytes.
///
/// Split out because the two callers know the weight bytes with very different confidence. Before
/// the load, [`kv_fit_ctx_for`] can only subtract an ESTIMATE of them (`SeamModel::preload_held`:
/// the arena's commitment at the least ([`weight_arena_floor`]) plus the pre-load allowance for
/// first-fit tails and driver memory ([`with_preload_weight_overhead`]), the upload staging past
/// the reserve ([`staging_past_reserve`]) and the snapshot's `post_kv_reserve`). After the load, the
/// runner asks the device what is left (`Backend::device_alloc_room`) and passes that here — a
/// budget with the real tails and the driver's own memory already netted out, because they have
/// been allocated, and the upload staging already freed. Same arithmetic either way; only the
/// confidence in the input differs.
pub(crate) fn kv_fit_ctx_in_budget(
    cfg: &Config,
    ec: &EngineConfig,
    budget: u64,
    cands: &[usize],
    align: KvAlign,
    k_fmt: DType,
    v_fmt: DType,
) -> Option<usize> {
    if (0..cfg.n_layer).all(|l| kv_row_elems(cfg, l) == (0, 0)) {
        return None;
    }
    // Same gate the runner applies (`generate_dense_backend`'s `kv_ring`) — see `placement_ring`.
    let ring = placement_ring(cfg, ec, k_fmt, v_fmt);
    let fits = |ctx: usize| -> bool {
        cands.iter().any(|&ubatch| {
            let kv = kv_bytes_estimate_fmt(cfg, ctx, ring, ubatch, align, k_fmt, v_fmt);
            let reserve = dense_act_reserve_at(cfg, ctx, ubatch)
                .saturating_add(forced_layer_major_bytes(cfg, ec, ctx, ubatch));
            kv.saturating_add(reserve) <= budget
        })
    };
    // Monotone in ctx (both terms grow with it), so double-then-bisect finds the exact boundary.
    Some(largest_fitting_ctx(fits))
}

/// The units a fully resident weight load uploads, in bytes: each tensor at the bytes the runner
/// uploads it as ([`crate::weights::tensor_resident_bytes`]), except that a layer's q/k/v
/// projections, and its gate/up projections, are one unit each wherever the runner uploads them
/// concatenated ([`runner::fuse_qkv_decision`], [`runner::fuse_gu_decision`]). Not covered: the
/// tensors the runner widens to f32 by name (B193) count at their file size, and the small
/// ones-vectors some architectures upload count not at all.
pub(crate) fn weight_upload_units(
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    combined_gu: bool,
    exl3: infr_core::Exl3Weights,
) -> Vec<u64> {
    weight_upload_units_of(g, cfg, ec, combined_gu, exl3, |_| true)
}

/// [`weight_upload_units`] of the tensors whose names `keep` accepts: the units a load that
/// uploads only those makes, such as the weights a streamed session keeps resident.
pub(crate) fn weight_upload_units_of(
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    combined_gu: bool,
    exl3: infr_core::Exl3Weights,
    keep: impl Fn(&str) -> bool,
) -> Vec<u64> {
    let fuse_qkv = runner::fuse_qkv_decision(combined_gu, g, cfg, ec);
    // The runner uploads native EXL3 linears unfused (each has its own rotation signs).
    let native = exl3 == infr_core::Exl3Weights::Native && !g.exl3_weights().is_empty();
    let fuse_gu = runner::fuse_gu_decision(combined_gu, g, cfg) && !native;
    upload_units_of_tensors(g.tensors(), fuse_qkv, fuse_gu, exl3, keep)
}

/// [`weight_upload_units_of`] over `tensors`, given the fusion decisions: the pricing itself, with
/// no model behind it.
fn upload_units_of_tensors(
    tensors: &[infr_core::TensorInfo],
    fuse_qkv: bool,
    fuse_gu: bool,
    exl3: infr_core::Exl3Weights,
    keep: impl Fn(&str) -> bool,
) -> Vec<u64> {
    // The fused unit a tensor belongs to, keyed by its layer and which concatenation it joins.
    let fused_unit = |name: &str| -> Option<(usize, bool)> {
        let (layer, tensor) = name.strip_prefix("blk.")?.split_once('.')?;
        let layer = layer.parse().ok()?;
        match tensor {
            "attn_q.weight" | "attn_k.weight" | "attn_v.weight" if fuse_qkv => Some((layer, false)),
            "ffn_gate.weight" | "ffn_up.weight" if fuse_gu => Some((layer, true)),
            _ => None,
        }
    };
    let mut units = Vec::new();
    let mut fused: std::collections::BTreeMap<(usize, bool), u64> = Default::default();
    for t in tensors.iter().filter(|t| keep(&t.name)) {
        let uploads = crate::weights::upload_units(t, exl3);
        match fused_unit(&t.name) {
            Some(key) => *fused.entry(key).or_default() += uploads.iter().sum::<u64>(),
            None => units.extend(uploads),
        }
    }
    units.extend(fused.into_values());
    // The native path's one `W_hat` scratch is a device allocation of the session beside the weights.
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
/// ([`weight_upload_units`]) can include tensors a run never uploads — `token_embd` when the GPU
/// embedding gather is off on an untied model, gemma-4 E2B's `per_layer_token_embd` when its
/// on-device gather is off — which over-counts those, the safe direction for a fit.
pub(crate) fn weight_arena_floor(units: &[u64], cost: infr_vulkan::WeightLoadCost) -> u64 {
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
pub(crate) const PRELOAD_WEIGHT_OVERHEAD_DENOM: u64 = 10_000;

/// The allowance the load of `bytes` of weight or pager-arena allocations is priced with
/// beyond them, for both BDA first-fit arena tails past [`weight_arena_floor`] and the Vulkan
/// driver's own memory during weight/arena allocation (`docs/kernel-tuning.md` has what was
/// measured): `overhead_bp` parts per ten thousand of
/// `bytes`, rounded up. `overhead_bp` is the backend's `memory.weight_overhead_bp`
/// (`VramInfo::weight_overhead_bp`, `VulkanBackend::weight_overhead_bp`). Scaling proportionally
/// keeps small models and models with ample headroom 100% resident while preventing near-ceiling
/// loads from over-committing resident weights and forcing [`reclamp_ctx_to_live_room`] to clamp
/// context below what paging could have served.
pub(crate) fn preload_weight_overhead(bytes: u64, overhead_bp: u32) -> u64 {
    // `overhead_bp` is at most the denominator, so the quotient is at most `bytes`.
    (bytes as u128 * overhead_bp as u128).div_ceil(PRELOAD_WEIGHT_OVERHEAD_DENOM as u128) as u64
}

/// `bytes` plus its [`preload_weight_overhead`]: the pre-load VRAM cost of committing `bytes` of
/// weight or pager-arena allocations. Exact inverse of [`net_of_preload_weight_overhead`] at the
/// same `overhead_bp`: `net_of_preload_weight_overhead(with_preload_weight_overhead(x)) == x` and
/// `net_of_preload_weight_overhead(b) >= x` iff `b >= with_preload_weight_overhead(x)` at the
/// exact byte for every `x, b`.
pub(crate) fn with_preload_weight_overhead(bytes: u64, overhead_bp: u32) -> u64 {
    bytes.saturating_add(preload_weight_overhead(bytes, overhead_bp))
}

/// The largest allocation `x` whose [`with_preload_weight_overhead`] fits in `budget` bytes: the
/// exact inverse of [`with_preload_weight_overhead`] for sizing a pager or streaming arena grant
/// without letting its driver overhead eat into the room reserved for KV and activations.
pub(crate) fn net_of_preload_weight_overhead(budget: u64, overhead_bp: u32) -> u64 {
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
pub(crate) fn resident_load_held(
    vk: &infr_vulkan::VulkanBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
) -> (u64, u64) {
    let cost = vk.weight_load_cost();
    let units = weight_upload_units(
        g,
        cfg,
        ec,
        vk.capabilities().combined_gu,
        vk.capabilities().exl3,
    );
    (
        with_preload_weight_overhead(weight_arena_floor(&units, cost), vk.weight_overhead_bp()),
        staging_past_reserve(cost.staging, vk.vram().post_kv_reserve),
    )
}

/// The pager pool a stacked expert-bank tensor belongs to (`None` for every other tensor, and for
/// an `_exps` tensor that is not a weight bank, such as a per-expert `.scale` vector). A FUSED
/// gate_up bank pages under [`Role::Gate`] with a double-width slot, so the model has no
/// [`Role::Up`] source at all.
///
/// [`Role::Gate`]: infr_vulkan::pager::Role::Gate
/// [`Role::Up`]: infr_vulkan::pager::Role::Up
fn moe_role_of(name: &str) -> Option<infr_vulkan::pager::Role> {
    use infr_vulkan::pager::Role;
    if name.ends_with("ffn_gate_exps.weight") || name.ends_with("ffn_gate_up_exps.weight") {
        Some(Role::Gate)
    } else if name.ends_with("ffn_up_exps.weight") {
        Some(Role::Up)
    } else if name.ends_with("ffn_down_exps.weight") {
        Some(Role::Down)
    } else {
        None
    }
}

/// The expert pools a pager over the first `n_layers` expert layers holds, keyed as placement keys
/// them: `(role, per-expert slot bytes, blocks in the pool)` per distinct `(role, slot bytes)`
/// pair. Empty for a model with no pageable `_exps` weight bank.
fn moe_pool_blocks(
    g: &Gguf,
    cfg: &Config,
    n_layers: usize,
) -> Vec<(infr_vulkan::pager::Role, usize, usize)> {
    let Some(moe) = cfg.moe.as_ref() else {
        return Vec::new();
    };
    let n_expert = moe.n_expert.max(1);
    let mut pools: Vec<(infr_vulkan::pager::Role, usize, usize)> = Vec::new();
    for t in g.tensors() {
        if exps_layer(&t.name).is_none_or(|l| l >= n_layers) {
            continue; // not a paged layer's `_exps` tensor
        }
        let Some(role) = moe_role_of(&t.name) else {
            continue; // `_exps` but not a weight bank
        };
        let sb = (t.nbytes / n_expert).max(4);
        match pools.iter_mut().find(|(r, s, _)| *r == role && *s == sb) {
            Some((_, _, n)) => *n += n_expert,
            None => pools.push((role, sb, n_expert)),
        }
    }
    pools
}

/// Whether the binder pages `name` instead of uploading it resident: an expert weight bank
/// ([`moe_role_of`]) in a paged layer. Placement pages every layer of the model
/// (`n_paged = cfg.n_layer`), so a bank outside that range stays resident — the fits that price
/// what a load keeps must count it there.
pub(crate) fn moe_bank_pages(name: &str, cfg: &Config) -> bool {
    moe_role_of(name).is_some() && exps_layer(name).is_some_and(|l| l < cfg.n_layer)
}

/// How many layers the model runs through expert weight banks ([`moe_role_of`]) — the `M` of the
/// bench's `experts paged N/M`. Read from the GGUF instead of `cfg.n_layer`, which counts DENSE
/// layers too on an interleaved model (a dense lead, a `moe_interleave_step`): the pager places
/// every expert layer together, so a paged run reads `N == M`. `0` for a dense model.
pub(crate) fn moe_expert_layers(g: &Gguf, cfg: &Config) -> usize {
    if cfg.moe.is_none() {
        return 0;
    }
    let mut seen = vec![false; cfg.n_layer];
    for t in g.tensors() {
        if let Some(l) = exps_layer(&t.name).filter(|&l| l < cfg.n_layer) {
            if moe_role_of(&t.name).is_some() {
                seen[l] = true;
            }
        }
    }
    seen.iter().filter(|&&is_expert| is_expert).count()
}

/// The least device memory a MoE pager's expert arenas commit: one full bank of every pool
/// ([`moe_pool_blocks`]) at its `n_expert.min(blocks)` floor, i.e. the bytes of one full bank of
/// every pool (a mixed-dtype role splits into one pool per slot size, and each holds a full bank)
/// — or `None` when no expert bank can page. A paged placement allocates its arenas before the KV
/// cache, so a fit for a model whose experts page holds this back beside the resident weights.
pub(crate) fn moe_page_floor(g: &Gguf, cfg: &Config) -> Option<u64> {
    let n_expert = cfg.moe.as_ref()?.n_expert.max(1) as u64;
    let pools = moe_pool_blocks(g, cfg, cfg.n_layer);
    (!pools.is_empty()).then(|| {
        pools
            .iter()
            .map(|&(_, slot_bytes, _)| n_expert * slot_bytes as u64)
            .sum()
    })
}

/// The per-expert bytes of the largest slot among the pools a pager over every expert layer holds
/// ([`moe_pool_blocks`]): what `MoePagerSession::new` floors each of its ring's two halves at, so
/// the ring [`pager_ring_vram_over`] prices must be `max(ring_bytes, 2 * max_slot)`.
pub(crate) fn moe_max_slot(g: &Gguf, cfg: &Config) -> u64 {
    moe_pool_blocks(g, cfg, cfg.n_layer)
        .iter()
        .map(|&(_, sb, _)| sb as u64)
        .max()
        .unwrap_or(0)
}

/// The slot count each MoE expert pool's arena gets from `budget`, the bytes left after the pager's
/// upload ring: every pool's floor (one whole bank, [`moe_page_floor`]'s per-pool term) is reserved
/// first, and only the bytes left above the floors are split proportionally to each pool's
/// remaining capacity. Reserving the floors first is what keeps the arenas inside the budget — a
/// below-floor pool lifted to its floor cannot overdraw the pools the proportional split left alone,
/// as it could when every pool took its share first and the floors were clamped on after (a
/// mixed-dtype role gives pools of different slot sizes and block counts, so most of them fall
/// below their floors at a grant near the floor total). A budget below the floors leaves every pool
/// at its floor, the pager's minimum (batched prefill needs a whole bank resident), and the
/// alloc-time VRAM guard is the backstop.
fn moe_pool_slots(
    pools: &[(infr_vulkan::pager::Role, usize, usize)],
    n_expert: usize,
    budget: u64,
) -> Vec<usize> {
    let floors: Vec<usize> = pools
        .iter()
        .map(|&(_, _, nb)| n_expert.min(nb).max(1))
        .collect();
    let floor_bytes: u64 = pools
        .iter()
        .zip(&floors)
        .map(|(&(_, sb, _), &floor)| sb as u64 * floor as u64)
        .sum();
    let headroom: u64 = pools
        .iter()
        .zip(&floors)
        .map(|(&(_, sb, nb), &floor)| sb as u64 * nb.saturating_sub(floor) as u64)
        .sum();
    let excess = budget.saturating_sub(floor_bytes);
    pools
        .iter()
        .zip(&floors)
        .map(|(&(_, sb, nb), &floor)| {
            if headroom == 0 {
                return floor;
            }
            let extra_bytes = (excess as u128 * sb as u128 * nb.saturating_sub(floor) as u128
                / headroom as u128) as u64;
            (floor + (extra_bytes / sb as u64) as usize).min(nb)
        })
        .collect()
}

/// The resident weights a paged MoE load keeps and its upload staging: every tensor the binder
/// does not page ([`moe_bank_pages`]) as the arena commits them at the least
/// ([`weight_arena_floor`]) plus the pre-load arena-tail and driver-memory allowance
/// ([`with_preload_weight_overhead`]), and the part of the staging ring the uploads copy through
/// ([`infr_vulkan::VulkanBackend::weight_load_cost`]) that the post-load reserve does not cover
/// ([`staging_past_reserve`]). Shared by the paged fit ([`paged_load_held`]) and placement's pager
/// budget ([`moe_expert_budget`]), so the two hold back one set of bytes.
fn moe_resident_load_held(
    vk: &infr_vulkan::VulkanBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
) -> (u64, u64) {
    let cost = vk.weight_load_cost();
    let units = weight_upload_units_of(
        g,
        cfg,
        ec,
        vk.capabilities().combined_gu,
        vk.capabilities().exl3,
        |name| !moe_bank_pages(name, cfg),
    );
    (
        with_preload_weight_overhead(weight_arena_floor(&units, cost), vk.weight_overhead_bp()),
        staging_past_reserve(cost.staging, vk.vram().post_kv_reserve),
    )
}

/// The upload ring a MoE pager allocates when its grant is `budget` bytes and its largest pool
/// slot is `max_slot`: [`infr_core::pager::ring_bytes`] of the grant, but never less than two
/// slots — `MoePagerSession::new` sizes each fence-rotated half to hold one, so a pool whose slot
/// exceeds half the configured ring widens it.
pub(crate) fn pager_ring_bytes(
    budget: u64,
    ring: Option<infr_core::SizeSpec>,
    max_slot: u64,
) -> u64 {
    let total = infr_core::pager::ring_bytes(budget, ring) as u64;
    2 * (total / 2).max(max_slot)
}

/// The upload ring a MoE pager allocates beside its expert arenas when its grant leaves `arena`
/// bytes for the arenas: [`pager_ring_bytes`] of the grant itself (`arena + ring`), because
/// placement takes the ring out of the grant before splitting the arena shares. The fixed point of
/// `ring = pager_ring_bytes(arena + ring)`.
///
/// A fit's holdback is the ring's *charge* at its own fixed point ([`pager_ring_vram_over`]),
/// which is these bytes on a device the guard charges staging once and above them where it charges
/// twice; the tests that price a fit by hand state the ring the pager allocates with this.
#[cfg(test)]
pub(crate) fn pager_ring_over(arena: u64, ring: Option<infr_core::SizeSpec>, max_slot: u64) -> u64 {
    let mut held = 0u64;
    loop {
        let next = pager_ring_bytes(arena.saturating_add(held), ring, max_slot);
        if next == held {
            return held;
        }
        held = next;
    }
}

/// Counted, priced VRAM bytes an upload `ring` of `ring_bytes` charges against the room the guard
/// reports: `0` when the ring exceeds `staging_vram_cap` and the pool falls back to
/// uncounted host RAM, else [`infr_vulkan::staging_ring_charge_from`] of its bytes at
/// `staging_ring_doubled` — [`infr_vulkan::VulkanBackend::staging_ring_doubled`], the one place the
/// heap test is decided.
fn staging_ring_vram_charge(
    ring_bytes: u64,
    staging_vram_cap: u64,
    staging_ring_doubled: bool,
) -> u64 {
    infr_vulkan::staging_ring_charge_from(staging_vram_cap, ring_bytes, staging_ring_doubled)
}

/// Counted VRAM bytes a pager's upload ring at `budget` charges: [`pager_ring_bytes`] when the ring
/// fits the device's `DEVICE_LOCAL | HOST_VISIBLE` BAR (or any heap on UMA, where
/// `staging_vram_cap == u64::MAX`), priced by [`staging_ring_vram_charge`]; and `0` when it
/// exceeds `staging_vram_cap` and the pool falls back to uncounted host RAM.
pub(crate) fn pager_ring_vram_bytes(
    budget: u64,
    ring: Option<infr_core::SizeSpec>,
    max_slot: u64,
    staging_vram_cap: u64,
    staging_ring_doubled: bool,
) -> u64 {
    staging_ring_vram_charge(
        pager_ring_bytes(budget, ring, max_slot),
        staging_vram_cap,
        staging_ring_doubled,
    )
}

/// Smallest extra VRAM holdback `over` above `arena` such that a pager grant `grant = arena +
/// over` leaves at least `arena` bytes for its arenas once its upload ring's charge
/// ([`pager_ring_vram_bytes`], twice the ring's bytes where the device charges staging twice) is
/// subtracted.
///
/// A naive fixed-point loop over `pager_ring_vram_bytes` oscillates when the charge at `grant =
/// arena` exceeds the holdback it would take, and the ring still spills to host RAM at the
/// charge's own fixed point (so the next step prices nothing and returns to zero). Solving the
/// regimes directly avoids oscillation:
/// - `pager_ring_bytes(arena) > staging_vram_cap`: the ring already spills to host RAM at
///   `grant = arena`, so `0` extra VRAM is needed.
/// - the charge reaches a fixed point `over = charge(pager_ring_bytes(arena + over))` before the
///   ring crosses `staging_vram_cap`: that fixed point, which is the least `over` the charge
///   covers, since the ring grows no faster than one byte per `8` of grant (and not at all with an
///   explicit `ring`), so every smaller `over` falls short.
/// - the ring crosses `staging_vram_cap` first (possible only with an unset `ring`, where
///   `grant / 8` crosses `staging_vram_cap`): [`pager_ring_bytes`] rounds to an even byte count
///   (`2 * (total / 2)`), so the least ring strictly above `staging_vram_cap` is
///   `2 * (staging_vram_cap / 2 + 1)`, reached at `8` times that ring. Returning that crossing
///   minus `arena` is the exact minimal extra VRAM at which the ring moves to host RAM and its
///   charge is `0`: every smaller `over` still has the ring counted, and there its charge exceeds
///   `over` (which is why the loop walked past it). The crossing is NOT clamped by the ring's
///   unpriced fixed point (`pager_ring_over`, test-only): a doubled charge can take the loop past
///   that point before the ring crosses, and at a holdback of one unpriced ring a doubled charge
///   is not covered.
pub(crate) fn pager_ring_vram_over(
    arena: u64,
    ring: Option<infr_core::SizeSpec>,
    max_slot: u64,
    staging_vram_cap: u64,
    staging_ring_doubled: bool,
) -> u64 {
    if pager_ring_bytes(arena, ring, max_slot) > staging_vram_cap {
        return 0;
    }
    let mut held = 0u64;
    loop {
        let bytes = pager_ring_bytes(arena.saturating_add(held), ring, max_slot);
        if bytes > staging_vram_cap {
            break;
        }
        let next = staging_ring_vram_charge(bytes, staging_vram_cap, staging_ring_doubled);
        if next == held {
            return held;
        }
        held = next;
    }
    let target_ring = (staging_vram_cap / 2).saturating_add(1).saturating_mul(2);
    target_ring.saturating_mul(8).saturating_sub(arena)
}

/// [`resident_load_held`] for a model whose expert banks page instead of staying resident: the
/// weights that DO stay in device memory (every tensor the binder does not page, at the arena
/// floor plus pre-load overhead, plus the pager's arena floor [`moe_page_floor`] and counted VRAM
/// upload ring [`pager_ring_vram_over`] at the price the guard charges for it, with pre-load
/// overhead) and the upload staging past the reserve ([`staging_past_reserve`]). `None` when no
/// expert bank can page. The fit that uses this prices the experts as streamed through their host
/// tier, which is what placement does when the banks do not fit — so a default context too large
/// for the whole footprint is still servable, where pricing every expert resident refused it.
pub(crate) fn paged_load_held(
    vk: &infr_vulkan::VulkanBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
) -> Option<(u64, u64)> {
    let floor = moe_page_floor(g, cfg)?;
    let (resident, staging) = moe_resident_load_held(vk, g, cfg, ec);
    let max_slot = moe_max_slot(g, cfg);
    let pager_min = floor.saturating_add(pager_ring_vram_over(
        floor,
        ec.paging.ring,
        max_slot,
        vk.staging_vram_cap(),
        vk.staging_ring_doubled(),
    ));
    Some((
        resident.saturating_add(with_preload_weight_overhead(
            pager_min,
            vk.weight_overhead_bp(),
        )),
        staging,
    ))
}

/// The resident half of a streamed dense load and its upload staging: every tensor no streamable
/// group covers ([`dense_stream_groups`]) as the arena commits them at the least
/// ([`weight_arena_floor`]) plus the pre-load arena-tail and driver-memory allowance
/// ([`with_preload_weight_overhead`]), and the part of the staging ring the uploads copy through
/// ([`infr_vulkan::VulkanBackend::weight_load_cost`]) that the post-load reserve does not cover
/// ([`staging_past_reserve`]). Shared by the streamed fit
/// ([`dense_stream_load_held`]) and placement's streaming budget, so the two hold back one set of
/// bytes — the same alignment [`moe_resident_load_held`] gives the paged fit and the pager budget.
fn dense_stream_resident_held(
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
    let units = weight_upload_units_of(
        g,
        cfg,
        ec,
        vk.capabilities().combined_gu,
        vk.capabilities().exl3,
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
pub(crate) fn dense_stream_load_held(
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

/// The (K, V) cache formats a session on `backend` allocates for `ec`'s KV settings, short of the
/// MLA rule [`kv_session_fmts`] adds. The runner's choice and every footprint estimate
/// ([`kv_fit_fmts`], [`cpu_kv_bytes`]) go through this one ladder, so a format the runner gates
/// out is priced as the format it falls back to rather than as the one that was asked for.
///
/// Each side takes its requested format when `backend` reads it and the model's rows fit it:
/// - turbo2/3/4 need whole 128-element WHT groups in every cache row ([`kv_turbo_align_ok`]);
/// - q8_0 and the low-bit block quants need 32-element blocks ([`kv_row_align_ok`]);
/// - f32/bf16 need only a backend that reads them (Vulkan converts both to an f16 scratch for its
///   f16 attention, so there an f32 cache yields the f16 cache's numerics).
///
/// Every one of those runs on cpu, vulkan and metal only. A side left unset, named with a word
/// nothing parses, or gated out falls to f16: the KV precision is never lowered on its own. The
/// `*_specified` flags play no part here: an unparsed name allocates f16.
///
/// deepseek4's V side follows K ([`kv_v_fmt`]). Metal's q8 and f32 attention reads BOTH sides as
/// one dtype, so there a mixed pair with either on one side is coupled to f16; the prepass formats
/// expand each side to its own f16 scratch and compose freely.
pub(crate) fn kv_ladder_fmts(cfg: &Config, ec: &EngineConfig, backend: &str) -> (DType, DType) {
    let backend_ok = matches!(backend, "cpu" | "vulkan" | "metal");
    let align_ok = kv_row_align_ok(cfg);
    let blk_ok = backend_ok && align_ok;
    let turbo_ok = backend_ok && kv_turbo_align_ok(cfg);
    let side = |want: Option<DType>| match want {
        Some(dt @ (DType::Turbo2 | DType::Turbo3 | DType::Turbo4)) if turbo_ok => dt,
        Some(
            dt @ (DType::Q8_0
            | DType::Q4_0
            | DType::Q4_1
            | DType::Q5_0
            | DType::Q5_1
            | DType::Iq4Nl),
        ) if blk_ok => dt,
        Some(dt @ (DType::Bf16 | DType::F32)) if backend_ok => dt,
        Some(DType::F16) => DType::F16,
        _ => DType::F16,
    };
    let k = side(ec.kv.type_k);
    let v = kv_v_fmt(cfg, k, side(ec.kv.type_v));
    let native_read = |dt| matches!(dt, DType::Q8_0 | DType::F32);
    if backend == "metal" && k != v && (native_read(k) || native_read(v)) {
        return (DType::F16, DType::F16);
    }
    (k, v)
}

/// The (K, V) cache formats the runner allocates for a session on `backend`: [`kv_ladder_fmts`],
/// then the MLA rule ([`mla_kv_fmt`]), which forces f16 on a GPU deepseek2 session and refuses a
/// non-f16 format the user named there rather than downgrading it.
pub(crate) fn kv_session_fmts(
    cfg: &Config,
    ec: &EngineConfig,
    backend: &str,
) -> AResult<(DType, DType)> {
    let (k, v) = kv_ladder_fmts(cfg, ec, backend);
    mla_kv_fmt(cfg, backend, ec, k, v)
}

/// The per-side KV dtypes a Vulkan fit/footprint estimate prices: [`kv_session_fmts`] on `vulkan`,
/// so every session the runner opens is priced at the formats it opens with.
///
/// A request the runner refuses (a non-f16 format named for a GPU deepseek2 session) opens no
/// session and allocates nothing; the runner reports that refusal itself, before any cache is
/// allocated, so until then the estimate prices the ladder's pair.
pub(crate) fn kv_fit_fmts(cfg: &Config, ec: &EngineConfig) -> (DType, DType) {
    let ladder = kv_ladder_fmts(cfg, ec, "vulkan");
    kv_session_fmts(cfg, ec, "vulkan").unwrap_or(ladder)
}

/// The KV bytes the MoE expert-placement budget holds back: [`kv_bytes_estimate_fmt`] at the pair
/// the runner will allocate ([`kv_fit_fmts`]), in the backend's own rounding. Over-reserving pages
/// experts for room the cache never takes; under-reserving spends the difference and lands in the
/// alloc-time VRAM guard mid-load, which is a backstop against over-commit, not a placement
/// decision.
pub(crate) fn moe_kv_estimate(
    cfg: &Config,
    ec: &EngineConfig,
    want_ctx: usize,
    ring: bool,
    ubatch: usize,
    align: KvAlign,
) -> u64 {
    let (k, v) = kv_fit_fmts(cfg, ec);
    kv_bytes_estimate_fmt(cfg, want_ctx, ring, ubatch, align, k, v)
}

/// Device memory a live session commits AFTER its KV cache is allocated, which therefore has to be
/// held back from [`reclamp_ctx_to_live_room`]'s budget: the compute pipelines, descriptor pools
/// and command buffers the driver builds while recording the first forwards. It is the driver's
/// own memory, so no `Backend` allocation accounts for it and only the live budget query sees it —
/// which is why it is a term here rather than a footprint somewhere.
///
/// Sized by measurement (7900 XTX, RADV): the gap between the driver's reported used bytes and
/// this backend's own tally grows from 187 MiB right after the weight load to 368 MiB at the peak
/// of a deep gemma-4-31B prefill — 181 MiB of pipeline/descriptor memory built during the run,
/// with the idle desktop's 43 MiB present in both figures and cancelling out. Rounded up to 256
/// MiB: the term protects the LAST thing to allocate, and under-reserving it lands as the
/// mid-prefill failure this whole path exists to prevent.
///
/// Deliberately NOT the same money as the allocator's guard headroom
/// (`memory.guard_headroom_mib`, `VramInfo::guard_headroom`). That headroom is the allocator's own
/// cushion below the free figure (alignment, block rounding); spending it on pipelines is what
/// left the guard nothing to cushion with and turned a 2 MiB overshoot into a failed request.
///
/// This is the generic default of `memory.post_kv_reserve_mib`: a live session reads the value its
/// backend's snapshot carries ([`VramInfo::post_kv_reserve`]) through
/// [`Backend::post_kv_reserve`], which a device's table row sizes from what its driver was
/// measured to commit after the cache.
pub(crate) const POST_KV_DEVICE_RESERVE: u64 = 256 * 1024 * 1024;

/// [`Backend::device_alloc_room`] plus [`Backend::device_reclaimable`]: the room an allocation
/// that releases before it gives up (the guard's retry, the `kv.overflow` placement) can take, and
/// the one figure a difference of two room readings is taken over, so a release between them is
/// not read as memory the device freed. `None` where the backend reports no room.
pub(crate) fn room_with_reclaimable(be: &dyn Backend) -> Option<u64> {
    be.device_alloc_room()
        .map(|room| room.saturating_add(be.device_reclaimable().unwrap_or(0)))
}

/// The two readings a `kv.overflow` placement is priced from, [`Backend::device_alloc_room`] and
/// [`Backend::device_reclaimable`], taken after the backend has given back what it holds when the
/// cache can `spill`. A release returns what the device counts, not the estimate, so one taken
/// part-way through the placement would leave the price short of the room the placement decides
/// on; taken first, the placement has nothing left to release.
pub(crate) fn placement_room(be: &dyn Backend, spill: bool) -> (Option<u64>, Option<u64>) {
    if spill {
        be.release_reclaimable();
    }
    (be.device_alloc_room(), be.device_reclaimable())
}

/// [`Backend::post_kv_reserve`], or [`POST_KV_DEVICE_RESERVE`] from a backend that does not report
/// one (every backend without a live room to fit, which never reaches a reserve).
pub(crate) fn backend_post_kv_reserve(be: &dyn Backend) -> u64 {
    be.post_kv_reserve().unwrap_or(POST_KV_DEVICE_RESERVE)
}

/// The part of the weight upload's staging ring (`staging`, from
/// [`infr_vulkan::VulkanBackend::weight_load_cost`]) a fit holds back beside the post-KV reserve
/// (`reserve`, the snapshot's `memory.post_kv_reserve_mib`): what the ring exceeds the reserve by,
/// else nothing. The cold init ends the weight-load scope, which frees the ring, before the
/// re-clamp reads the room and before the KV cache, the activations or anything the reserve covers
/// is allocated, so the ring and those bytes are never held together: a load that leaves room for
/// the reserve beside the weights had room for the ring while it uploaded them. Every budget that
/// holds this back holds the reserve too, directly or inside [`kv_spill_reserve`].
pub(crate) fn staging_past_reserve(staging: u64, reserve: u64) -> u64 {
    staging.saturating_sub(reserve)
}

/// The device memory a spilled cache leaves free for what the run allocates after it, term by
/// term ([`kv_spill_reserve_terms`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KvSpillReserve {
    /// The activation reserve the fit prices ([`dense_act_reserve_at`]).
    pub(crate) activations: u64,
    /// The layer-major prefill's residual stream, where placement prices one
    /// ([`layer_major_act_bytes`]).
    pub(crate) layer_major: u64,
    /// The snapshot's `memory.post_kv_reserve_mib` (the generic [`POST_KV_DEVICE_RESERVE`] where
    /// there is no live snapshot to read it from).
    pub(crate) driver: u64,
    /// The user's extra margin (`kv.overflow_reserve_mb`, [`infr_core::budget::reserve_bytes`]).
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
pub(crate) fn kv_spill_reserve_terms(
    cfg: &Config,
    ec: &EngineConfig,
    ctx: usize,
    ubatch: usize,
    streamed: bool,
    post_kv_reserve: u64,
) -> KvSpillReserve {
    let layer_major = if streamed {
        stream_layer_major_bytes(cfg, ec, ctx, ubatch)
    } else {
        forced_layer_major_bytes(cfg, ec, ctx, ubatch)
    };
    KvSpillReserve {
        activations: dense_act_reserve_at(cfg, ctx, ubatch),
        layer_major,
        driver: post_kv_reserve,
        margin: infr_core::budget::reserve_bytes(ec.kv.overflow_reserve_mb),
    }
}

/// The device memory a spilled cache leaves free for what the run allocates after it
/// ([`kv_spill_reserve_terms`], summed). The one figure placement's spill rung, the re-clamp
/// after the load and the backend's KV placement (`Backend::set_kv_spill_reserve`) hold back for
/// a spill.
pub(crate) fn kv_spill_reserve(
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
pub(crate) fn spill_ubatch(ec: &EngineConfig) -> usize {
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
pub(crate) struct KvSplit {
    pub(crate) vram: u64,
    pub(crate) host: u64,
}

/// How `n_slots` caches of `ctx` tokens divide under `kv.overflow` when `room` bytes of device
/// memory are free before the first buffer, `reserve` ([`kv_spill_reserve`]) must stay free and
/// `cap` ([`kv_spill_cap`]) bounds what the cache places in device memory:
/// every buffer of [`kv_slot_allocs`], slot after slot, in the order the runner allocates them,
/// through the backend's own placement rule ([`infr_vulkan::kv_vram_bytes`]), which keeps one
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
#[allow(clippy::too_many_arguments)]
pub(crate) fn kv_spill_split(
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
    let vram = infr_vulkan::kv_vram_bytes(buffers(), room, reserve, cap);
    KvSplit {
        vram,
        host: buffers().map(|(_, c)| c).sum::<u64>() - vram,
    }
}

/// The diagnostic cap `kv.overflow_vram_mb` puts on a spilled cache's device memory
/// ([`infr_vulkan::kv_overflow_vram_cap`]), which the allocation applies: every split passes it.
pub(crate) fn kv_spill_cap(ec: &EngineConfig) -> Option<u64> {
    infr_vulkan::kv_overflow_vram_cap(ec)
}

/// Refuse a spilled cache whose run cannot keep its reserve: `Err`, with the terms, when the
/// `room` a session's weights leave allocatable is under what the run needs of it beside a cache
/// kept wholly in system RAM (`terms`, [`kv_spill_reserve_terms`] at `ubatch`). `room_is` says
/// when the room was read ("after its weights are resident" for the measured one, the pre-load
/// estimate's wording before the load), so the refusal before the load is the one the re-clamp
/// would give after it.
pub(crate) fn refuse_spill_short_of_reserve(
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
         kv.overflow_reserve_mb), {:.2} GiB more than is left. Free device memory held by other \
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
pub(crate) fn spill_room_held(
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
#[allow(clippy::too_many_arguments)]
pub(crate) fn spill_split_held(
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
pub(crate) fn refuse_unhostable_kv(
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
pub(crate) fn refuse_unpriced_kv(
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
pub(crate) fn refuse_unhostable_forks(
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
#[derive(Clone, Copy)]
struct ForkSource {
    ctx: usize,
    ubatch: usize,
    ring: bool,
    k_fmt: DType,
    v_fmt: DType,
}

/// [`refuse_unhostable_forks`] against a stated `host_free` (what
/// [`infr_core::hostmem::available_bytes`] reports) and the cache shape of the slot, rather than
/// the machine's own reading and a live slot, so a test of the forks' host check depends on
/// neither. `host_free` is called once, after the checks that return early and after the backend
/// gave back what it holds, where the function read it before the split: a release frees
/// host-visible blocks too, so a reading taken earlier would miss them.
fn refuse_unhostable_forks_with_host(
    be: &dyn Backend,
    cfg: &Config,
    ec: &EngineConfig,
    slot: ForkSource,
    n_forks: usize,
    host_free: impl FnOnce() -> Option<u64>,
) -> AResult<()> {
    if n_forks == 0 || !be.kv_spill_armed() {
        return Ok(());
    }
    // The forks are placed by the same placement, which gives back what the backend holds first.
    let (room, reclaimable) = placement_room(be, true);
    let Some(room) = room.map(|room| room.saturating_add(reclaimable.unwrap_or(0))) else {
        return Ok(());
    };
    let reserve = kv_spill_reserve(
        cfg,
        ec,
        slot.ctx,
        slot.ubatch,
        be.dense_paged(),
        backend_post_kv_reserve(be),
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
pub(crate) struct LiveCtx {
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
/// the activation reserve ([`dense_act_reserve_at`]) and [`POST_KV_DEVICE_RESERVE`].
///
/// **Only ever shrinks**, only a context the SESSION chose, and never below the minimum
/// ([`post_load_ctx`] has the rule): a window that would fall below it is spilled at the minimum
/// under `kv.overflow`, else refused with the numbers. The KV format is never lowered here: the
/// formats come back as given. A user-pinned `--ctx`/`INFR_CTX` is documented as taken verbatim
/// (never clamped), so it is warned about and honored — [`refuse_unallocatable_kv`] refuses one
/// whose KV cache alone cannot land, and the alloc-time VRAM guard stays the backstop for the
/// rest. Returns the window and formats unchanged on a backend with no budget to report
/// (`Backend::device_alloc_room` → `None`: CPU, Metal today).
///
/// May also LOWER the pinned prefill chunk ([`repin_ubatch_lower`]) when a shorter one serves more
/// context — the same trade the pre-load sweep makes, retaken with the weight bytes known.
pub(crate) fn reclamp_ctx_to_live_room(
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
fn reclamp_ctx_with_host(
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
    let Some(room) = be.device_alloc_room() else {
        return Ok(served(want_ctx, k_fmt, v_fmt));
    };
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    // The device's own reserve for what it commits after this cache (`memory.post_kv_reserve_mib`
    // on the snapshot), read once and held back from every budget and message below.
    let post_kv_reserve = backend_post_kv_reserve(be);
    let budget = room.saturating_sub(post_kv_reserve);
    let align = KvAlign::of(be);
    // Walk the chunk ladder HERE too, and price each rung on its own: a shorter chunk shrinks both
    // the activation reserve and the SWA ring, so it buys context, and the rung the pre-load sweep
    // pinned was chosen against an estimate of the weight bytes. Pricing only the pinned rung
    // leaves that context on the floor (measured on gemma-4-31B: 10 440 tokens at the pinned
    // 256-row chunk against 15 440 at 128). Tallest-first, so a rung is only lowered when the
    // taller one genuinely cannot serve the window.
    let cands = ubatch_candidates(ec);
    // MoE: the pager's arenas are already allocated by the binder at this point, so the live room
    // has them netted out; the dense reserve is what an MoE forward's activations need beside
    // them.
    //
    // The fit prices a session the same whether or not its cache can spill (`kv.overflow` only
    // decides what happens to a window that does not fit), so arming the spill changes no window
    // served whole; a spilled one is held to the spill reserve below.
    let spill = be.kv_spill_armed();
    let streamed = be.dense_paged();
    let at =
        |ub: usize, k: DType, v: DType| kv_fit_ctx_in_budget(cfg, ec, budget, &[ub], align, k, v);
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
    let Some((chunk, fit)) = walk(k_fmt, v_fmt) else {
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
    if chunk < ubatch_rows(ec) {
        repin_ubatch_lower(chunk);
    }
    let ubatch = ubatch_rows(ec);
    let ring = placement_ring(cfg, ec, k_fmt, v_fmt);
    tracing::debug!(
        room_bytes = room,
        post_kv_reserve_bytes = post_kv_reserve,
        act_reserve_bytes =
            dense_act_reserve_at(cfg, fit, ubatch) + forced_layer_major_bytes(cfg, ec, fit, ubatch),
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
                gib(kv_bytes_estimate_fmt(cfg, ctx, ring, ubatch, align, k_fmt, v_fmt)),
                gib(dense_act_reserve_at(cfg, ctx, ubatch)
                    + forced_layer_major_bytes(cfg, ec, ctx, ubatch)),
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
            let (placed_room, reclaimable) = placement_room(be, true);
            let split = kv_spill_split(
                cfg,
                ctx,
                ring,
                ubatch,
                align,
                k_fmt,
                v_fmt,
                1,
                placed_room
                    .unwrap_or(room)
                    .saturating_add(reclaimable.unwrap_or(0)),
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
                kv_vram_bytes = split.vram,
                kv_host_bytes = split.host,
                kv_snapshot_bytes = (0..cfg.n_layer)
                    .filter_map(|l| kv_recurrent_alloc_bytes(cfg, l))
                    .map(|(k, v)| (k + v) as u64)
                    .sum::<u64>(),
                "ctx overflow (measured): only {fit} tokens fit the {:.2} GiB the device reports \
                 free after the weights; keeping a {ctx}-token context with {:.2} GiB of its KV \
                 cache in VRAM and {:.2} GiB in system RAM, leaving {:.2} GiB free for the \
                 activations and the driver's own later allocations (a recurrent-state snapshot \
                 is priced last and placed when first taken, which can move it to system RAM). \
                 Decode reads the host part of the cache over PCIe, which is slower; \
                 INFR_KV_OVERFLOW=0 turns the spill off",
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
            let act = dense_act_reserve_at(cfg, floor, ubatch);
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
pub(crate) enum CtxRung {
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
pub(crate) fn retake_needed(resident: CtxRung, resident_spill_refused: bool) -> bool {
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
pub(crate) fn adopt_retake(retaken: CtxRung, retaken_spill_refused: bool) -> bool {
    match retaken {
        CtxRung::Serve(_) => true,
        CtxRung::Spill(_) => !retaken_spill_refused,
        CtxRung::Refuse => false,
    }
}

/// The rule the fit before the load and the re-clamp after the weights are resident both apply to a
/// session's window, given `fit`, the largest window the session's formats hold per cache;
/// `overflow` is whether the cache can spill (`Backend::kv_spill_armed`). It is the ladder plan 13
/// decided for B62, in order:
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
pub(crate) fn post_load_ctx(want: usize, explicit: bool, overflow: bool, fit: usize) -> CtxRung {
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

/// Bytes a recurrent layer's two state buffers allocate (`Config::recurrent_state_elems`, f32
/// whatever the session's KV formats), or `None` for a layer that caches K/V per token. The slot's
/// live state ([`kv_layer_alloc_bytes`]) and the one snapshot of it a slot can hold
/// (`SeamKv::mtp_delta_ckpt`, shared by MTP rollback and the decode loop's prefill-boundary
/// snapshot) are each this size.
pub(crate) fn kv_recurrent_alloc_bytes(cfg: &Config, l: usize) -> Option<(usize, usize)> {
    let f32_bytes = |elems: usize| elems * std::mem::size_of::<f32>();
    cfg.recurrent_state_elems(l)
        .map(|(k_elems, v_elems)| (f32_bytes(k_elems), f32_bytes(v_elems)))
}

/// Bytes layer `l`'s two cache buffers ALLOCATE at `want_ctx` and prefill chunk `ubatch` —
/// `(K side, V side)`, exactly what the runner's cold init and `SeamKv::fork` hand `Backend::alloc`
/// with `BufferUsage::KvCache`, and the per-layer term of every estimate ([`kv_slot_allocs`]).
/// A recurrent layer (qwen35 DeltaNet, LFM short convolution) holds its fixed-size f32 state there
/// instead ([`Config::recurrent_state_elems`], not `want_ctx`-scaled); an attention layer holds
/// `kv_rows_at` rows of its own per-side width.
pub(crate) fn kv_layer_alloc_bytes(
    cfg: &Config,
    l: usize,
    want_ctx: usize,
    ring: bool,
    ubatch: usize,
    row_align: KvRowAlign,
    k_fmt: DType,
    v_fmt: DType,
) -> (usize, usize) {
    if let Some(state) = kv_recurrent_alloc_bytes(cfg, l) {
        return state;
    }
    // Per-token row widths, MLA included: DeepSeek2 caches ONE compressed row
    // (kv_lora_rank + qk_rope_dim) per token and has no V side, so `v_row` is 0 and `kv_side_bytes`
    // allocates the placeholder buffer the backends still bind. deepseek32 puts its
    // lightning-indexer cache on that otherwise-unused V side, so `v_row` there is
    // `indexer_head_size` and is reserved like any other side.
    let (k_row, v_row) = kv_row_elems(cfg, l);
    // SWA ring: window layers hold only `window + ubatch` rows (the ring recycles rows the window
    // mask already excludes — `kv_rows_at` has the argument).
    let rows = kv_rows_at(cfg, l, want_ctx, ring, ubatch, row_align);
    // The indexer cache MUST hold the whole context: `Op::LightningIndexer` masks causally only, so
    // position 0 stays eligible for every query row and a ring that had wrapped would have
    // overwritten it — every backend refuses `cap_rows < kv_len` rather than score a row holding
    // some other position. V3.2 declares no sliding window, so `kv_rows_at` already returns
    // `want_ctx` here; this is what keeps that true if the ring gate ever widens, checked where the
    // buffer is actually sized.
    assert!(
        !cfg.deepseek32 || rows >= want_ctx,
        "deepseek32 layer {l}: the lightning indexer's KV cache was sized at {rows} rows for a \
         {want_ctx}-token context — it must not ring, because the indexer's causal-only mask keeps \
         position 0 eligible for every query"
    );
    (
        kv_side_bytes(k_fmt, rows * k_row),
        kv_side_bytes(v_fmt, rows * v_row),
    )
}

/// The smallest KV cache `n_slots` sessions of `want_ctx` tokens can still end up allocating,
/// priced BEFORE the runner settles the details: [`kv_init_allocs`] with each side at the cheapest
/// of the format the fit math expects, f16 and q8_0 (the runner falls back to one of those when it
/// gates a format out), the SWA ring wherever ringing is possible at all, and the shortest prefill
/// chunk placement may lower to. Each of those choices can only shrink the figure, so
/// [`refuse_unallocatable_kv`] reading it stays provable before a single weight is loaded.
///
/// It lists what the runner's init must allocate and nothing more, which is where it differs from
/// the estimate a context is fitted with ([`kv_bytes_estimate_fmt`]): the recurrent-state snapshot
/// is left out. A slot allocates that on first use, a decode loop that is refused it carries on
/// without it, and a slot that never snapshots never allocates it, so counting it here could
/// refuse a run that would have worked. Nor is the allocator's byte rounding here: the guard
/// checks a request's memory requirements, which are never below the request.
pub(crate) fn kv_floor_alloc_bytes(
    cfg: &Config,
    ec: &EngineConfig,
    want_ctx: usize,
    n_slots: usize,
    row_align: KvRowAlign,
    k_fmt: DType,
    v_fmt: DType,
) -> Vec<(usize, usize)> {
    let cheapest = |dt: DType| {
        [dt, DType::F16, DType::Q8_0]
            .into_iter()
            .min_by_key(|&d| kv_side_bytes(d, 1 << 20))
            .expect("the candidate list is not empty")
    };
    let (k_fmt, v_fmt) = (cheapest(k_fmt), cheapest(v_fmt));
    let ring = kv_ring_wanted(cfg, ec);
    let ubatch = ubatch_candidates(ec)
        .into_iter()
        .min()
        .expect("ubatch_candidates is never empty");
    let one: Vec<(usize, usize)> =
        kv_init_allocs(cfg, want_ctx, ring, ubatch, row_align, k_fmt, v_fmt).collect();
    std::iter::repeat_n(one, n_slots.max(1)).flatten().collect()
}

/// Layer `l`'s [`dsv4_comp_bufs`] as allocation entries in the `(bytes, bytes)` form the KV guard
/// reads ([`refuse_unallocatable_kv`]): one `(bytes, 0)` per buffer, since each is its own
/// allocation.
pub(crate) fn dsv4_comp_allocs(
    cfg: &Config,
    l: usize,
    want_ctx: usize,
    k_fmt: DType,
) -> impl Iterator<Item = (usize, usize)> {
    dsv4_comp_bufs(cfg, l, want_ctx, k_fmt)
        .into_iter()
        .map(|b| (b.bytes(), 0))
}

/// The KV allocations of `sizes` the Vulkan VRAM guard will check, summed — `None` when nothing can
/// be proven: no budget to compare against, or a configuration where the guard is not the last word
/// (`spill`, `Backend::kv_spill_armed`: `INFR_KV_OVERFLOW` places what does not fit in system RAM;
/// `INFR_NO_VRAM_GUARD` turns the guard off).
///
/// A LOWER bound on what the guard will see, never an over-estimate: a sub-MiB request is skipped
/// even though its aligned size may reach the guard, and the guard checks `requirements.size`,
/// which is never below the request.
fn kv_guarded_bytes(
    sizes: &[(usize, usize)],
    room: Option<u64>,
    ec: &EngineConfig,
    spill: bool,
) -> Option<u64> {
    if room.is_none() || spill || ec.kernels.vulkan.no_vram_guard {
        return None;
    }
    let total = sizes
        .iter()
        .flat_map(|&(k, v)| [k as u64, v as u64])
        .filter(|&b| b >= infr_vulkan::VRAM_GUARD_MIN_ALLOC)
        .sum();
    Some(total)
}

/// Refuse rung for a context no rung can save: `Err` when the KV cache buffers `sizes` ALONE
/// cannot be allocated in `room`, the device's allocation ceiling. Two callers: the explicit-`--ctx`
/// path before any weight loads (pricing [`kv_floor_alloc_bytes`] against the whole device), and the
/// runner between the weight upload and the KV allocation (pricing the exact buffers against what
/// the device reports is left). `fit` supplies the window to suggest instead, when one is known.
/// `spill` is whether the cache can spill (`Backend::kv_spill_armed`), which refuses nothing.
///
/// **Which room a check reads, and where it counts reclaimable bytes** (the one statement of the
/// rule `Backend::device_reclaimable` points to):
/// - Before the load, every refusal reads the bare `VramInfo::alloc_room`: this function's
///   pre-load call, the streaming floor and `refuse_spill_short_of_room`. A fresh backend's
///   reclaimable bytes are only a leftover block, the bare room is the conservative side, and one
///   room for every pre-load refusal keeps two of them from disagreeing at an edge.
/// - Before the load, a split price reads the room plus what the backend gives back first
///   (`VramInfo::held`): `preload_spill_split` and dense placement's resident spill rung. Nothing
///   is released there: a fresh backend holds only a leftover block.
/// - After the load, a split price reads [`placement_room`]: the backend gives back what it holds
///   (`Backend::release_reclaimable`) where the cache can spill, and the room read after it, with
///   what is still reclaimable, is the one the `kv.overflow` placement decides on. That is the
///   re-clamp's split (its spill rung), the forks' check and the runner's cold init, which the
///   price a placement is checked against comes from. The estimate is not what a release
///   returns, so a price read before the release would fall short of the placement's room.
/// - After the load, the runner's call here reads [`room_with_reclaimable`]: by then held memory
///   is real, and the guard gives it back and retries before it refuses a KV buffer, so a refusal
///   at the bare room would refuse a run the guard admits. The re-clamp's
///   `refuse_spill_short_of_reserve` (in `reclamp_ctx_with_host`) reads the bare live room: it
///   checks that the spill reserve is free, as its pre-load twin `refuse_spill_short_of_room`
///   does, and stands in for no guard admission.
/// - A difference of two room readings takes reclaimable bytes on both readings or on neither.
///
/// Provable, so it can never refuse a run that would have worked: it counts only the buffers the
/// guard checks ([`kv_guarded_bytes`]), against the room its caller passes, with no weights and no
/// activation reserve. If they sum past `room`, the first buffer that crosses it is refused, and
/// the room only shrinks as the earlier ones land. Without this an oversized explicit window failed
/// on a misleading streaming-floor error or on one layer's buffer with the guard's generic message.
#[allow(clippy::too_many_arguments)]
pub(crate) fn refuse_unallocatable_kv(
    ec: &EngineConfig,
    spill: bool,
    sizes: &[(usize, usize)],
    room: Option<u64>,
    want_ctx: usize,
    k_fmt: DType,
    v_fmt: DType,
    room_is: &str,
    fit: impl FnOnce() -> Option<usize>,
) -> AResult<()> {
    let Some(need) = kv_guarded_bytes(sizes, room, ec, spill) else {
        return Ok(());
    };
    let room = room.expect("kv_guarded_bytes is None without a room");
    if need <= room {
        return Ok(());
    }
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    Err(anyhow!(
        "context {want_ctx} cannot be served on this device: its KV cache alone needs at least \
         {:.2} GiB (requested {k_fmt:?}/{v_fmt:?}), and only {:.2} GiB can be allocated {room_is}.\n  \
         Try a smaller window (--ctx N / INFR_CTX=N{}), an explicit q8_0 cache \
         (INFR_KV_TYPE_K=q8_0 INFR_KV_TYPE_V=q8_0), the CPU backend (INFR_DEV=cpu), or a smaller \
         quant of the model. The cache could not be spilled to system RAM here: kv.overflow \
         (INFR_KV_OVERFLOW) is on by default, so it was turned off, or this device cannot spill \
         (unified memory, or no VK_EXT_memory_budget).",
        gib(need),
        gib(room),
        match fit() {
            Some(f) if f > 0 => format!("; about {f} tokens fit here"),
            _ => String::new(),
        },
    ))
}

/// One resident-BDA / streamed-arena addressing unit's ELEMENT-count cap (the invariant's element
/// half; see `infr_vulkan`'s `BdaWeightArena` doc and `BDA_ADDRESSING_UNIT_MAX`). In-kernel element
/// indices are u32, so an addressing unit — one dense tensor, or one per-expert slice of a stacked
/// bank — must stay under 2^32 ELEMENTS. This is the binding limit for sub-byte / low-bpw quants
/// (Q2_K etc.), where 4 Gi elements is only ~1.3 GiB of bytes and so trips well before the 4 GiB
/// BYTE cap `bda_weight_alloc` enforces. Load-time guard: reject LOUDLY here (shape+dtype are known)
/// instead of letting a u32 index wrap into coherent-but-wrong reads in-shader. Enforced today by
/// model reality (no single tensor / expert slice is anywhere near 4 Gi elements); a model that
/// crossed it would need a wider in-kernel addressing scheme, not just a bigger allocation.
const BDA_ELEMENT_UNIT_MAX: usize = 1 << 32;

fn check_bda_element_cap(name: &str, unit: &str, elems: usize) -> AResult<()> {
    if elems as u64 >= BDA_ELEMENT_UNIT_MAX as u64 {
        return Err(anyhow!(
            "weight tensor {name}: {unit} has {elems} elements, at/above the u32 addressing unit \
             cap (2^32) — in-kernel element indices are u32 and would wrap; this needs a wider \
             addressing scheme, not a bigger allocation"
        ));
    }
    Ok(())
}

/// The dense weights whose ONLY GPU consumers are the chunk-covered dispatches (issue #77): the
/// output projection's decode GEMV and `Op::EmbedGather`, both of which split a `>= 2^32`-element
/// tensor into output-row chunks at dispatch time (`infr_vulkan`'s `dispatch_gemv_chunked` /
/// `embed_gather`, u64 per-row base). These may exceed the u32 ELEMENT cap; every OTHER dense
/// tensor keeps the loud whole-tensor `check_bda_element_cap`, and the 4 GiB BYTE cap in
/// `bda_weight_alloc` still bounds the single contiguous allocation for ALL of them (so an
/// over-cap table must be low-bpw enough to fit — a quantized frontier 256k-vocab lm_head).
/// `output.weight` = the untied lm_head; `token_embd.weight` = the input embedding (and the TIED
/// lm_head, read by both `Op::EmbedGather` and the lm_head `Op::Linear`);
/// `per_layer_token_embd.weight` = gemma4-E2B's per-layer gather table.
fn chunk_covered_dense_tensor(name: &str) -> bool {
    matches!(
        name,
        "output.weight" | "token_embd.weight" | "per_layer_token_embd.weight"
    )
}

/// Extract `(in_f, out_f)` for a dense weight from its GGUF tensor shape and total uploaded
/// element count `numel` (which may span a fused group such as QKV or gate+up). Returns `None`
/// for 1-D tensors (norms/biases/scales) and 3-D expert banks, while folding 3-D DeepSeek V4
/// `attn_output_a.weight` (`[rows, o_lora_rank, o_group_count]`, mirroring
/// `wshape::check_weight_shape`) to `(rows, numel / rows)`.
fn dense_shape_dims(
    cfg: &Config,
    name: &str,
    dtype: DType,
    shape: &[usize],
    numel: usize,
) -> Option<(usize, usize)> {
    let in_f = if dtype == DType::Exl3 {
        let real = wshape::expected_weight_shape(cfg, name)?;
        if real.len() != 2 {
            return None;
        }
        real[0]
    } else if shape.len() == 2
        || (cfg.deepseek4 && name.ends_with(".attn_output_a.weight") && shape.len() == 3)
    {
        shape[0]
    } else {
        return None;
    };
    if in_f == 0 || !numel.is_multiple_of(in_f) {
        return None;
    }
    Some((in_f, numel / in_f))
}

/// Look up the `(in_f, out_f)` dimensions of a dense weight `name` from the GGUF tensor directory.
fn dense_weight_dims(g: &Gguf, cfg: &Config, name: &str, numel: usize) -> Option<(usize, usize)> {
    let info = g.tensors().iter().find(|t| t.name == name)?;
    dense_shape_dims(cfg, name, info.dtype, &info.shape, numel)
}

/// Load-time check beside `bda_weight_alloc` / `check_bda_element_cap`: if a 2-D dense weight
/// breaches an active BDA chunk cap (`kernels.vulkan.bda_chunk_elems` / `bda_chunk_bytes`), verify
/// that the cap can split it along `out_f` into aligned row chunks. Refuses a too-small cap cleanly
/// at load time with an error naming the config key and minimum required value instead of panicking
/// later at record time. Covers every dense weight (not only LM head and embedding tables).
fn check_bda_dense_chunk_cap(
    name: &str,
    dtype: DType,
    in_f: usize,
    out_f: usize,
    vk: &infr_core::config::VulkanCfg,
) -> AResult<()> {
    if dtype == DType::Exl3 || in_f == 0 || out_f == 0 {
        return Ok(());
    }
    infr_vulkan::check_bda_chunk_cap(name, dtype, in_f, out_f, vk).map_err(|e| anyhow!("{e}"))
}

/// The host memory the arenas of `tiers` take ([`infr_core::hostpager::HostPager::arena_bytes`]).
fn host_arena_bytes<'a>(
    tiers: impl IntoIterator<Item = &'a Option<std::sync::Arc<infr_core::hostpager::HostPager>>>,
) -> u64 {
    tiers
        .into_iter()
        .flatten()
        .map(|t| t.arena_bytes() as u64)
        .sum()
}

/// Decide this model's MoE expert placement, install the pager session when the decision pages
/// (FIRST load only), and return the Vulkan weight binder that implements it. Shared by every
/// Vulkan weight-uploading session — [`generate_dense_vulkan_session`] and the DiffusionGemma
/// session (`model.rs`), which drives `generate_dense_backend` directly and would otherwise
/// silently skip placement (observed: `INFR_CACHE` was a no-op on DG).
///
/// For a non-MoE model (or a warm call — `first_load == false`) this degrades to the plain
/// pad-and-upload resident binder: placement is decided ONCE per weight upload, both because
/// only the first load ever calls the binder, and because the tier-3 budget math is only
/// consistent BEFORE the upload (see the double-count note inside).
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
    // Paging rides the adapter's paged executor split (`infr_vulkan::adapter::execute_static`'s
    // paged branch). FUSED gate_up banks (gemma-4 MoE / DiffusionGemma) page under `Role::Gate`
    // with a double-width slot, and MIXED-dtype roles (unsloth-dynamic quants bumping a subset
    // of layers' banks to a wider format) split into per-(role, slot_bytes) arena pools — see
    // `infr_vulkan::pager`'s MoE-session doc.
    let cache_override = ec.paging.cache;
    // Every estimate below prices the cache this backend will allocate, rounding included.
    let align = KvAlign::of(vk);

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
    let mut moe_host: Vec<(
        infr_vulkan::pager::Role,
        usize,
        Option<std::sync::Arc<infr_core::hostpager::HostPager>>,
    )> = Vec::new();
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
    let mut dense_plan: std::collections::HashMap<String, (usize, u32, Vec<String>)> =
        std::collections::HashMap::new();
    // The tier BELOW VRAM, one entry per dense pool (empty = none: every miss reads the mmap).
    let mut dense_host: Vec<Option<std::sync::Arc<infr_core::hostpager::HostPager>>> = Vec::new();
    // The KV cache's system-RAM part priced beside the dense host tier (`0` with none).
    let mut kv_spill_host = 0u64;
    if first_load && cfg.moe.is_none() {
        let groups = dense_stream_groups(g, cfg, ec, vk.capabilities().combined_gu);
        let fp = crate::weights::weight_footprint_for(g, vk.capabilities().exl3);
        let vram = vk.vram();
        // Per-layer rows ring at window+ubatch rows (see `kv_rows_at`) — what lets a mostly-SWA
        // model (gemma-4-31B: 50/60 layers SWA) price its KV small enough to take the try-resident
        // tier at real contexts instead of streaming.
        let (kv_k, kv_v) = kv_fit_fmts(cfg, ec);
        // Does weights + KV + the honest activation reserve fit at this (chunk, fmt)? Through the
        // SHARED predicate, so this decision and `kv_fit_ctx_for`'s price the same session against
        // the same ceiling — the ALLOCATOR's (`VramInfo::alloc_room`), not the raw free figure.
        // Against `vram.available` this could declare a model resident while planning 256 MiB the
        // VRAM guard will refuse, and the two ladders picked different rungs (gemma-3-12b @131072:
        // the fit math validated the context at 256 rows while this went resident at 512).
        let fits = |ubatch: usize| {
            dense_resident_fits(cfg, ec, fp.total(), &vram, want_ctx, ubatch, align)
        };
        // If `clamp_default_ctx` already rejected the resident fit and admitted this window via
        // `streamed_preload_fit`, keep that streamed decision instead of letting
        // `dense_resident_fits` (which omits `POST_KV_DEVICE_RESERVE`) override it back to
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
            if let Some(cand) =
                dense_resident_rung(cfg, ec, fp.total(), &vram, want_ctx, align, kv_k, kv_v)
            {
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
        let spill_armed = vk.kv_spill_armed() && cache_override.is_none();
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
                    // (`VramInfo::held`, `Backend::device_reclaimable`).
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
        // The weights that stay resident beside the streamed ones and the upload staging past the
        // reserve, priced exactly as the streamed fit prices them (`dense_stream_resident_held`) —
        // at the arena floor, not the bare footprint, which first-fit's block rounding leaves
        // short. Shared so a budget and the fit hold back one set of bytes; the bare footprint was
        // short by the arena's block rounding (Qwen3-1.7B, RX 7900 XTX: about 52 MB).
        let (resident_weights, staging) = dense_stream_resident_held(vk, g, cfg, ec, &groups);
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
        if let (Some(mut budget), false) = (budget, groups.is_empty()) {
            // Subtract the pinned upload ring from the VRAM arena budget only when it fits a
            // counted heap ([`staging_ring_vram_charge`]): on a non-ReBAR discrete GPU whose BAR
            // is smaller than the ring, the pool falls back to uncounted host RAM. Widened
            // to `max(ring_bytes, 2 * max_slot)` exactly as `DensePagerSession::new` allocates it
            // and as `dense_stream_load_held` prices it for the fit, at the price the guard charges
            // for it.
            let ring_bytes = pager_ring_bytes(budget, ec.paging.ring, max_slot);
            let ring_vram =
                staging_ring_vram_charge(ring_bytes, staging_vram_cap, staging_ring_doubled);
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
            kv_spill_host = priced.kv_spill_host;
            dense_host = vulkan_host_tier(g, "dense", &classes, &priced)?;
            // Reserve every pool's floor before splitting excess proportionally so heterogeneous
            // pools never overshoot `budget` when `budget >= stream_floor` (`dense_stream_pool_slots`).
            // `n_slots` is bounded ONLY by the VRAM budget share and this floor: the pool arena is
            // a `bufferDeviceAddress` buffer read purely by 64-bit pointer (`DensePagerSession`),
            // never bound as a descriptor.
            let slots = dense_stream_pool_slots(&pools, budget);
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
                    return Err(anyhow!(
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
                        gib(fp.total()),
                        gib(stream_floor),
                    ));
                }
                return Err(anyhow!(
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
                    fp.total() as f64 / 1e9,
                    alloc as f64 / 1e9,
                ));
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
            for (grp, &(pool, block_id)) in groups.iter().zip(&plan) {
                dense_plan.insert(grp.comps[0].clone(), (pool, block_id, grp.comps.clone()));
            }
        }
    }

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

    Ok(Box::new(move |name, tb, dt, numel| {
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
        if let Some((pool, block_id, comps)) = dense_plan.get(name) {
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
            let host = dense_host.get(*pool).and_then(|h| h.as_ref());
            let (bytes, plan_bytes) = match (host, tb.file_ranges()) {
                (Some(h), Some(ranges)) => {
                    let total: usize = ranges.iter().map(|(_, l)| l).sum();
                    h.register(infr_core::blockio::BlockDesc {
                        id: *block_id,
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
                            Ok(std::sync::Arc::new(
                                g.tensor_bytes_arc(c).map_err(|e| anyhow!("{e}"))?,
                            )
                                as std::sync::Arc<dyn AsRef<[u8]> + Send + Sync>)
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
                *pool,
                buf_id,
                infr_vulkan::pager::DenseSource {
                    bytes,
                    block_id: *block_id,
                },
            )
            .map_err(|e| anyhow!("{e}"))?;
            return Ok((placeholder, dt));
        }
        if let Some(l) = exps_layer(name).filter(|&l| l < n_paged) {
            if let (WBytes::Mmap(bytes), Some(role)) = (&tb, moe_role_of(name)) {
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
                let host = moe_host
                    .iter()
                    .find(|&&(r, sb, _)| r == role && sb == stride_bytes)
                    .and_then(|(_, _, h)| h.as_ref());
                let source_bytes = match host {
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
                    None => {
                        infr_vulkan::pager::ExpertBytes::Mmap(std::sync::Arc::new(bytes.clone())
                            as std::sync::Arc<dyn AsRef<[u8]> + Send + Sync>)
                    }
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
                return Ok((placeholder, dt));
            }
        }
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
        if let Some(r) = &releaser {
            r.release(name, tb);
        }
        Ok((buf, dt))
    }))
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

/// Open one Vulkan backend per physical device index (the shared front of every multi-GPU
/// `generate_*` wrapper). Errors name the failing `VulkanN`.
///
/// Every backend gets the SAME `Arc<Config>`: per-device configs are explicitly out of scope for
/// the config campaign, and today's multi-GPU paths all read one process environment, so one
/// shared handle reproduces that exactly.
fn open_vulkan_devices(
    devices: &[usize],
    ec: &EngineConfig,
) -> AResult<Vec<infr_vulkan::VulkanBackend>> {
    let cfg = std::sync::Arc::new(ec.clone());
    devices
        .iter()
        .map(|&idx| {
            infr_vulkan::VulkanBackend::new_on_with(idx, cfg.clone())
                .map_err(|e| anyhow!("vulkan init (Vulkan{idx}): {e}"))
        })
        .collect()
}

/// The arch guards the DENSE multi-GPU paths (pipeline, tensor-parallel) share: they cover
/// dense-attention Qwen3/Llama/Gemma only, rejecting MoE / qwen35 DeltaNet / gemma-E2B /
/// diffusion-gemma with a clear per-flag message (`label` = the env var). Expert parallelism has
/// its own guard (it REQUIRES MoE).
fn dense_multi_gpu_guard(cfg: &Config, label: &str) -> AResult<()> {
    if cfg.moe.is_some() {
        return Err(anyhow!(
            "{label} supports dense models only; this is an MoE model — use INFR_EXPERT_PARALLEL"
        ));
    }
    if cfg.has_recurrent_state() {
        return Err(anyhow!(
            "{label} does not support recurrent-state layers (qwen35 DeltaNet, LFM short \
             convolution); their placement is a separate slice"
        ));
    }
    if cfg.n_embd_per_layer > 0 {
        return Err(anyhow!(
            "{label} does not support gemma E2B per-layer embeddings"
        ));
    }
    if cfg.diffusion_gemma {
        return Err(anyhow!("{label} does not support diffusion-gemma"));
    }
    Ok(())
}

/// Drive `generate_dense_backend` as a ONE-SHOT (single conversation, no slot pool): fresh `None`
/// state, `want_ctx = prompt + max_new + 1`, and the eight trailing hooks (constraint / verify /
/// verify_ids / logits_out / h_out / denoise_req / req) all unused. The shared tail of the
/// multi-GPU `generate_*` wrappers, run inside [`backend_chunk_scope`] so the prefill chunk is
/// sized for `be`'s devices.
fn run_dense_oneshot(
    be: &dyn Backend,
    bind: &BindWeight<'_>,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    max_new: usize,
    on_token: impl FnMut(u32),
) -> AResult<(Vec<u32>, GenStats)> {
    let _chunk = backend_chunk_scope(be, cfg);
    generate_dense_backend(
        be,
        bind,
        g,
        cfg,
        ec,
        token_embd,
        ple,
        prompt,
        max_new,
        on_token,
        &mut None,
        prompt.len() + max_new + 1,
        None, // constraint
        None, // verify
        None, // verify_ids
        None, // logits_out
        None, // h_out
        None, // denoise_req
        None, // req
    )
}

/// The `multi.pipeline` device list (`INFR_PIPELINE=Vulkan0,Vulkan1,…`), or `None` for
/// single-device. Needs >=2 devices for a layer split; garbage or too-few errors LOUDLY — but now
/// at `Config::load`, not here, since the grammar and the minimum both moved into
/// `infr_core::config::parse_device_spec`. The `parse_device_spec` / `parse_device_list` pair this
/// crate used to own is DELETED — it was a second copy of that grammar.
pub fn pipeline_devices(ec: &EngineConfig) -> Option<&[usize]> {
    ec.multi.pipeline.as_deref()
}

/// A device-aware [`BindWeight`] for the multi-GPU pipeline: each weight is placed on the device
/// [`PipelineBackend::device_for_weight`] chooses (by tensor name — `blk.{l}.*` → layer `l`'s
/// device, `output*`/`token_embd` → last device) and wrapped in a single-device
/// [`infr_vulkan::PipelineBuffer`] so the executor can pin its readers to that device. Dense
/// resident weights only (pipeline v1 is dense-attention; the MoE-paged / dense-streamed placement
/// tiers of [`vulkan_moe_binder`] are out of scope).
fn pipeline_binder<'a>(
    pb: &'a infr_vulkan::PipelineBackend,
    g: &'a Gguf,
    cfg: &'a Config,
) -> Box<BindWeight<'a>> {
    Box::new(move |name: &str, tb: WBytes, dt: DType, numel: usize| {
        // lm_head / embedding tables (issue #77) are read only by dispatch-chunked ops, so they may
        // legitimately exceed the u32 element cap — mirror the resident/EP binders and exempt them
        // (a large/quantized-vocab lm_head must not hard-reject a model that runs single-device/EP).
        if !chunk_covered_dense_tensor(name) {
            check_bda_element_cap(name, "tensor", numel)?;
        }
        let d = pb.device_for_weight(name);
        if let Some((in_f, out_f)) = dense_weight_dims(g, cfg, name, numel) {
            check_bda_dense_chunk_cap(name, dt, in_f, out_f, &pb.backend(d).cfg().kernels.vulkan)?;
        }
        let bytes = tb.materialize();
        let padded = infr_vulkan::linear::pad_to_u32_align(&bytes);
        let buf = pb
            .backend(d)
            .alloc_uninit(padded.len(), BufferUsage::Weights)
            .map_err(|e| anyhow!("{e}"))?;
        pb.backend(d)
            .upload(buf.as_ref(), &padded)
            .map_err(|e| anyhow!("{e}"))?;
        Ok((infr_vulkan::PipelineBuffer::single(d, buf), dt))
    })
}

/// Multi-GPU PIPELINE (layer-split) dense generation — the layers of ONE model are split across
/// the `devices` (a physical index list, e.g. `[0, 1]`), each layer's weights + KV resident on its
/// device, the residual hidden state handed across at the split (P2P dma-buf when available, else
/// host-bounce). The forward is BIT-IDENTICAL to the same model run single-device (identical ops +
/// per-device kernels; only the boundary residual crosses via a value-preserving copy).
///
/// Dense attention models only (Qwen3/Llama/Gemma-dense); MoE / qwen35 DeltaNet / gemma E2B / the
/// paged + streamed weight tiers are rejected with a clear message (they need per-layer placement
/// work beyond this slice). Runs one-shot (a single conversation, no slot pool).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn generate_dense_vulkan_pipeline(
    devices: &[usize],
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    max_new: usize,
    on_token: impl FnMut(u32),
) -> AResult<(Vec<u32>, GenStats)> {
    dense_multi_gpu_guard(cfg, "INFR_PIPELINE")?;
    let backends = open_vulkan_devices(devices, ec)?;
    let layer_map = infr_vulkan::PipelineBackend::balanced_layer_map(cfg.n_layer, backends.len());
    // Placement report: how many layers landed on each physical device.
    let names = backends
        .iter()
        .map(|b| {
            use infr_core::backend::Backend;
            b.capabilities().name
        })
        .collect::<Vec<_>>();
    // `multi.pipeline_p2p` (`INFR_PIPELINE_HOST` inverted): its ABSENCE selects P2P.
    let use_p2p = ec.multi.pipeline_p2p;
    let pb = infr_vulkan::PipelineBackend::new(backends, layer_map.clone(), use_p2p)
        .map_err(|e| anyhow!("{e}"))?;
    tracing::info!(
        "pipeline: {}-way layer split of {} layers:",
        devices.len(),
        cfg.n_layer
    );
    for (di, &idx) in devices.iter().enumerate() {
        let lo = layer_map.iter().position(|&d| d == di);
        let hi = layer_map.iter().rposition(|&d| d == di);
        let count = layer_map.iter().filter(|&&d| d == di).count();
        match (lo, hi) {
            (Some(lo), Some(hi)) => tracing::info!(
                "  Vulkan{idx} ({}): layers [{lo}..={hi}] ({count} layers){}",
                names[di],
                if di + 1 < devices.len() {
                    ""
                } else {
                    " + final norm + lm_head"
                }
            ),
            _ => tracing::info!("  Vulkan{idx} ({}): (no layers)", names[di]),
        }
    }
    let bind = pipeline_binder(&pb, g, cfg);
    run_dense_oneshot(
        &pb, &*bind, g, cfg, ec, token_embd, ple, prompt, max_new, on_token,
    )
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
// Tensor parallelism (dense) — Megatron-style intra-op weight sharding. See `infr_vulkan::tp`.
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// The `multi.tensor_parallel` device list (`INFR_TENSOR_PARALLEL=Vulkan0,Vulkan1,…`), or `None`
/// when unset. Sibling of [`pipeline_devices`]; needs >=2 devices for a real split.
pub fn tensor_parallel_devices(ec: &EngineConfig) -> Option<&[usize]> {
    ec.multi.tensor_parallel.as_deref()
}

/// The tensor-parallel device role of a weight (by GGUF tensor name), plus its INNER dim `in_f` (for
/// the row-parallel byte stride). `None` = replicated (norms, biases, embeddings, the LM head).
///
/// Column-parallel (sliced by output rows): q/k/v/gate/up. Row-parallel (sliced by input columns):
/// attn_output / ffn_down.
fn tp_weight_role(name: &str, cfg: &Config) -> Option<(infr_vulkan::TpRole, usize)> {
    let layer = name
        .strip_prefix("blk.")
        .and_then(|r| r.split('.').next())
        .and_then(|s| s.parse::<usize>().ok());
    let l = layer?;
    // Only a projection MATRIX is sharded. Its bias (qwen2's `attn_q.bias`) shares the projection
    // name, but it is a 1-D vector the column slicer cannot cut by rows; biases are replicated.
    // e.g. "attn_q" from "blk.3.attn_q.weight"
    let after = name.strip_suffix(".weight")?.rsplit('.').next()?;
    let ne = cfg.n_embd;
    let qrow = cfg.n_head * cfg.layer_head_dim(l);
    let nff = cfg.layer_n_ff(l);
    match after {
        "attn_q" | "attn_k" | "attn_v" => Some((infr_vulkan::TpRole::Column, ne)),
        "ffn_gate" | "ffn_up" => Some((infr_vulkan::TpRole::Column, ne)),
        "attn_output" => Some((infr_vulkan::TpRole::Row, qrow)),
        "ffn_down" => Some((infr_vulkan::TpRole::Row, nff)),
        _ => None, // attn_norm/ffn_norm/q_norm/k_norm/biases → replicated
    }
}

/// Refuse a model with q/k/v projection biases under tensor parallelism. Each rank computes only
/// its band of the column-sharded projection, and the TP lowering has no sharded `Op::AddBias`
/// to add the matching band of a replicated bias (it refuses an elementwise op on a sharded
/// tensor) — so say which model feature is missing rather than fail in the lowering.
fn tp_bias_guard(cfg: &Config) -> AResult<()> {
    if cfg.qkv_bias {
        return Err(anyhow!(
            "INFR_TENSOR_PARALLEL does not support attention q/k/v projection biases \
             (attn_q/attn_k/attn_v.bias, e.g. qwen2): sharding their projections needs a sharded \
             bias add — run this model on one device or with INFR_PIPELINE"
        ));
    }
    Ok(())
}

/// Column slice: rank `r` of `world` takes the contiguous output-row band
/// `[r·out_f/W, (r+1)·out_f/W)` of a row-major `[out_f, in_f]` tensor. Quant-block-safe: blocks tile
/// along `in_f` (within a row), so a whole-row band never cuts a block.
fn tp_slice_column(
    bytes: &[u8],
    dt: DType,
    in_f: usize,
    r: usize,
    world: usize,
) -> AResult<Vec<u8>> {
    let (be, bb) = infr_gguf::block_layout(dt);
    if !in_f.is_multiple_of(be) {
        return Err(anyhow!(
            "tp column slice: in_f={in_f} not a multiple of block {be}"
        ));
    }
    let row_bytes = (in_f / be) * bb;
    if !bytes.len().is_multiple_of(row_bytes) {
        return Err(anyhow!(
            "tp column slice: {} bytes not a multiple of row {row_bytes}",
            bytes.len()
        ));
    }
    let out_f = bytes.len() / row_bytes;
    if !out_f.is_multiple_of(world) {
        return Err(anyhow!(
            "tp column slice: out_f={out_f} not divisible by world {world}"
        ));
    }
    let rows = out_f / world;
    let start = r * rows * row_bytes;
    Ok(bytes[start..start + rows * row_bytes].to_vec())
}

/// Row slice: rank `r` takes the input-column band `[r·in_f/W, (r+1)·in_f/W)` of every one of the
/// `out_f` rows and re-packs them contiguously into a `[out_f, in_f/W]` tensor. Needs `in_f/W`
/// block-aligned so each per-row band is a whole number of quant blocks.
fn tp_slice_row(bytes: &[u8], dt: DType, in_f: usize, r: usize, world: usize) -> AResult<Vec<u8>> {
    let (be, bb) = infr_gguf::block_layout(dt);
    if !in_f.is_multiple_of(be * world) {
        return Err(anyhow!(
            "tp row slice: in_f={in_f} not divisible by world·block ({world}·{be}) — the input-column \
             split must land on quant-block boundaries"
        ));
    }
    let row_bytes = (in_f / be) * bb;
    if !bytes.len().is_multiple_of(row_bytes) {
        return Err(anyhow!(
            "tp row slice: {} bytes not a multiple of row {row_bytes}",
            bytes.len()
        ));
    }
    let out_f = bytes.len() / row_bytes;
    let band_bytes = ((in_f / world) / be) * bb;
    let col_off = r * band_bytes;
    let mut out = Vec::with_capacity(out_f * band_bytes);
    for row in 0..out_f {
        let s = row * row_bytes + col_off;
        out.extend_from_slice(&bytes[s..s + band_bytes]);
    }
    Ok(out)
}

/// A device-aware [`BindWeight`] for tensor parallelism: q/k/v/gate/up are COLUMN-sliced (output
/// rows), attn_output/ffn_down are ROW-sliced (input columns) and each rank uploads only its slice;
/// norms/biases/embeddings/lm_head are REPLICATED to every rank. Each slice is padded to u32
/// alignment and uploaded to its rank's device, returned as an `infr_vulkan::TpBuffer` carrying the
/// device role the TP lowering reads.
fn tensor_parallel_binder<'a>(
    tp: &'a infr_vulkan::TensorParallelBackend,
    g: &'a Gguf,
    cfg: &'a Config,
) -> Box<BindWeight<'a>> {
    let world = tp.world();
    Box::new(move |name: &str, tb: WBytes, dt: DType, numel: usize| {
        // lm_head / embedding tables (issue #77) are read only by dispatch-chunked ops, so they may
        // legitimately exceed the u32 element cap — mirror the resident/EP binders and exempt them
        // (they are replicated below, never sharded, so the whole-tensor cap would wrongly reject a
        // large/quantized-vocab lm_head that runs fine single-device/EP).
        if !chunk_covered_dense_tensor(name) {
            check_bda_element_cap(name, "tensor", numel)?;
        }
        if let Some((in_f, out_f)) = dense_weight_dims(g, cfg, name, numel) {
            let (rank_in, rank_out) = match tp_weight_role(name, cfg) {
                Some((infr_vulkan::TpRole::Column, _)) => (in_f, out_f / world),
                Some((infr_vulkan::TpRole::Row, _)) => (in_f / world, out_f),
                _ => (in_f, out_f),
            };
            check_bda_dense_chunk_cap(
                name,
                dt,
                rank_in,
                rank_out,
                &tp.rank(0).cfg().kernels.vulkan,
            )?;
        }
        match tp_weight_role(name, cfg) {
            Some((role, in_f)) => {
                // Every rank's slice is cut from the whole tensor, so this binder needs the bytes
                // themselves — materialize once for all `world` cuts, not per rank.
                let tb = tb.materialize();
                let mut bufs = Vec::with_capacity(world);
                for r in 0..world {
                    let slice = match role {
                        infr_vulkan::TpRole::Column => tp_slice_column(&tb, dt, in_f, r, world)?,
                        infr_vulkan::TpRole::Row => tp_slice_row(&tb, dt, in_f, r, world)?,
                        infr_vulkan::TpRole::Replicated => tb.to_vec(),
                    };
                    let padded = infr_vulkan::linear::pad_to_u32_align(&slice);
                    let buf = tp
                        .rank(r)
                        .alloc_uninit(padded.len(), BufferUsage::Weights)
                        .map_err(|e| anyhow!("{e}"))?;
                    tp.rank(r)
                        .upload(buf.as_ref(), &padded)
                        .map_err(|e| anyhow!("{e}"))?;
                    bufs.push(buf);
                }
                Ok((infr_vulkan::TpBuffer::weight(role, bufs), dt))
            }
            None => {
                // Replicated: the full padded tensor on every rank.
                let bytes = tb.materialize();
                let padded = infr_vulkan::linear::pad_to_u32_align(&bytes);
                let mut bufs = Vec::with_capacity(world);
                for r in 0..world {
                    let buf = tp
                        .rank(r)
                        .alloc_uninit(padded.len(), BufferUsage::Weights)
                        .map_err(|e| anyhow!("{e}"))?;
                    tp.rank(r)
                        .upload(buf.as_ref(), &padded)
                        .map_err(|e| anyhow!("{e}"))?;
                    bufs.push(buf);
                }
                Ok((infr_vulkan::TpBuffer::replica(bufs), dt))
            }
        }
    })
}

/// Multi-GPU TENSOR-PARALLEL (dense) generation — each transformer layer's weight matrices are
/// SHARDED across the `devices` (column-parallel q/k/v/gate/up, row-parallel o/down), each device
/// computes its shard and the partials are all-reduced (P2P dma-buf) per attention + per FFN. The
/// output equals the single-device forward to reduction-order tolerance. Dense attention models only.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn generate_dense_vulkan_tp(
    devices: &[usize],
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    max_new: usize,
    on_token: impl FnMut(u32),
) -> AResult<(Vec<u32>, GenStats)> {
    dense_multi_gpu_guard(cfg, "INFR_TENSOR_PARALLEL")?;
    tp_bias_guard(cfg)?;
    let backends = open_vulkan_devices(devices, ec)?;
    let names = backends
        .iter()
        .map(|b| {
            use infr_core::backend::Backend;
            b.capabilities().name
        })
        .collect::<Vec<_>>();
    // `multi.tp_p2p` (`INFR_TP_HOST` inverted): its ABSENCE selects P2P.
    let use_p2p = ec.multi.tp_p2p;
    let tp =
        infr_vulkan::TensorParallelBackend::new(backends, cfg.n_head, cfg.n_kv, cfg.n_ff, use_p2p)
            .map_err(|e| anyhow!("{e}"))?;
    tracing::info!(
        "tensor-parallel: {}-way weight split (n_head={}, n_kv={}, n_ff={}):",
        devices.len(),
        cfg.n_head,
        cfg.n_kv,
        cfg.n_ff
    );
    for (di, &idx) in devices.iter().enumerate() {
        tracing::info!(
            "  Vulkan{idx} ({}): rank {di} — {}/{} heads, {}/{} kv-heads, {}/{} ffn per matrix",
            names[di],
            cfg.n_head / devices.len(),
            cfg.n_head,
            cfg.n_kv / devices.len(),
            cfg.n_kv,
            cfg.n_ff / devices.len(),
            cfg.n_ff,
        );
    }
    let bind = tensor_parallel_binder(&tp, g, cfg);
    run_dense_oneshot(
        &tp, &*bind, g, cfg, ec, token_embd, ple, prompt, max_new, on_token,
    )
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
// Expert parallelism (MoE) — shard the experts across devices. See `infr_vulkan::ep`.
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// The `multi.expert_parallel` device list (`INFR_EXPERT_PARALLEL=Vulkan0,Vulkan1,…`), or `None`
/// when unset. Sibling of [`tensor_parallel_devices`], but its minimum is **1**, not 2 (a single
/// device is the identity, used only as the correctness reference) — the three minimums differ and
/// are preserved by the env layer.
pub fn expert_parallel_devices(ec: &EngineConfig) -> Option<&[usize]> {
    ec.multi.expert_parallel.as_deref()
}

/// Whether `name` is a stacked expert-bank weight (`ffn_{gate,up,down}_exps` or fused
/// `ffn_gate_up_exps`) — the ONLY tensors Expert Parallelism shards; everything else is replicated.
fn is_expert_bank(name: &str) -> bool {
    name.ends_with("ffn_gate_exps.weight")
        || name.ends_with("ffn_up_exps.weight")
        || name.ends_with("ffn_down_exps.weight")
        || name.ends_with("ffn_gate_up_exps.weight")
}

/// A device-aware [`BindWeight`] for Expert Parallelism: the stacked expert banks
/// (`ffn_{gate,up,down}_exps`) are split by EXPERT — rank `r` of `world` gets the contiguous band
/// `[r·E/W, (r+1)·E/W)` (each per-expert slice is `nbytes/n_expert`, block-aligned, so a whole-band
/// cut never splits a quant block) and uploads ONLY that band; every other weight (router,
/// attention, norms, embeddings, the LM head) is REPLICATED to every rank. Each slice/replica is
/// padded to u32 alignment and uploaded to its rank's device, returned as an
/// `infr_vulkan::EpBuffer`.
fn expert_parallel_binder<'a>(
    ep: &'a infr_vulkan::ExpertParallelBackend,
    g: &'a Gguf,
    cfg: &'a Config,
) -> Box<BindWeight<'a>> {
    let world = ep.world();
    let n_expert = cfg.moe.as_ref().map(|m| m.n_expert).unwrap_or(0).max(1);
    Box::new(move |name: &str, tb: WBytes, dt: DType, numel: usize| {
        if is_expert_bank(name) {
            // Split the bank by expert. The stacked bank is `n_expert` contiguous per-expert slices
            // (the arena kernels index `arena + expert·stride`), so band `[r·nl, (r+1)·nl)` is a
            // contiguous byte range and its per-expert element cap is `numel/n_expert`.
            let total = tb.len();
            if !total.is_multiple_of(n_expert) {
                return Err(anyhow!(
                    "ep: expert bank '{name}' {total} bytes not divisible by n_expert={n_expert}"
                ));
            }
            let stride_bytes = total / n_expert;
            if !n_expert.is_multiple_of(world) {
                return Err(anyhow!(
                    "ep: n_expert={n_expert} not divisible by world {world}"
                ));
            }
            let nl = n_expert / world;
            check_bda_element_cap(name, "per-expert slice", numel / n_expert)?;
            // Each rank uploads its own band of the bank, so the bytes are needed here.
            let tb = tb.materialize();
            let mut bufs = Vec::with_capacity(world);
            for r in 0..world {
                let start = r * nl * stride_bytes;
                let slice = &tb[start..start + nl * stride_bytes];
                let padded = infr_vulkan::linear::pad_to_u32_align(slice);
                let buf = ep
                    .rank(r)
                    .alloc_uninit(padded.len(), BufferUsage::Weights)
                    .map_err(|e| anyhow!("{e}"))?;
                ep.rank(r)
                    .upload(buf.as_ref(), &padded)
                    .map_err(|e| anyhow!("{e}"))?;
                bufs.push(buf);
            }
            Ok((infr_vulkan::EpBuffer::shard(bufs), dt))
        } else {
            // Replicated: the full padded tensor on every rank. Mirror the resident binder's
            // per-expert-slice / chunk-covered / whole-tensor element-cap policy for non-bank
            // weights (a replicated router is a whole tensor; lm_head/token_embd are chunk-covered).
            if chunk_covered_dense_tensor(name) {
                // no whole-tensor cap (dispatch-chunked reads)
            } else {
                check_bda_element_cap(name, "tensor", numel)?;
            }
            if let Some((in_f, out_f)) = dense_weight_dims(g, cfg, name, numel) {
                check_bda_dense_chunk_cap(name, dt, in_f, out_f, &ep.rank(0).cfg().kernels.vulkan)?;
            }
            let bytes = tb.materialize();
            let padded = infr_vulkan::linear::pad_to_u32_align(&bytes);
            let mut bufs = Vec::with_capacity(world);
            for r in 0..world {
                let buf = ep
                    .rank(r)
                    .alloc_uninit(padded.len(), BufferUsage::Weights)
                    .map_err(|e| anyhow!("{e}"))?;
                ep.rank(r)
                    .upload(buf.as_ref(), &padded)
                    .map_err(|e| anyhow!("{e}"))?;
                bufs.push(buf);
            }
            Ok((infr_vulkan::EpBuffer::wrap(bufs), dt))
        }
    })
}

/// The architectures expert parallelism refuses, checked before any device is opened. Returns the
/// model's routed-expert config, which EP requires.
fn expert_parallel_guard(cfg: &Config) -> AResult<&crate::MoeConfig> {
    let Some(moe) = cfg.moe.as_ref() else {
        return Err(anyhow!(
            "INFR_EXPERT_PARALLEL needs a routed-expert (MoE) model — this is a dense model (use \
             INFR_TENSOR_PARALLEL or INFR_PIPELINE)"
        ));
    };
    if cfg.qwen35 {
        return Err(anyhow!(
            "INFR_EXPERT_PARALLEL does not yet support qwen35 (DeltaNet recurrent-state replication \
             is a separate slice)"
        ));
    }
    if cfg.shexp_ff > 0 {
        return Err(anyhow!(
            "INFR_EXPERT_PARALLEL v1 does not yet place a SHARED expert (qwen35moe / llama4 \
             MoeSharedExpertAdd) — only routed-only MoE (qwen3moe). Shared-expert placement is a \
             separate slice"
        ));
    }
    if cfg.n_embd_per_layer > 0 {
        return Err(anyhow!(
            "INFR_EXPERT_PARALLEL does not support gemma E2B per-layer embeddings"
        ));
    }
    if cfg.diffusion_gemma {
        return Err(anyhow!(
            "INFR_EXPERT_PARALLEL does not support diffusion-gemma"
        ));
    }
    // The dual dense ∥ MoE FFN (gemma4 26B-A4B): its dense branch is computed before the MoE op
    // and summed after it, across the cut EP makes there, and its per-expert down scale is
    // indexed by the band-local expert id. Neither is carried by the EP lowering.
    if cfg.dual_moe() {
        return Err(anyhow!(
            "INFR_EXPERT_PARALLEL does not support gemma4 MoE (the dual dense + MoE FFN with a \
             per-expert down scale) — run it on one device"
        ));
    }
    Ok(moe)
}

/// Multi-GPU EXPERT-PARALLEL (MoE) generation — the model's experts are split across the `devices`
/// (rank `r` owns experts `[r·E/W, (r+1)·E/W)`), the router + attention + norms run replicated on
/// every rank, each rank computes only its band's experts, and one P2P all-reduce per MoE layer
/// combines the partial expert outputs. The output equals the single-device MoE to reduction-order
/// tolerance (token-identical greedy). qwen3moe (split gate/up, softmax, no shared expert) in v1.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn generate_moe_vulkan_ep(
    devices: &[usize],
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    max_new: usize,
    on_token: impl FnMut(u32),
) -> AResult<(Vec<u32>, GenStats)> {
    let moe = expert_parallel_guard(cfg)?;
    let backends = open_vulkan_devices(devices, ec)?;
    let names = backends
        .iter()
        .map(|b| {
            use infr_core::backend::Backend;
            b.capabilities().name
        })
        .collect::<Vec<_>>();
    // `multi.ep_p2p` (`INFR_EP_HOST` inverted): its ABSENCE selects P2P.
    let use_p2p = ec.multi.ep_p2p;
    let ep = infr_vulkan::ExpertParallelBackend::new(backends, moe.n_expert, use_p2p)
        .map_err(|e| anyhow!("{e}"))?;
    let nl = ep.experts_per_device();
    tracing::info!(
        "expert-parallel: {}-way expert split ({} experts, {} used/token → {nl} experts/device):",
        devices.len(),
        moe.n_expert,
        moe.n_used,
    );
    for (di, &idx) in devices.iter().enumerate() {
        tracing::info!(
            "  Vulkan{idx} ({}): rank {di} — experts [{}..{}) ({nl} of {})",
            names[di],
            di * nl,
            (di + 1) * nl,
            moe.n_expert,
        );
    }
    let bind = expert_parallel_binder(&ep, g, cfg);
    run_dense_oneshot(
        &ep, &*bind, g, cfg, ec, token_embd, ple, prompt, max_new, on_token,
    )
}

/// Metal seam runner: the SAME dense forward as [`generate_dense_cpu`], on the reference Metal
/// backend through the agnostic [`Graph`]. Weights are uploaded to Metal buffers in their NATIVE
/// GGUF dtype (the backend dequantizes lazily in its own `bytes_to_f32`, exactly like the CPU
/// interpreter — so a quant weight occupies ~quant size, not 8× f32).
#[cfg(target_os = "macos")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn generate_dense_metal(
    mtl: &infr_metal::MetalBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    max_new: usize,
    req: Option<&crate::sampling::RequestCtx>,
    on_token: impl FnMut(u32),
) -> AResult<(Vec<u32>, GenStats)> {
    generate_dense_metal_session(
        mtl,
        g,
        cfg,
        ec,
        token_embd,
        ple,
        prompt,
        max_new,
        on_token,
        &mut None,
        prompt.len() + max_new + 1,
        None,
        req,
    )
}

/// Persistent-session Metal seam runner — the Metal twin of [`generate_dense_vulkan_session`]:
/// weights upload once into `state`, the KV cache is sized to `want_ctx`, and each call prefills
/// only the suffix that differs from the tokens already materialized in the cache.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn generate_dense_metal_session(
    mtl: &infr_metal::MetalBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    max_new: usize,
    on_token: impl FnMut(u32),
    state: &mut Option<SeamKv>,
    want_ctx: usize,
    constraint: Option<&mut crate::grammar::Constraint>,
    req: Option<&crate::sampling::RequestCtx>,
) -> AResult<(Vec<u32>, GenStats)> {
    generate_dense_backend(
        mtl,
        &metal_upload_bind(mtl),
        g,
        cfg,
        ec,
        token_embd,
        ple,
        prompt,
        max_new,
        on_token,
        state,
        want_ctx,
        constraint,
        None,
        None,
        None,
        None,
        None,
        req,
    )
}

/// Speculative VERIFY on the Metal seam: one batched forward of `tokens`' un-cached suffix with
/// the LM head on every suffix row. Returns the [m, vocab] logits plus the graph-execute
/// seconds, and leaves the session's KV + `cached` covering all of `tokens` — the caller
/// commits the accepted prefix and the next call's prefix diff overwrites whatever was
/// speculatively written past it.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn verify_dense_metal2(
    mtl: &infr_metal::MetalBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
    state: &mut Option<SeamKv>,
    want_ctx: usize,
) -> AResult<(Vec<f32>, f64)> {
    let mut logits = Vec::new();
    let (_, stats) = generate_dense_backend(
        mtl,
        &metal_upload_bind(mtl),
        g,
        cfg,
        ec,
        token_embd,
        ple,
        tokens,
        0,
        |_| {},
        state,
        want_ctx,
        None,
        Some(&mut logits),
        None,
        None,
        None,
        None,
        None,
    )?;
    Ok((logits, stats.prompt_secs))
}

/// DiffusionGemma Phase-1 validation: a causal prefill of `tokens` (a fresh one-shot forward, no
/// session) through the CPU reference backend, returning the LAST token's raw (pre-softmax, post-
/// softcap) logits. Rides the ordinary per-token decode loop (`max_new = 1`, the one generated
/// token discarded) — MoE-compatible, unlike the batched `verify` path.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn verify_dense_cpu(
    g: &Gguf,
    cfg: &Config,
    ec: &std::sync::Arc<EngineConfig>,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
) -> AResult<Vec<f32>> {
    let cpu_be = CpuBackend::new_with(ec.clone());
    let mut logits = Vec::new();
    let mut state = None;
    generate_dense_backend(
        &cpu_be,
        &cpu_upload_bind(&cpu_be),
        g,
        cfg,
        ec,
        token_embd,
        ple,
        tokens,
        1,
        |_| {},
        &mut state,
        tokens.len() + 2,
        None,
        None,
        None,
        Some(&mut logits),
        None,
        None,
        None,
    )?;
    Ok(logits)
}

/// [`verify_dense_cpu`]'s MTP twin (issue #33, docs/models/mtp.md): ALSO captures the LM-head
/// input rows (`h_out` — `DecodeHandles::h_out`'s doc) alongside the logits, for the
/// `lm_head(h_row) == logits_row` consistency check the tests pin.
/// Returns `(logits, h)`, both `[vocab]`/`[n_embd]` for the last prompt token.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn verify_dense_cpu_with_h(
    g: &Gguf,
    cfg: &Config,
    ec: &std::sync::Arc<EngineConfig>,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
) -> AResult<(Vec<f32>, Vec<f32>)> {
    let cpu_be = CpuBackend::new_with(ec.clone());
    let mut logits = Vec::new();
    let mut h = Vec::new();
    let mut state = None;
    generate_dense_backend(
        &cpu_be,
        &cpu_upload_bind(&cpu_be),
        g,
        cfg,
        ec,
        token_embd,
        ple,
        tokens,
        1,
        |_| {},
        &mut state,
        tokens.len() + 2,
        None,
        None,
        None,
        Some(&mut logits),
        Some(&mut h),
        None,
        None,
    )?;
    Ok((logits, h))
}

/// [`verify_dense_cpu_with_h`]'s ALL-ROWS twin (MTP, issue #33): rides the speculative-
/// VERIFY batched forward (the `verify` param, not `logits_out`) so `h`/`logits` cover EVERY one of
/// `tokens`, not just the last — the shape `crate::mtp::catch_up` needs to prime the head's KV over
/// a whole prompt in one call (`docs/models/mtp.md`'s `process()` runs after every target ubatch, not just
/// the sampled row). Dense non-MoE models only (mirrors the VERIFY branch's own guard). Returns
/// `(logits [tokens.len()*vocab], h [tokens.len()*n_embd])`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn verify_rows_cpu_with_h(
    g: &Gguf,
    cfg: &Config,
    ec: &std::sync::Arc<EngineConfig>,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
) -> AResult<(Vec<f32>, Vec<f32>)> {
    let cpu_be = CpuBackend::new_with(ec.clone());
    let mut logits = Vec::new();
    let mut h = Vec::new();
    let mut state = None;
    generate_dense_backend(
        &cpu_be,
        &cpu_upload_bind(&cpu_be),
        g,
        cfg,
        ec,
        token_embd,
        ple,
        tokens,
        0,
        |_| {},
        &mut state,
        tokens.len() + 2,
        None,
        Some(&mut logits),
        None,
        None,
        Some(&mut h),
        None,
        None,
    )?;
    Ok((logits, h))
}

/// The Vulkan binder the one-shot verify forwards and MTP Vulkan paths share: check the BDA chunk
/// cap on dense weights, pad each weight to a 4-byte multiple, and upload it.
pub(crate) fn vulkan_upload_bind<'a>(
    vk: &'a infr_vulkan::VulkanBackend,
    g: &'a Gguf,
    cfg: &'a Config,
) -> Box<BindWeight<'a>> {
    Box::new(move |name, tb, dt, numel| {
        if let Some((in_f, out_f)) = dense_weight_dims(g, cfg, name, numel) {
            check_bda_dense_chunk_cap(name, dt, in_f, out_f, &vk.cfg().kernels.vulkan)?;
        }
        let bytes = tb.materialize();
        let padded = infr_vulkan::linear::pad_to_u32_align(&bytes);
        let buf = vk
            .alloc(padded.len(), BufferUsage::Weights)
            .map_err(|e| anyhow!("{e}"))?;
        vk.upload(buf.as_ref(), &padded)
            .map_err(|e| anyhow!("{e}"))?;
        Ok((buf, dt))
    })
}

/// [`verify_dense_cpu`]'s Vulkan twin — the same one-shot causal prefill through the production
/// Vulkan seam, for the CPU/Vulkan cross-backend parity check.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn verify_dense_vulkan(
    vk: &infr_vulkan::VulkanBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
) -> AResult<Vec<f32>> {
    let _scope = enter_model_scope(vk, cfg);
    let mut logits = Vec::new();
    let mut state = None;
    generate_dense_backend(
        vk,
        &vulkan_upload_bind(vk, g, cfg),
        g,
        cfg,
        ec,
        token_embd,
        ple,
        tokens,
        1,
        |_| {},
        &mut state,
        tokens.len() + 2,
        None,
        None,
        None,
        Some(&mut logits),
        None,
        None,
        None,
    )?;
    Ok(logits)
}

/// [`verify_rows_cpu_with_h`]'s Vulkan twin without the `h` rows: one batched forward of every
/// token through the production Vulkan seam, returning `[tokens.len() * vocab]` logits — the
/// all-positions shape a next-token accuracy comparison against the CPU reference needs. Dense
/// non-MoE models only, as the VERIFY branch it rides.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn verify_rows_vulkan(
    vk: &infr_vulkan::VulkanBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
) -> AResult<Vec<f32>> {
    let _scope = enter_model_scope(vk, cfg);
    let mut logits = Vec::new();
    let mut state = None;
    generate_dense_backend(
        vk,
        &vulkan_upload_bind(vk, g, cfg),
        g,
        cfg,
        ec,
        token_embd,
        ple,
        tokens,
        0,
        |_| {},
        &mut state,
        tokens.len() + 2,
        None,
        Some(&mut logits),
        None,
        None,
        None,
        None,
        None,
    )?;
    Ok(logits)
}

/// The backend a teacher-forced run drives ([`crate::SeamModel::forced_logits`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForcedOn {
    /// The CPU backend in reference mode (`kernels.cpu.reference`: quantized weights decoded to
    /// f32 and dotted in f32, no int8 activations).
    CpuReference,
    /// The production CPU backend.
    Cpu,
    /// The Vulkan backend on the engine configuration's device.
    Vulkan,
}

/// Which prefill rows a teacher-forced run scores ([`crate::SeamModel::forced_logits`]). Each
/// scored row costs a vocabulary-wide head the production prefill never runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillHead {
    /// Every prompt row before the frontier.
    All,
    /// The last row of each prefill chunk.
    LastOfChunk,
    /// No prefill row: the batched prefill runs exactly as in production, and only the decode
    /// rows are scored.
    Off,
    /// Every prompt row from this position on, to the frontier: the tail of a long prompt, so a
    /// run at depth reads back as many vocabulary-wide rows as it scores and no more. A chunk
    /// that straddles the position runs the head over its rows from there on.
    From(usize),
}

/// What a teacher-forced run produced: the logits at every position it scored, in position
/// order. See [`crate::SeamModel::forced_logits`].
#[derive(Clone, Debug)]
pub struct ForcedLogits {
    /// The scored positions; row `r` of `logits` is the next-token distribution after
    /// `seq[..=positions[r]]`.
    pub positions: Vec<usize>,
    /// `[positions.len() * vocab]` raw logits (post-softcap, pre-softmax).
    pub logits: Vec<f32>,
    pub vocab: usize,
    /// How many of the leading rows came from the batched prefill; the rest came from one decode
    /// step each.
    pub prefill_rows: usize,
    /// The whole sequence the run fed: the prompt, then each forced token.
    pub seq: Vec<u32>,
    /// The compute kernels the backend built for the run (Vulkan; empty on the CPU), so a test
    /// can assert which kernel families a configuration actually reached.
    pub kernels: Vec<&'static str>,
    /// The backend ran with the packed int8 dot (`Capabilities::i8_dot`: the device has it and
    /// `kernels.vulkan.i8_dot` did not turn it off); `false` on the CPU. A configuration meant to
    /// score the int8 kernels says nothing of them when this is `false`.
    pub i8_dot: bool,
    /// The backend exposed live 16×16×16 f16 cooperative-matrix kernels
    /// (`Capabilities::f16_coopmat`: `false` on non-coopmat GPUs, forced wave64,
    /// `INFR_NO_COOPMAT`, and the CPU).
    pub f16_coopmat: bool,
    /// The backend's resolved `gemm.float_coopmat` tuning value, whichever level set it (a device
    /// row such as `radv-rdna4-float-coopmat-off`, the config, or `INFR_TUNE`): F16 and BF16
    /// prefill Linears take the cooperative-matrix GEMMs where the device has them. `false` on
    /// the CPU.
    pub float_coopmat: bool,
    /// The backend's resolved `gemm.quant_coopmat` tuning value, whichever level set it:
    /// quantized-weight prefill Linears take the cooperative-matrix GEMMs where the device has
    /// them. `false` on the CPU.
    pub quant_coopmat: bool,
    /// The backend's resolved `gemm.coopmat_fresh_acc` tuning value, whichever level set it (a
    /// device row such as `radv-rdna4-coopmat-fresh-acc`, the config, or `INFR_TUNE`): the f16
    /// coopmat GEMMs accumulate each BK tile in fresh accumulators. `false` on the CPU.
    pub coopmat_fresh_acc: bool,
    /// The GPU architecture bucket (`DeviceFacts::arch`, e.g. `"AmdRdna3"`, `"AmdRdna2"`); `None`
    /// on the CPU or backends without a tuning device table.
    pub device_arch: Option<&'static str>,
    /// The Vulkan driver identifier (`DeviceFacts::driver`, e.g. `"MESA_RADV"`,
    /// `"AMD_PROPRIETARY"`); `None` on the CPU or when the driver reports none.
    pub device_driver: Option<String>,
    /// What the backend's own routers selected at every position the run fed, whether or not
    /// the run was forced along another run's selection; `None` for a model with no
    /// router-selected expert layer.
    pub routing: Option<Routing>,
    /// The first position of each chunk of the batched prefill, in order; empty when the run
    /// scored no prefill row ([`PrefillHead::Off`]) or took no batched prefill.
    pub chunk_starts: Vec<usize>,
    /// Which data type each phase's Linear and attention dispatches computed in (Vulkan; `None`
    /// on the CPU): `docs/testing/gpu-tolerance.md`, "The precision report".
    pub precision: Option<infr_core::precision::PrecisionReport>,
    /// The choices that shaped the run's graphs, which an emulated CPU reference of it makes the
    /// same way ([`crate::SeamModel::forced_logits_emulated`]).
    pub shape: GraphShape,
}

/// The backend choices that decide which graphs the runner builds for a model, beyond the model
/// and the configuration: the CPU reference of a GPU run has to build that run's graphs, or the
/// precision report it emulates does not describe them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphShape {
    /// The backend's `Capabilities::combined_gu`: whether the runner fused gate and up (and,
    /// for a format with a native dense kernel, Q, K and V) into one weight.
    pub combined_gu: bool,
    /// Whether the runner fused qwen35's silu-gated RMSNorm into one `Op::GatedRmsNorm`
    /// (`Capabilities::gated_rmsnorm` and `kernels.gated_rmsnorm` both on) rather than emitting
    /// `Op::QkNorm` then `Op::GatedAct`.
    pub gated_rmsnorm: bool,
    /// The prefill chunk height; `None` leaves the backend's own.
    pub ubatch: Option<usize>,
}

/// Drive `prompt` and then `n_steps` forced tokens through `be`, capturing the logits at every
/// position, on the production paths: one ORDINARY batched prefill of `prompt[..len-1]` (chunked
/// at the engine's `device.ubatch`; the LM head is added over its rows through
/// `generate_dense_backend_bound`'s `prefill_logits`, nothing else changes), then one per-token
/// decode step per position from `len-1` on, each a warm call on the same session that feeds
/// exactly the one new token, so it reads KV written by the prefill and by every earlier decode
/// step. `next(step, row)` picks the token fed after each decode row: the reference's greedy
/// argmax, or the reference's recorded token when the backend under test is forced along it.
///
/// The decode step is the per-token path: where the backend replays, each step is a warm call that
/// builds, records and executes a fresh replay plan once, so the record-once-replay-many mechanism
/// (parameters advancing across replays of one recording) and the chained decode (several steps
/// per submit, the production greedy path) are NOT exercised; the static per-token path runs when
/// the configuration sets `kernels.vulkan.no_replay`. Forcing needs every step's logits, which the
/// chain does not read back; [`greedy_tail_vulkan`] is how those two are compared with this path.
///
/// A model whose prompt takes no batched prefill (MoE without the batched kernels, gemma-4 E2B)
/// returns no prefill rows; its prompt positions are not scored.
///
/// On a model with router-selected expert layers, every graph also reads back what each such
/// router selected ([`ForcedLogits::routing`], with the selection scores when `route_scores`),
/// and with `route` every such layer runs on that selection instead of its own, at every position
/// (`Op::MoeFfn::expert_ids`): the run is then forced along a reference's routing as well as its
/// tokens. The selection it reads back is its own either way.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forced_run(
    be: &dyn Backend,
    bind_weight: &BindWeight,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    n_steps: usize,
    head: PrefillHead,
    route: Option<&Routing>,
    route_scores: bool,
    mut next: impl FnMut(usize, &[f32]) -> u32,
) -> AResult<ForcedLogits> {
    let routed = !routing::router_selected_layers(cfg).is_empty();
    if route.is_some() && !routed {
        return Err(anyhow!(
            "a routing was supplied for a model with no router-selected expert layer"
        ));
    }
    let mut route_tap = routed.then_some(routing::RouteTap {
        forced: route,
        scores: route_scores,
        taken: Vec::new(),
    });
    if prompt.len() < 4 {
        return Err(anyhow!(
            "a forced run needs a prompt of at least 4 tokens for a batched prefill, got {}",
            prompt.len()
        ));
    }
    let want_ctx = forced_want_ctx(prompt.len(), n_steps);
    let mut state = None;
    let mut tap = runner::PrefillTap {
        rows: match head {
            PrefillHead::LastOfChunk => runner::TapRows::LastOfChunk,
            PrefillHead::From(p) => runner::TapRows::From(p),
            PrefillHead::All | PrefillHead::Off => runner::TapRows::All,
        },
        ..Default::default()
    };
    runner::generate_dense_backend_bound(
        None,
        be,
        bind_weight,
        g,
        cfg,
        ec,
        token_embd,
        ple,
        prompt,
        0,
        |_| {},
        &mut state,
        want_ctx,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        (head != PrefillHead::Off).then_some(&mut tap),
        route_tap.as_mut(),
    )?;
    let vocab = cfg.vocab;
    let prefill_rows = tap.positions.len();
    if tap.logits.len() != prefill_rows * vocab {
        return Err(anyhow!(
            "prefill logits are not one row of {vocab} per position"
        ));
    }
    // Every row the head ran must be a prompt position before the frontier, in order; an
    // every-row head must have covered all of them, and a tail head exactly its tail.
    let in_order = tap.positions.windows(2).all(|w| w[0] < w[1])
        && tap.positions.last().is_none_or(|&p| p + 2 == prompt.len());
    let covered = match head {
        PrefillHead::All => prefill_rows == 0 || prefill_rows == prompt.len() - 1,
        PrefillHead::From(p) => {
            prefill_rows == 0
                || (tap.positions.first() == Some(&p) && p + 1 + prefill_rows == prompt.len())
        }
        PrefillHead::LastOfChunk | PrefillHead::Off => true,
    };
    if !in_order || !covered {
        return Err(anyhow!(
            "the batched prefill returned rows at {:?} for a {}-token prompt",
            tap.positions,
            prompt.len()
        ));
    }
    let chunk_starts = tap.chunk_starts;
    let mut positions = tap.positions;
    let mut logits = tap.logits;
    let mut seq = prompt.to_vec();
    for step in 0..n_steps {
        let mut row = Vec::new();
        let (_, stats) = runner::generate_dense_backend_bound(
            None,
            be,
            bind_weight,
            g,
            cfg,
            ec,
            token_embd,
            ple,
            &seq,
            1,
            |_| {},
            &mut state,
            want_ctx,
            None,
            None,
            None,
            Some(&mut row),
            None,
            None,
            None,
            None,
            route_tap.as_mut(),
        )?;
        if row.len() != vocab {
            return Err(anyhow!(
                "decode step {step} returned {} logits, not {vocab}",
                row.len()
            ));
        }
        // A step that re-prefilled the sequence would score the prefill again, not the decode
        // path reading the session's KV.
        if (stats.n_cached, stats.n_prompt) != (seq.len() - 1, 1) {
            return Err(anyhow!(
                "decode step {step} reused {} of {} tokens and fed {}, not exactly the new one",
                stats.n_cached,
                seq.len(),
                stats.n_prompt
            ));
        }
        positions.push(seq.len() - 1);
        seq.push(next(step, &row));
        logits.extend_from_slice(&row);
    }
    // Every token but the last was fed: the last forced token is only a row's choice.
    let routing = match &route_tap {
        Some(t) => Some(routing::assemble_routing(
            routing::router_selected_layers(cfg),
            cfg.moe.as_ref().expect("a routed model has a MoeConfig"),
            &t.taken,
            seq.len() - 1,
            route_scores,
        )?),
        None => None,
    };
    Ok(ForcedLogits {
        positions,
        logits,
        vocab,
        prefill_rows,
        seq,
        kernels: Vec::new(),
        i8_dot: false,
        f16_coopmat: false,
        float_coopmat: false,
        quant_coopmat: false,
        coopmat_fresh_acc: false,
        device_arch: None,
        device_driver: None,
        routing,
        chunk_starts,
        precision: None,
        shape: GraphShape {
            combined_gu: be.capabilities().combined_gu,
            gated_rmsnorm: be.capabilities().gated_rmsnorm && ec.kernels.gated_rmsnorm,
            ubatch: Some(ubatch_rows(ec)),
        },
    })
}

/// [`forced_run`] on a fresh CPU backend (`reference` picks `kernels.cpu.reference`). With
/// `emulated`, the backend is an emulated reference ([`CpuBackend::reference_emulating`]) that
/// reports the GPU run's `combined_gu` and `gated_rmsnorm` and runs at its prefill chunk height
/// ([`GraphShape`]), so the runner builds that run's graphs. What holds it to them is the emulation
/// itself: a graph whose id or ops the GPU run's report does not hold is refused when it executes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forced_run_cpu(
    reference: bool,
    emulated: Option<(std::sync::Arc<infr_cpu::emulation::Emulation>, GraphShape)>,
    g: &Gguf,
    cfg: &Config,
    ec: &std::sync::Arc<EngineConfig>,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    n_steps: usize,
    head: PrefillHead,
    route: Option<&Routing>,
    next: impl FnMut(usize, &[f32]) -> u32,
) -> AResult<ForcedLogits> {
    let Some((emulation, shape)) = emulated else {
        let be = if reference {
            CpuBackend::reference_with(ec.clone())
        } else {
            CpuBackend::new_with(ec.clone())
        };
        let bind = cpu_upload_bind(&be);
        return forced_run(
            &be, &bind, g, cfg, ec, token_embd, ple, prompt, n_steps, head, route, true, next,
        );
    };
    let ec = match shape.ubatch {
        Some(rows) => {
            let mut pinned = (**ec).clone();
            pinned.device.ubatch = Some(rows);
            pinned.device.ubatch_specified = true;
            std::sync::Arc::new(pinned)
        }
        None => ec.clone(),
    };
    let be = CpuBackend::reference_emulating(
        ec.clone(),
        emulation,
        shape.combined_gu,
        shape.gated_rmsnorm,
    );
    let bind = cpu_upload_bind(&be);
    let run = forced_run(
        &be, &bind, g, cfg, &ec, token_embd, ple, prompt, n_steps, head, route, true, next,
    )
    .map_err(|e| relabel_refusal(e, be.emulation_refusal()))?;
    // Not a refusal: the emulated run executed other forwards than the GPU run it emulates, so
    // its per-forward roundings may belong to other forwards.
    be.emulated_forwards_check().map_err(|m| anyhow!(m))?;
    Ok(run)
}

/// `e`, a failed emulated run, as an [`EmulationRefused`] when it is the refusal the backend
/// recorded (`refusal`): the runner turns a backend error into its text, so the run's error is
/// that refusal when its text holds it whole. Any other error stays as it is, even with a
/// refusal on record: a refusal followed by another failure is the other failure.
pub(crate) fn relabel_refusal(e: anyhow::Error, refusal: Option<String>) -> anyhow::Error {
    match refusal {
        Some(why) if format!("{e:#}").contains(&why) => anyhow::Error::new(EmulationRefused(why)),
        _ => e,
    }
}

/// An emulated run ([`crate::SeamModel::forced_logits_emulated`]) that stopped because its table
/// cannot reproduce the GPU run it was made from: a graph, op or part the report did not file, or
/// a rounding no arm of the CPU backend emulates. It is the one error of such a run that says the
/// emulation, not the run, is what failed.
#[derive(Debug)]
pub struct EmulationRefused(pub String);

impl std::fmt::Display for EmulationRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for EmulationRefused {}

/// [`forced_run`] on a fresh Vulkan backend for `ec`'s device.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forced_run_vulkan(
    g: &Gguf,
    cfg: &Config,
    ec: &std::sync::Arc<EngineConfig>,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    n_steps: usize,
    head: PrefillHead,
    route: Option<&Routing>,
    next: impl FnMut(usize, &[f32]) -> u32,
) -> AResult<ForcedLogits> {
    let vk = infr_vulkan::VulkanBackend::new_with(ec.clone())
        .map_err(|e| anyhow!("vulkan init: {e}"))?;
    vk.record_precision();
    let _scope = enter_model_scope(&vk, cfg);
    let bind = vulkan_upload_bind(&vk, g, cfg);
    // `moe_topk` writes a selection, not the scores it ranked by (`Op::MoeRoute::dst_scores`).
    let mut out = forced_run(
        &vk, &bind, g, cfg, ec, token_embd, ple, prompt, n_steps, head, route, false, next,
    )?;
    out.kernels = vk.built_kernel_names();
    out.i8_dot = vk.capabilities().i8_dot;
    out.f16_coopmat = vk.capabilities().f16_coopmat();
    let tuned_flag = |key: &str| -> AResult<bool> {
        vk.tuning_report()
            .params
            .iter()
            .find(|p| p.key == key)
            .ok_or_else(|| anyhow!("the tuning report lists no {key}"))
            .and_then(|p| infr_vulkan::tuning::parse_bool(&p.value).map_err(|e| anyhow!(e)))
    };
    out.float_coopmat = tuned_flag("gemm.float_coopmat")?;
    out.quant_coopmat = tuned_flag("gemm.quant_coopmat")?;
    out.coopmat_fresh_acc = tuned_flag("gemm.coopmat_fresh_acc")?;
    out.device_arch = Some(vk.tuning_report().device.arch);
    out.device_driver = vk.tuning_report().device.driver.clone();
    out.precision = Some(vk.precision());
    Ok(out)
}

/// The KV context a forced run of a `prompt_len`-token prompt and `n_steps` forced steps asks its
/// session for (`SeamModel::forced_logits`); a device short of room grants less
/// (`SeamModel::forced_ctx_vulkan` reads what it grants).
pub fn forced_want_ctx(prompt_len: usize, n_steps: usize) -> usize {
    prompt_len + n_steps + 2
}

/// The KV context a [`forced_run_vulkan`] asking for `want_ctx` gets on this machine's Vulkan
/// device: the same backend, weight upload and session sizing, on a one-token prompt (`first`)
/// with nothing generated, which sizes the session and runs no forward. The session is sized
/// against the room the uploaded weights leave (`reclamp_ctx_to_live_room`) before the prompt is
/// read, so this is the context the real run would get, learned for the cost of a model load: a
/// caller sees that a run would not fit before it spends anything on that run's reference.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forced_ctx_vulkan(
    g: &Gguf,
    cfg: &Config,
    ec: &std::sync::Arc<EngineConfig>,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    first: u32,
    want_ctx: usize,
) -> AResult<usize> {
    let vk = infr_vulkan::VulkanBackend::new_with(ec.clone())
        .map_err(|e| anyhow!("vulkan init: {e}"))?;
    let _scope = enter_model_scope(&vk, cfg);
    let bind = vulkan_upload_bind(&vk, g, cfg);
    let mut state = None;
    runner::generate_dense_backend_bound(
        None,
        &vk,
        &bind,
        g,
        cfg,
        ec,
        token_embd,
        ple,
        &[first],
        0,
        |_| {},
        &mut state,
        want_ctx,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )?;
    state
        .map(|s| s.max_ctx())
        .ok_or_else(|| anyhow!("the probe left no session to read its context from"))
}

/// What a production greedy generation on Vulkan produced, and what it left in its session
/// ([`crate::SeamModel::greedy_tail_vulkan`]).
#[derive(Clone, Debug)]
pub struct GreedyTail {
    /// The tokens the generation sampled, in order.
    pub ids: Vec<u32>,
    /// How many of them came back from chained submits ([`GenStats::n_chained`]).
    pub chained: usize,
    /// The longest chain the generation's backend allowed ([`GenStats::decode_chain_allowed`]):
    /// what decides whether this generation could chain, which a fresh backend for the same
    /// device cannot say, since the bound tightens as the backend measures its forwards.
    pub chain_allowed: Option<usize>,
    /// The generation's backend's submit splitter cap after the generation (`0`: forwards are not
    /// split; a backend seeded to split prefill only can report a cap here and still not split
    /// decode), reported beside a chain that backend bounded.
    pub submit_cap: usize,
    /// The record-once decode recordings the generation made: one where the whole decode replayed
    /// a single recording, none where the backend does not replay the model.
    pub recordings: u64,
    /// The generation ended itself on an end token ([`GenStats::natural_stop`]), which is then
    /// the last of `ids`; otherwise it ran the length it was asked for.
    pub natural_stop: bool,
    /// The logits after `prompt ++ ids`: one more per-token step on the same session, which feeds
    /// the last sampled token and attends over every KV row the generation wrote; unless
    /// [`Self::resumed_at_boundary`].
    pub row: Vec<f32>,
    /// The step after the generation resumed from the prefill-boundary snapshot of the recurrent
    /// state and fed the generation again, so [`Self::row`] does not read what the generation
    /// left. Only a recurrent model's chained generation that ended on an end token does this: a
    /// chain runs every one of its steps on the device, past such a stop, and the session then
    /// declines the state the chain left for the snapshot the decode loop took at its start.
    pub resumed_at_boundary: bool,
    /// Which data type each phase of the generation and the step after it computed in:
    /// `docs/testing/gpu-tolerance.md`, "The precision report".
    pub precision: infr_core::precision::PrecisionReport,
}

/// Whether the step after a generation (`step`, after `gen` over a prompt of `prompt_len` and
/// `seq_len` tokens with what it sampled) resumed from the prefill-boundary snapshot, every prompt
/// token but the last, as it must after a recurrent model's chained generation that ended on an
/// end token ([`GreedyTail::resumed_at_boundary`]). Without a chain the decode never runs past
/// its stop, so the same resume there is a fault, not this.
fn resumed_at_boundary(
    recurrent: bool,
    gen: &crate::GenStats,
    step: &crate::GenStats,
    prompt_len: usize,
    seq_len: usize,
) -> bool {
    let boundary = prompt_len.saturating_sub(1);
    recurrent
        && gen.natural_stop
        && gen.n_chained > 0
        && (step.n_cached, step.n_prompt) == (boundary, seq_len - boundary)
}

/// Generate `n` greedy tokens after `prompt` on a fresh Vulkan backend for `ec`'s device through
/// [`generate_dense_vulkan_session`], the function [`generate_dense_vulkan`] is (the production
/// placement, prefill and decode: chained where `spec.decode_chain` and the device allow, else
/// one replay of a single recording per token, else the static per-token path), then run one more
/// per-token step on the same session and return its logits. That row is how a caller sees what
/// the generation left in the KV cache, which the chain itself never reads back.
///
/// One thing differs from [`generate_dense_vulkan`]: the session is opened with room for that
/// extra step, a context one row longer than the one-shot call asks for.
pub(crate) fn greedy_tail_vulkan(
    g: &Gguf,
    cfg: &Config,
    ec: &std::sync::Arc<EngineConfig>,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    n: usize,
) -> AResult<GreedyTail> {
    let vk = infr_vulkan::VulkanBackend::new_with(ec.clone())
        .map_err(|e| anyhow!("vulkan init: {e}"))?;
    vk.record_precision();
    // One scope over the generation and the step after it, which reuses its session.
    let _scope = enter_model_scope(&vk, cfg);
    let want_ctx = prompt.len() + n + 2;
    let mut state = None;
    let (ids, stats) = generate_dense_vulkan_session(
        &vk,
        g,
        cfg,
        ec,
        token_embd,
        ple,
        prompt,
        n,
        |_| {},
        &mut state,
        want_ctx,
        None,
        None,
    )?;
    let recordings = vk.decode_recordings();
    let submit_cap = vk.submit_cap_now();
    let seq: Vec<u32> = prompt.iter().chain(&ids).copied().collect();
    let mut row = Vec::new();
    let (_, tail) = runner::generate_dense_backend(
        &vk,
        &*warm_binder(),
        g,
        cfg,
        ec,
        token_embd,
        ple,
        &seq,
        1,
        |_| {},
        &mut state,
        want_ctx,
        None,
        None,
        None,
        Some(&mut row),
        None,
        None,
        None,
    )?;
    // A step that re-prefilled would score a prefill, not the KV the generation wrote. The one
    // re-prefill allowed is `resumed_at_boundary`'s.
    let resumed_at_boundary = resumed_at_boundary(
        cfg.has_recurrent_state(),
        &stats,
        &tail,
        prompt.len(),
        seq.len(),
    );
    if !resumed_at_boundary && (tail.n_cached, tail.n_prompt) != (seq.len() - 1, 1) {
        return Err(anyhow!(
            "the step after the generation reused {} of {} tokens and fed {}, not exactly the last \
             sampled one",
            tail.n_cached,
            seq.len(),
            tail.n_prompt
        ));
    }
    if row.len() != cfg.vocab {
        return Err(anyhow!(
            "the step after the generation returned {} logits, not {}",
            row.len(),
            cfg.vocab
        ));
    }
    Ok(GreedyTail {
        ids,
        chained: stats.n_chained,
        chain_allowed: stats.decode_chain_allowed,
        submit_cap,
        recordings,
        natural_stop: stats.natural_stop,
        row,
        resumed_at_boundary,
        precision: vk.precision(),
    })
}

/// Backend-generic dense decode runner. Builds the agnostic decode [`Graph`] per token and runs it
/// on `be` (CPU reference or Vulkan). `bind_weight` turns each native-dtype GGUF tensor into a
/// backend buffer: the CPU maps it zero-copy from the mmap; the GPU pads + uploads it to VRAM. This
/// is the single forward both backends share — running it on Vulkan and diffing the CPU oracle is
/// the end-to-end dense parity check.
/// Weight bytes handed to a binder: a zero-copy mmap slice (the normal case), or an owned
/// concatenation (the combined gate+up upload — only produced when `Capabilities::combined_gu`).
pub(crate) enum WBytes {
    Mmap(TensorBytes),
    Owned(Vec<u8>),
    /// Several mapped tensors to be laid down back to back — the fused qkv / gate+up groups.
    ///
    /// Kept as its COMPONENTS rather than a concatenated buffer, because a binder that pages or
    /// streams the group never wants the bytes at all: it registers the components' file ranges and
    /// has them read straight into a slot later. Materializing first meant building a multi-MB
    /// concat per fused group at load and immediately dropping it (and touching every one of those
    /// pages, which for a model that does not fit memory is the cost this whole tier exists to
    /// avoid).
    Concat(Vec<TensorBytes>),
}

impl WBytes {
    /// Byte length, without materializing anything.
    pub(crate) fn len(&self) -> usize {
        match self {
            WBytes::Mmap(tb) => tb.len(),
            WBytes::Owned(v) => v.len(),
            WBytes::Concat(parts) => parts.iter().map(|p| p.len()).sum(),
        }
    }

    /// The components' `(offset, len)` ranges in the model file, in layout order — what a binder
    /// that reads weights itself registers instead of taking the bytes.
    ///
    /// `None` for `Owned` bytes: those exist only because the loader REWROTE them (the qwen2 q/k
    /// row permute, the BitNet dequant), so they correspond to nothing on disk and re-reading the
    /// file would produce the pre-rewrite bytes. `None` too when any component is a tensor
    /// `infr-gguf` built at load (a Hugging Face directory's converter transform), for the same
    /// reason.
    pub(crate) fn file_ranges(&self) -> Option<Vec<(u64, usize)>> {
        match self {
            WBytes::Mmap(tb) => Some(vec![tb.file_range()?]),
            WBytes::Concat(parts) => parts.iter().map(|p| p.file_range()).collect(),
            WBytes::Owned(_) => None,
        }
    }

    /// The bytes themselves. Borrowed for a single mapped tensor or an owned buffer; a `Concat` is
    /// joined HERE, so the cost lands on the binders that genuinely need the bytes and on no one
    /// else.
    pub(crate) fn materialize(&self) -> std::borrow::Cow<'_, [u8]> {
        match self {
            WBytes::Mmap(tb) => std::borrow::Cow::Borrowed(tb),
            WBytes::Owned(v) => std::borrow::Cow::Borrowed(v),
            WBytes::Concat(parts) => {
                let mut out = Vec::with_capacity(self.len());
                for p in parts {
                    out.extend_from_slice(p);
                }
                std::borrow::Cow::Owned(out)
            }
        }
    }
}

/// Turns a native-dtype GGUF tensor into a backend buffer + the EFFECTIVE dtype it now holds (the
/// GPU binder may convert float weights to f16), so the graph declares the handle to match. The
/// tensor NAME lets a binder place specific tensors differently (the Vulkan binder puts
/// auto-fit-offloaded MoE expert banks in host-visible memory instead of VRAM).
pub(crate) type BindWeight<'a> =
    dyn Fn(&str, WBytes, DType, usize) -> AResult<(Box<dyn Buffer>, DType)> + 'a;

/// Persistent per-session seam state: the uploaded weights, the KV cache (sized to `max_ctx`
/// once), the per-step IO buffers, and the token ids currently MATERIALIZED in the cache. A caller
/// holding one across `generate_dense_backend` calls gets ChatSession-style KV reuse — each turn
/// prefills only the token suffix that differs from `cached` (the common-prefix diff), so a
/// growing conversation stops re-prefilling its whole history. Pass a fresh `None` for the old
/// one-shot behavior.
/// Byte size of `elems` KV-cache elements stored as `dt`. Q8_0 = 34 bytes / 32-elem block
/// (a 2-byte f16 scale + 32 int8), F16 = 2 bytes, else raw f32. K and V pick their dtype
/// independently, so this is called per-side. Q8_0 is rounded up to a u32 multiple so the Vulkan
/// backend can bind the buffer as a `uint` array (its planar Q8 layout reads codes/scales as words).
/// A quantized KV cache dtype that forces per-execute static decode on the GPU (record-once replay
/// is disabled for it). Must match the adapter's `decode_eligible` rejection — with one pair-wise
/// exception the caller handles: COUPLED Q8_0 (K==V==Q8) replays (store_q8_dyn + the planar-Q8 dyn
/// attention read), so `runner`'s gate checks the pair before consulting this per-side predicate.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn kv_forces_static(dt: DType) -> bool {
    matches!(
        dt,
        DType::Q8_0
            | DType::Q4_0
            | DType::Q4_1
            | DType::Q5_0
            | DType::Q5_1
            | DType::Iq4Nl
            | DType::Turbo2
            | DType::Turbo3
            | DType::Turbo4
            // Dense f32/bf16 caches also un-fuse the K write on the GPU → force static decode.
            | DType::F32
            | DType::Bf16
    )
}

/// Exact KV buffer size for a format — pure format arithmetic, so it lives in the shared seam
/// ([`infr_core::budget::kv_fmt_bytes`], which owns the doc and the pinning tests) next to the
/// per-element rate the placement estimates use. Re-exported under the old crate-private name
/// because every call site here is a `Backend::alloc` argument.
pub(crate) use infr_core::budget::kv_fmt_bytes;

/// gemma4 E2B: gather + dequant this chunk's per-layer TOKEN embedding rows on the host — the ONLY
/// part llama.cpp keeps host-side ("very little benefit to offloading the input layer"); the
/// model_proj GEMV + RMSNorm + combine now run as GPU graph ops (see the E2B prologue in `build`).
/// Returns `pl_tok_scaled[r][l*npl+j] = per_layer_tok_embd[tok_r][l*npl+j] * √npl`, `[rows,
/// n_layer*npl]` row-major — uploaded to `ipl_buf` and bound to the graph Input `pl_tok_in`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn e2b_ipl_rows(g: &Gguf, ple: &PerLayerEmbd, tokens: &[u32]) -> AResult<Vec<f32>> {
    use rayon::prelude::*;
    let (npl, nl) = (ple.npl, ple.n_layer);
    let sqrt_npl = (npl as f32).sqrt();
    let te_bytes = g
        .tensor_bytes("per_layer_token_embd.weight")
        .map_err(|e| anyhow!("{e}"))?;
    let mut out = vec![0f32; tokens.len() * nl * npl];
    out.par_chunks_mut(nl * npl)
        .zip(tokens.par_iter())
        .try_for_each(|(dst, &tok)| -> AResult<()> {
            let tok = tok as usize;
            let r0 = tok * ple.tok_embd_row_bytes;
            let row = te_bytes
                .get(r0..r0 + ple.tok_embd_row_bytes)
                .ok_or_else(|| anyhow!("token {tok} is past per_layer_token_embd.weight's rows"))?;
            let pl_tok = dequant_block(ple.tok_embd_dtype, row).map_err(|e| anyhow!("{e}"))?;
            for (d, s) in dst.iter_mut().zip(pl_tok.iter()) {
                *d = s * sqrt_npl;
            }
            Ok(())
        })?;
    Ok(out)
}

#[cfg(test)]
mod e2b_ipl_rows_tests {
    use super::{e2b_ipl_rows, Gguf, PerLayerEmbd};

    /// The host gather reads each id's row, scaled by √npl, and an id past the table's last row
    /// is an error, not a panic.
    #[test]
    fn an_id_past_the_table_is_an_error() {
        let (npl, n_layer, rows) = (4, 2, 8);
        let tmp = crate::util::per_layer_table_gguf(npl * n_layer, rows);
        let g = Gguf::open(tmp.path()).expect("open GGUF fixture");
        let ple = PerLayerEmbd {
            npl,
            n_layer,
            tok_embd_dtype: infr_core::DType::F32,
            tok_embd_row_bytes: npl * n_layer * 4,
        };
        let out = e2b_ipl_rows(&g, &ple, &[0, rows as u32 - 1]).expect("ids in range");
        let scale = (npl as f32).sqrt();
        assert!(out[..npl * n_layer].iter().all(|&v| v == 0.0));
        assert!(out[npl * n_layer..]
            .iter()
            .all(|&v| v == (rows - 1) as f32 * scale));
        let e = e2b_ipl_rows(&g, &ple, &[1, rows as u32]).unwrap_err();
        assert!(e.to_string().contains("past"), "{e}");
    }
}

/// Longest shared prefix of the cached tokens and the new prompt (the KV rows that stay valid).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

#[cfg(test)]
mod bda_cap_tests {
    use super::{
        check_bda_dense_chunk_cap, check_bda_element_cap, chunk_covered_dense_tensor,
        dense_shape_dims, expert_parallel_guard, tp_bias_guard, tp_weight_role, Config, DType,
        BDA_ELEMENT_UNIT_MAX,
    };

    #[test]
    fn dsv4_3d_attn_output_a_is_checked_as_dense_weight() {
        let cfg = Config {
            deepseek4: true,
            ..Default::default()
        };
        // 3-D GGUF layout `[rows, o_lora_rank, o_group_count]` -> `(in_f = 256, out_f = 128 * 8 = 1024)`.
        let dims = dense_shape_dims(
            &cfg,
            "blk.0.attn_output_a.weight",
            DType::Q4K,
            &[256, 128, 8],
            256 * 128 * 8,
        );
        assert_eq!(dims, Some((256, 1024)));

        let (in_f, out_f) = dims.unwrap();
        // Minimum element cap for in_f = 256 is 64 * 256 + 1 = 16385.
        let mut vk = infr_core::config::VulkanCfg {
            bda_chunk_elems: Some(16384),
            ..Default::default()
        };
        let err =
            check_bda_dense_chunk_cap("blk.0.attn_output_a.weight", DType::Q4K, in_f, out_f, &vk)
                .expect_err("too-small cap on 3-D DSV4 attn_output_a must be refused");
        let text = err.to_string();
        assert!(text.contains("blk.0.attn_output_a.weight"), "{text}");
        assert!(text.contains("kernels.vulkan.bda_chunk_elems"), "{text}");
        assert!(text.contains("16385"), "{text}");

        vk.bda_chunk_elems = Some(16385);
        check_bda_dense_chunk_cap("blk.0.attn_output_a.weight", DType::Q4K, in_f, out_f, &vk)
            .expect("exact minimum cap on 3-D DSV4 attn_output_a must pass");

        // Non-DSV4 3-D tensors (e.g. MoE expert banks) remain excluded from dense chunk checks.
        assert_eq!(
            dense_shape_dims(
                &cfg,
                "blk.0.ffn_up_exps.weight",
                DType::Q4K,
                &[256, 128, 8],
                256 * 128 * 8,
            ),
            None
        );
    }

    #[test]
    fn dense_chunk_cap_refuses_too_small_caps_at_load_and_accepts_valid() {
        // Covers BOTH lm_head/embed AND ordinary per-layer dense weights (a lowered cap reaches
        // every dense weight).
        let mut vk = infr_core::config::VulkanCfg::default();
        for name in [
            "output.weight",
            "token_embd.weight",
            "blk.0.attn_q.weight",
            "blk.0.ffn_down.weight",
        ] {
            // Default caps accept normal dense weights.
            check_bda_dense_chunk_cap(name, DType::Q4K, 1024, 4096, &vk)
                .expect("default caps must pass");
        }

        // Element cap below 64 * in_f + 1 (= 65537) is refused with an error naming the config key
        // and the minimum required value.
        vk.bda_chunk_elems = Some(65536);
        for name in ["output.weight", "blk.0.ffn_down.weight"] {
            let err = check_bda_dense_chunk_cap(name, DType::Q4K, 1024, 4096, &vk)
                .expect_err("cap below 64-row element minimum must be refused");
            let text = err.to_string();
            assert!(text.contains(name), "{text}");
            assert!(text.contains("kernels.vulkan.bda_chunk_elems"), "{text}");
            assert!(text.contains("65537"), "{text}");
        }
        vk.bda_chunk_elems = Some(65537);
        for name in ["output.weight", "blk.0.ffn_down.weight"] {
            check_bda_dense_chunk_cap(name, DType::Q4K, 1024, 4096, &vk)
                .expect("exact minimum element cap must pass");
        }

        // Byte cap below 64 * row_bytes + 1 (Q4K in_f=1024 -> row_bytes=576 -> min=36865) is
        // refused with an error naming `kernels.vulkan.bda_chunk_bytes` and `36865`.
        vk.bda_chunk_elems = None;
        vk.bda_chunk_bytes = Some(36864);
        let err = check_bda_dense_chunk_cap("blk.0.attn_q.weight", DType::Q4K, 1024, 4096, &vk)
            .expect_err("cap below 64-row byte minimum must be refused");
        let text = err.to_string();
        assert!(text.contains("blk.0.attn_q.weight"), "{text}");
        assert!(text.contains("kernels.vulkan.bda_chunk_bytes"), "{text}");
        assert!(text.contains("36865"), "{text}");

        vk.bda_chunk_bytes = Some(36865);
        check_bda_dense_chunk_cap("blk.0.attn_q.weight", DType::Q4K, 1024, 4096, &vk)
            .expect("exact minimum byte cap must pass");

        // Native EXL3 trellis weights are not row-block GEMVs and are exempted.
        vk.bda_chunk_bytes = Some(2);
        check_bda_dense_chunk_cap("blk.0.attn_q.weight", DType::Exl3, 1024, 4096, &vk)
            .expect("native EXL3 trellis must pass");
    }

    #[test]
    fn chunk_covered_names_are_exactly_lm_head_and_embed() {
        // Only the output projection / embedding tables (chunk-covered, issue #77) may exceed the
        // element cap — the binder skips check_bda_element_cap for exactly these.
        for n in [
            "output.weight",
            "token_embd.weight",
            "per_layer_token_embd.weight",
        ] {
            assert!(chunk_covered_dense_tensor(n), "{n} must be chunk-covered");
        }
        // A per-layer projection / norm / bias is NOT — it keeps the loud whole-tensor element cap
        // (and never breaches anyway: its element count is orders of magnitude under 2^32).
        for n in [
            "blk.0.attn_q.weight",
            "blk.10.ffn_down.weight",
            "output_norm.weight",
            "blk.0.ffn_gate_exps.weight",
        ] {
            assert!(!chunk_covered_dense_tensor(n), "{n} must stay capped");
        }
    }

    #[test]
    fn element_cap_accepts_realistic_and_boundary_below() {
        // A big-but-real per-expert slice (2112 * 5120 ≈ 10.8M elems) and the last legal count
        // both pass — model reality stays well under the cap.
        check_bda_element_cap(
            "blk.0.ffn_gate_exps.weight",
            "per-expert slice",
            2112 * 5120,
        )
        .expect("realistic expert slice must pass");
        check_bda_element_cap("t", "tensor", BDA_ELEMENT_UNIT_MAX - 1)
            .expect("2^32 - 1 elements is the last legal count");
    }

    #[test]
    fn element_cap_rejects_at_and_above_2p32() {
        // At the cap and above it fail LOUDLY (u32 index would wrap) rather than corrupt output.
        assert!(check_bda_element_cap("t", "tensor", BDA_ELEMENT_UNIT_MAX).is_err());
        assert!(check_bda_element_cap("t", "per-expert slice", BDA_ELEMENT_UNIT_MAX + 7).is_err());
    }

    #[test]
    fn element_cap_resident_expert_bank_uses_per_slice() {
        // A RESIDENT stacked expert bank whose WHOLE-bank element count clears 2^32 but whose
        // per-expert slice stays legal: the binder's `moe_role_of(name)` branch checks the
        // per-expert slice (arena kernels index `arena + expert * stride`), NOT the whole bank —
        // the same relaxation the paged path already made. This is the invariant that branch relies
        // on, and the flag-off resident id kernels that once forced the conservative whole-bank
        // count are gone (weights are u64 BDA-addressed only).
        let n_expert = 512usize;
        let slice = 9_000_000usize; // < 2^32
        let whole = n_expert * slice; // 4.608e9 > 2^32
        assert!(whole > BDA_ELEMENT_UNIT_MAX && slice < BDA_ELEMENT_UNIT_MAX);
        // The old WHOLE-bank cap would (wrongly) reject this legal resident bank...
        assert!(check_bda_element_cap("blk.0.ffn_up_exps.weight", "tensor", whole).is_err());
        // ...but the per-expert-slice cap the resident-bank path now applies accepts it.
        check_bda_element_cap(
            "blk.0.ffn_up_exps.weight",
            "per-expert slice",
            whole / n_expert,
        )
        .expect("resident expert bank per-slice must pass");
    }

    /// Tensor parallelism shards projection MATRICES only. qwen2's q/k/v biases share their
    /// projection's name but are 1-D, so classifying them as column-parallel sent them to the
    /// row slicer and failed with a slice-geometry error; they are replicated, and a model that
    /// has them is refused up front by name.
    #[test]
    fn tp_shards_projection_weights_and_refuses_qkv_biases() {
        let cfg = Config {
            n_layer: 1,
            n_head: 2,
            head_dim: 4,
            n_embd: 8,
            n_ff: 16,
            qkv_bias: true,
            ..Default::default()
        };
        assert!(matches!(
            tp_weight_role("blk.0.attn_q.weight", &cfg),
            Some((infr_vulkan::TpRole::Column, 8))
        ));
        assert!(matches!(
            tp_weight_role("blk.0.attn_output.weight", &cfg),
            Some((infr_vulkan::TpRole::Row, 8))
        ));
        for bias in [
            "blk.0.attn_q.bias",
            "blk.0.attn_k.bias",
            "blk.0.attn_v.bias",
        ] {
            assert!(
                tp_weight_role(bias, &cfg).is_none(),
                "{bias} must be replicated"
            );
        }
        let err = tp_bias_guard(&cfg).expect_err("q/k/v biases must be refused under TP");
        assert!(
            err.to_string().starts_with(
                "INFR_TENSOR_PARALLEL does not support attention q/k/v projection biases"
            ),
            "{err}"
        );
        tp_bias_guard(&Config {
            qkv_bias: false,
            ..cfg
        })
        .expect("a bias-free model is not refused");
    }

    /// gemma4 MoE's dense branch is computed before the MoE op and summed after it, across the cut
    /// expert parallelism makes there, and its per-expert down scale is indexed by the band-local
    /// expert id: both wrong under EP, so it is refused by name before any device is opened.
    #[test]
    fn expert_parallel_refuses_the_dual_moe_ffn() {
        let moe = crate::MoeConfig {
            n_expert: 4,
            n_used: 1,
            n_ff_exp: 16,
            scale: 1.0,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
        };
        let qwen3moe = Config {
            n_layer: 1,
            moe: Some(moe),
            ..Default::default()
        };
        expert_parallel_guard(&qwen3moe).expect("routed-only MoE is EP's own case");
        let gemma4_moe = Config {
            gemma4_moe: true,
            ..qwen3moe
        };
        let err = expert_parallel_guard(&gemma4_moe).expect_err("gemma4 MoE must be refused");
        assert!(
            err.to_string()
                .starts_with("INFR_EXPERT_PARALLEL does not support gemma4 MoE"),
            "{err}"
        );
    }

    #[test]
    fn tp_pipeline_cap_exempts_chunk_covered_enforces_others() {
        // The TP and pipeline binders now gate the whole-tensor cap on `!chunk_covered_dense_tensor`
        // (mirroring EP/resident) — model that exact decision: a >= 2^32-element lm_head / embedding
        // table is EXEMPT (dispatch-chunked reads), a normal huge non-chunk-covered tensor is caught.
        let over_cap = BDA_ELEMENT_UNIT_MAX + 1;
        for chunked in [
            "output.weight",
            "token_embd.weight",
            "per_layer_token_embd.weight",
        ] {
            assert!(chunk_covered_dense_tensor(chunked));
            // The binder's gate: `if !chunk_covered_dense_tensor(name) { check_bda_element_cap(..) }`
            // — chunk-covered means the cap is SKIPPED, so an over-cap table binds fine.
            if !chunk_covered_dense_tensor(chunked) {
                check_bda_element_cap(chunked, "tensor", over_cap).expect("unreachable");
            }
        }
        // A normal (non-chunk-covered) tensor over the cap is still rejected loudly under both.
        assert!(!chunk_covered_dense_tensor("blk.0.attn_q.weight"));
        assert!(check_bda_element_cap("blk.0.attn_q.weight", "tensor", over_cap).is_err());
    }
}

#[cfg(test)]
mod seam_helper_tests {
    use super::{
        cpu_repack_reserve, Config, DType, EngineConfig, Gguf, KvRowAlign, PagedMoeLayer,
        PlacementPins, PlacementScope,
    };
    use infr_core::backend::Backend;

    // NB: `parse_device_spec`'s own cases moved to `infr_core::config::tests` with the function
    // (this crate's duplicate of that grammar was deleted).

    /// `device.ubatch` is TWO readers, and an unusable value must split them (see the
    /// `ubatch_specified` decision recorded on [`super::ubatch_rows`]): `-u 0` / a typo yields no
    /// chunk height yet still counts as "the user pinned one", which is what disables the dense
    /// placement sweeps. Collapsing them onto `Option::is_some` would silently re-enable the sweep.
    #[test]
    fn ubatch_value_and_presence_are_separate_readers() {
        // Own scope: the fallback pins are process-global, and this test asserts the UNPINNED
        // default. (That this is even possible per-scope is the point of `PlacementPins`.)
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let unset = EngineConfig::default();
        assert!(!super::user_pinned_ubatch(&unset));
        assert_eq!(
            super::ubatch_rows(&unset),
            1024,
            "no pin, no iGPU: the 1024 default"
        );

        let pinned = EngineConfig {
            device: infr_core::config::DeviceCfg {
                ubatch: Some(512),
                ubatch_specified: true,
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(super::user_pinned_ubatch(&pinned));
        assert_eq!(super::ubatch_rows(&pinned), 512);

        // `-u 0` / `INFR_UBATCH=abc`: specified, but no usable height.
        let adaptive = EngineConfig {
            device: infr_core::config::DeviceCfg {
                ubatch: Some(0),
                ubatch_specified: true,
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(
            super::user_pinned_ubatch(&adaptive),
            "an unusable value is still a pin — the sweep must stay off"
        );
        assert_eq!(
            super::ubatch_rows(&adaptive),
            1024,
            "…and the height falls back"
        );
    }

    /// An MoE model whose expert widths the batched expert GEMMs cannot cover runs its prefill on
    /// the small-m expert path, so its chunk is capped at
    /// [`infr_core::tensor::MOE_SMALL_M_CHUNK_CAP`]: the default, a placement pin and an explicit
    /// `INFR_UBATCH` alike, and through every candidate height the fit sweeps price. An aligned
    /// model, fused or split, keeps the default on a backend with the packed int8 dot, and is
    /// capped on one without it, which takes the small-m path for every chunk.
    #[test]
    fn a_width_failing_moe_model_gets_the_capped_chunk() {
        use infr_core::tensor::{MOE_EXPERT_GEMM_TILE_N, MOE_SMALL_M_CHUNK_CAP};
        let moe = |n_ff_exp| crate::MoeConfig {
            n_expert: 16,
            n_used: 2,
            n_ff_exp,
            scale: 1.0,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
        };
        let tile = MOE_EXPERT_GEMM_TILE_N;
        let model = |n_embd, n_ff_exp, fused| Config {
            n_layer: 1,
            n_embd,
            moe: Some(moe(n_ff_exp)),
            gemma4_moe: fused,
            ..Default::default()
        };
        let aligned = [
            model(tile, tile, false),
            model(2 * tile, 3 * tile, false),
            // Fused gate|up is one GEMM of twice `n_ff_exp`: half a tile each fills it.
            model(tile, tile / 2, true),
        ];
        let failing = [
            model(tile, tile / 2, false),
            model(tile, 3 * tile / 2, false),
            model(3 * tile / 2, tile, false),
            model(3 * tile / 2, tile / 2, true),
        ];
        let dense = Config {
            n_layer: 1,
            n_embd: tile / 2,
            ..Default::default()
        };
        let unset = EngineConfig::default();
        let explicit = EngineConfig {
            device: infr_core::config::DeviceCfg {
                ubatch: Some(512),
                ubatch_specified: true,
                ..Default::default()
            },
            ..Default::default()
        };
        // A backend with the packed int8 dot, so only the widths decide; the class is the default's.
        let dot = infr_core::backend::Capabilities {
            i8_dot: true,
            ..Default::default()
        };
        let default_rows = {
            let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
            super::ubatch_rows(&unset)
        };
        assert!(
            default_rows > MOE_SMALL_M_CHUNK_CAP,
            "the default chunk is already under the cap, so this checks nothing"
        );
        for cfg in aligned.iter().chain([&dense]) {
            assert_eq!(
                super::moe_small_m_chunk_cap(cfg, true),
                None,
                "{:?}",
                cfg.moe
            );
            let pins = PlacementPins::for_model(&dot, cfg, true);
            let _scope = PlacementScope::enter(std::sync::Arc::new(pins));
            assert_eq!(super::ubatch_rows(&unset), default_rows, "{:?}", cfg.moe);
            assert_eq!(super::ubatch_rows(&explicit), 512, "{:?}", cfg.moe);
        }
        for cfg in &failing {
            assert_eq!(
                super::moe_small_m_chunk_cap(cfg, true),
                Some(MOE_SMALL_M_CHUNK_CAP),
                "{:?}",
                cfg.moe
            );
            let pins = PlacementPins::for_model(&dot, cfg, true);
            let _scope = PlacementScope::enter(std::sync::Arc::new(pins));
            assert_eq!(super::ubatch_rows(&unset), MOE_SMALL_M_CHUNK_CAP);
            assert_eq!(super::ubatch_rows(&explicit), MOE_SMALL_M_CHUNK_CAP);
            super::pin_ubatch(256);
            assert_eq!(super::ubatch_rows(&unset), MOE_SMALL_M_CHUNK_CAP);
            assert!(
                super::ubatch_candidates(&unset)
                    .iter()
                    .all(|&c| c <= MOE_SMALL_M_CHUNK_CAP),
                "a fit sweep would price a chunk past the cap"
            );
        }
        // Without the packed int8 dot the batched expert GEMMs are out whatever the widths, so an
        // aligned MoE model is capped too; a dense model is not.
        let no_dot = infr_core::backend::Capabilities::default();
        assert!(!no_dot.i8_dot);
        for cfg in &aligned {
            assert_eq!(
                super::moe_small_m_chunk_cap(cfg, false),
                Some(MOE_SMALL_M_CHUNK_CAP),
                "{:?}",
                cfg.moe
            );
            let pins = PlacementPins::for_model(&no_dot, cfg, false);
            let _scope = PlacementScope::enter(std::sync::Arc::new(pins));
            assert_eq!(super::ubatch_rows(&unset), MOE_SMALL_M_CHUNK_CAP);
            assert_eq!(super::ubatch_rows(&explicit), MOE_SMALL_M_CHUNK_CAP);
        }
        assert_eq!(super::moe_small_m_chunk_cap(&dense, false), None);
        // The scope a one-shot Vulkan entry point enters for a model carries the cap too, over a
        // scope the caller made without it.
        let _outer = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let cpu = infr_cpu::CpuBackend::new();
        let inner = super::enter_model_scope(&cpu, &failing[0]);
        assert!(inner.is_none(), "an active scope is reused");
        assert_eq!(super::ubatch_rows(&unset), MOE_SMALL_M_CHUNK_CAP);
        // A backend with no tuning layer reports no `moe.int8_experts` switch, and the CPU has no
        // dot either, so its fact is off.
        assert_eq!(cpu.moe_experts_int8(), None);
        assert!(!super::moe_experts_run_int8(&cpu));
        // A backend with no tuning layer reads as the parameter's default, on; its own switch can
        // turn the fact off, and the dot still gates it.
        let no_tuning = RoomOnly::vulkan(1 << 30).with_i8_dot(true);
        assert_eq!(no_tuning.moe_experts_int8(), None);
        assert!(super::moe_experts_run_int8(&no_tuning));
        assert!(!super::moe_experts_run_int8(
            &RoomOnly::vulkan(1 << 30)
                .with_i8_dot(true)
                .with_moe_experts(Some(false))
        ));
        assert!(!super::moe_experts_run_int8(
            &RoomOnly::vulkan(1 << 30)
                .with_i8_dot(false)
                .with_moe_experts(Some(true))
        ));
    }

    /// `default_ubatch_rows` honors a backend-supplied `Capabilities::default_ubatch` on both
    /// integrated and discrete devices, falls back identically when it is `None`, and still lets
    /// an explicit `device.ubatch` override take precedence.
    #[test]
    fn default_ubatch_rows_honors_backend_override_and_fallback() {
        use infr_core::backend::Capabilities;
        let discrete_none = Capabilities::default();
        assert_eq!(super::default_ubatch_rows(&discrete_none), 1024);

        let igpu_none = Capabilities {
            integrated: true,
            compute_units: 2,
            ..Default::default()
        };
        assert_eq!(
            super::default_ubatch_rows(&igpu_none),
            infr_core::integrated_ubatch_rows(2)
        );

        let igpu_unknown_cu_none = Capabilities {
            integrated: true,
            compute_units: 0,
            ..Default::default()
        };
        assert_eq!(
            super::default_ubatch_rows(&igpu_unknown_cu_none),
            infr_core::integrated_ubatch_rows(0)
        );

        let igpu_tuned = Capabilities {
            integrated: true,
            compute_units: 0,
            default_ubatch: Some(256),
            ..Default::default()
        };
        assert_eq!(super::default_ubatch_rows(&igpu_tuned), 256);

        let discrete_tuned = Capabilities {
            integrated: false,
            compute_units: 96,
            default_ubatch: Some(512),
            ..Default::default()
        };
        assert_eq!(super::default_ubatch_rows(&discrete_tuned), 512);

        // `Some(0)` falls back identically to `None` rather than producing a 0-row chunk.
        let discrete_zero = Capabilities {
            default_ubatch: Some(0),
            ..Default::default()
        };
        assert_eq!(super::default_ubatch_rows(&discrete_zero), 1024);
        let igpu_zero = Capabilities {
            integrated: true,
            compute_units: 2,
            default_ubatch: Some(0),
            ..Default::default()
        };
        assert_eq!(super::default_ubatch_rows(&igpu_zero), 128);

        // PlacementPins picks up the backend override and filters the shrink ladder below it,
        // while explicit `device.ubatch` still wins.
        let _scope =
            PlacementScope::enter(std::sync::Arc::new(PlacementPins::for_caps(&igpu_tuned)));
        let unset = EngineConfig::default();
        assert_eq!(super::ubatch_rows(&unset), 256);
        assert_eq!(super::ubatch_candidates(&unset), vec![256, 128]);
        let mut pinned = EngineConfig::default();
        pinned.device.ubatch = Some(64);
        pinned.device.ubatch_specified = true;
        assert_eq!(super::ubatch_rows(&pinned), 64);
        assert_eq!(super::ubatch_candidates(&pinned), vec![64]);
    }

    /// Two backends of different classes in one process each get their own default prefill chunk:
    /// the class comes from the pins made for each backend, not from whichever device the process
    /// opened first. Interleaved, nested and on two threads at once, as a test
    /// binary runs an integrated-GPU test beside a CPU one.
    #[test]
    fn each_backend_class_gets_its_own_default_chunk() {
        use infr_core::backend::{Backend, Capabilities};
        let integrated = Capabilities {
            integrated: true,
            compute_units: 2,
            ..Default::default()
        };
        let igpu = infr_core::integrated_ubatch_rows(integrated.compute_units);
        let cpu = infr_cpu::CpuBackend::new();
        // What a CPU run took when no Vulkan backend had published a device class.
        assert_eq!(super::default_ubatch_rows(&cpu.capabilities()), 1024);
        assert_ne!(
            igpu, 1024,
            "the two classes share a chunk, so this checks nothing"
        );
        let unset = EngineConfig::default();
        let chunk_for = |caps: &Capabilities| {
            let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::for_caps(caps)));
            super::ubatch_rows(&unset)
        };
        assert_eq!(chunk_for(&integrated), igpu);
        {
            let _cpu = super::enter_backend_scope(&cpu).expect("no scope was active");
            assert_eq!(
                super::ubatch_rows(&unset),
                1024,
                "the CPU took the integrated GPU's chunk"
            );
            assert_eq!(
                chunk_for(&integrated),
                igpu,
                "nested inside the CPU's scope"
            );
            assert_eq!(super::ubatch_rows(&unset), 1024, "after the nested scope");
        }
        let (ig, dc) = std::thread::scope(|s| {
            let ig = s.spawn(|| chunk_for(&integrated));
            let dc = s.spawn(|| chunk_for(&Capabilities::default()));
            (
                ig.join().expect("igpu thread"),
                dc.join().expect("cpu thread"),
            )
        });
        assert_eq!((ig, dc), (igpu, 1024), "on two threads at once");
    }

    /// The `*_specified` rule: an UNRECOGNIZED KV format name was still supplied while yielding no
    /// dtype, so it is not ring-capable, where nothing supplied is.
    #[test]
    fn kv_specified_beats_a_parsed_dtype() {
        let swa = Config {
            n_layer: 2,
            n_kv: 1,
            head_dim: 128,
            swa_window: 128,
            ..Default::default()
        };
        let unset = EngineConfig::default();
        assert!(
            super::kv_ring_wanted(&swa, &unset),
            "nothing supplied ⇒ ring-capable"
        );

        // `INFR_KV_TYPE_K=nonsense`: specified, no dtype.
        let nonsense = EngineConfig {
            kv: infr_core::config::KvCfg {
                type_k: None,
                type_k_specified: true,
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(
            !super::kv_ring_wanted(&swa, &nonsense),
            "an unparseable name still counts as an explicit choice"
        );
    }

    /// An `EngineConfig` with these KV sides named (`None` leaves a side unset).
    fn kv_ec(k: Option<DType>, v: Option<DType>) -> EngineConfig {
        EngineConfig {
            kv: infr_core::config::KvCfg {
                type_k: k,
                type_k_specified: k.is_some(),
                type_v: v,
                type_v_specified: v.is_some(),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    /// A one-format-per-layer dense model whose rows are `n_kv * head_dim` wide.
    fn kv_geometry(n_kv: usize, head_dim: usize) -> Config {
        Config {
            n_layer: 2,
            n_embd: 256,
            n_head: 4,
            n_kv,
            head_dim,
            ..Default::default()
        }
    }

    /// Dense placement's residency check prices the KV pair the runner allocates: an explicit
    /// side as the user set it, only an unset side falling to f16. A pinned `f32` pair
    /// priced as f16 is placed against half the cache the runner then allocates; a pinned `q8_0`
    /// pair priced as f16 is refused a tier it fits.
    #[test]
    fn dense_placement_prices_explicit_kv_formats() {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let cfg = qwen3_14b();
        let vram = xtx(XTX_FREE);
        let (ctx, ub, align) = (32768usize, 256usize, super::KvAlign::NONE);
        let need =
            |k: DType, v: DType| super::dense_resident_need(&cfg, 0, ctx, false, ub, align, k, v);
        let fits = |ec: &EngineConfig, weights: u64| {
            super::dense_resident_fits(&cfg, ec, weights, &vram, ctx, ub, align)
        };

        // Weights that leave exactly an f16 cache's room.
        let f16_room = xtx_room() - need(DType::F16, DType::F16);
        assert!(fits(&EngineConfig::default(), f16_room), "unset: f16 fits");
        assert!(
            !fits(&kv_ec(Some(DType::F32), Some(DType::F32)), f16_room),
            "an f32 pair needs twice the f16 cache"
        );

        // Weights that leave exactly a q8_0 cache's room.
        let q8_room = xtx_room() - need(DType::Q8_0, DType::Q8_0);
        assert!(
            !fits(&EngineConfig::default(), q8_room),
            "unset: f16 does not fit"
        );
        assert!(
            fits(&kv_ec(Some(DType::Q8_0), Some(DType::Q8_0)), q8_room),
            "a q8_0 pair fits the room its own cache needs"
        );
        assert!(
            !fits(&kv_ec(Some(DType::Q8_0), None), q8_room),
            "V left unset stays f16, so the pair needs more than two q8_0 sides"
        );
    }

    /// A format the runner gates out is priced as the format the runner falls back to. Row
    /// widths: 2 x 64 = 128 is whole 32-blocks but its 64-wide heads are not whole 128-element WHT
    /// groups; 1 x 40 is neither; 2 x 128 is both.
    #[test]
    fn kv_fit_fmts_prices_a_gated_out_format_as_its_fallback() {
        let (no_turbo, no_blocks, aligned) =
            (kv_geometry(2, 64), kv_geometry(1, 40), kv_geometry(2, 128));
        let both = |dt| kv_ec(Some(dt), Some(dt));
        let fmts = |cfg: &Config, ec: &EngineConfig| super::kv_fit_fmts(cfg, ec);
        let f16 = (DType::F16, DType::F16);

        for turbo in [DType::Turbo2, DType::Turbo3, DType::Turbo4] {
            assert_eq!(
                fmts(&no_turbo, &both(turbo)),
                f16,
                "{turbo:?} on 64-wide heads"
            );
            assert_eq!(
                fmts(&aligned, &both(turbo)),
                (turbo, turbo),
                "{turbo:?} aligned"
            );
        }
        for blk in [DType::Q8_0, DType::Q4_0, DType::Q5_1, DType::Iq4Nl] {
            assert_eq!(fmts(&no_blocks, &both(blk)), f16, "{blk:?} on 40-wide rows");
            assert_eq!(fmts(&aligned, &both(blk)), (blk, blk), "{blk:?} aligned");
        }
        assert_eq!(
            super::kv_fit_fmts(&no_blocks, &EngineConfig::default()),
            f16,
            "and so is an unset config"
        );

        // In bytes, through the MoE budget: the gated-out turbo request reserves the f16 cache.
        let price = |ec: &EngineConfig| {
            super::moe_kv_estimate(&no_turbo, ec, 1000, false, 512, super::KvAlign::NONE)
        };
        assert_eq!(
            price(&both(DType::Turbo3)),
            price(&EngineConfig::default()),
            "turbo3 on 64-wide heads allocates, and so prices, f16"
        );
    }

    /// The placement estimate's formats are the runner's (`kv_session_fmts` on Vulkan, which the
    /// runner calls) for every session the runner opens, across formats, alignments and
    /// the MLA and V-follows-K architectures. Both sides call
    /// the one resolver today, so this holds by construction; it is here to fail the day an
    /// estimate stops going through it. That the runner calls it with its backend's name is
    /// checked on a real run by the runner's `runner_allocates_the_kv_pair_the_fit_prices`.
    #[test]
    fn kv_fit_fmts_match_the_runner_resolution() {
        let mut dsv4 = kv_geometry(1, 128);
        dsv4.deepseek4 = true;
        let models = [
            kv_geometry(2, 128),
            kv_geometry(2, 64),
            kv_geometry(1, 40),
            deepseek_v2_lite_kv(),
            dsv4,
        ];
        let unparsed = EngineConfig {
            kv: infr_core::config::KvCfg {
                type_k_specified: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let named = [
            None,
            Some(DType::F16),
            Some(DType::F32),
            Some(DType::Bf16),
            Some(DType::Q8_0),
            Some(DType::Q4_0),
            Some(DType::Turbo3),
        ];
        let mut ecs = vec![unparsed];
        for k in named {
            for v in named {
                ecs.push(kv_ec(k, v));
            }
        }
        let mut opened = 0;
        for cfg in &models {
            for ec in &ecs {
                if let Ok(runner) = super::kv_session_fmts(cfg, ec, "vulkan") {
                    opened += 1;
                    assert_eq!(
                        super::kv_fit_fmts(cfg, ec),
                        runner,
                        "{:?}/{:?} on {}x{}",
                        ec.kv.type_k,
                        ec.kv.type_v,
                        cfg.n_kv,
                        cfg.head_dim
                    );
                }
            }
        }
        assert!(
            opened > ecs.len(),
            "the matrix opened sessions on several models"
        );
    }

    /// Metal's q8_0 and f32 attention reads both sides as one dtype, so a mixed pair with either
    /// on one side falls to f16 on both; a matched pair, a mixed pair of prepass formats and the
    /// same mixed pair on Vulkan or the CPU keep what was asked for.
    #[test]
    fn kv_ladder_couples_metal_mixed_native_pairs_to_f16() {
        let cfg = kv_geometry(2, 128);
        let ladder = |be: &str, k, v| super::kv_ladder_fmts(&cfg, &kv_ec(Some(k), Some(v)), be);
        let f16 = (DType::F16, DType::F16);
        for (k, v) in [
            (DType::Q8_0, DType::F16),
            (DType::F16, DType::Q8_0),
            (DType::F32, DType::F16),
            (DType::F16, DType::F32),
            (DType::Q8_0, DType::F32),
            (DType::Q8_0, DType::Q4_0),
            (DType::Turbo3, DType::F32),
        ] {
            assert_eq!(ladder("metal", k, v), f16, "metal {k:?}/{v:?}");
            for be in ["vulkan", "cpu"] {
                assert_eq!(ladder(be, k, v), (k, v), "{be} {k:?}/{v:?}");
            }
        }
        for (k, v) in [
            (DType::Q8_0, DType::Q8_0),
            (DType::F32, DType::F32),
            (DType::Q4_0, DType::F16),
            (DType::Turbo3, DType::Q5_1),
            (DType::Bf16, DType::F16),
        ] {
            assert_eq!(ladder("metal", k, v), (k, v), "metal {k:?}/{v:?}");
        }
    }

    /// The KV precision is never lowered on its own: an unset pair is f16 on every backend (the
    /// old Vulkan-only auto-q8 default is gone), while a named q8_0 pair is q8_0 on every backend
    /// that reads it.
    #[test]
    fn kv_ladder_never_picks_q8_for_an_unset_pair() {
        let cfg = kv_geometry(2, 128);
        let unset = EngineConfig::default();
        let q8 = kv_ec(Some(DType::Q8_0), Some(DType::Q8_0));
        for be in ["vulkan", "cpu", "metal"] {
            assert_eq!(
                super::kv_ladder_fmts(&cfg, &unset, be),
                (DType::F16, DType::F16),
                "{be}: unset"
            );
            assert_eq!(
                super::kv_ladder_fmts(&cfg, &q8, be),
                (DType::Q8_0, DType::Q8_0),
                "{be}: named q8_0"
            );
        }
    }

    /// The CPU arena budget holds back the cache the CPU runner allocates, an explicit f32 pair at
    /// twice the f16 default and a gated-out format at its fallback.
    #[test]
    fn cpu_arena_prices_the_kv_formats_the_cpu_runner_allocates() {
        let cfg = kv_geometry(2, 128);
        let ctx = 1000;
        let bytes = |ec: &EngineConfig| super::cpu_kv_bytes(&cfg, ec, ctx);
        let f16 = bytes(&EngineConfig::default());
        let fmt_bytes =
            |k, v| super::kv_bytes_estimate_fmt(&cfg, ctx, false, 1, super::KvAlign::NONE, k, v);
        assert_eq!(f16, fmt_bytes(DType::F16, DType::F16));
        assert_eq!(bytes(&kv_ec(Some(DType::F32), Some(DType::F32))), 2 * f16);
        assert_eq!(
            bytes(&kv_ec(Some(DType::Q8_0), None)),
            fmt_bytes(DType::Q8_0, DType::F16)
        );
        let no_turbo = kv_geometry(2, 64);
        assert_eq!(
            super::cpu_kv_bytes(&no_turbo, &kv_ec(Some(DType::Turbo3), None), ctx),
            super::cpu_kv_bytes(&no_turbo, &EngineConfig::default(), ctx),
            "turbo3 on 64-wide heads allocates f16 on the CPU too"
        );
    }

    // ── MLA (deepseek2) KV geometry + dtype gate — docs/backlog.md B41/B42 ───────────────────

    /// The KV-geometry fields of DeepSeek-V2-Lite-Chat, as `cpu_deepseek2_config` prints them off
    /// the real GGUF (`n_layer=27 n_head=16 n_embd=2048 kv_lora_rank=512 qk_rope_dim=64
    /// head_k_mla=128 v_head_dim=128`, and `n_kv == 1` which that test asserts). `head_dim` is
    /// MLA's `key_length_mla` = `head_k_mla + qk_rope_dim`. Every other field stays at its default:
    /// nothing below reads them.
    ///
    /// `n_kv * head_dim` is 192 here and the real cached row is 576, which is exactly why the
    /// open-coded product looked plausible at five call sites while being a third of the truth.
    fn deepseek_v2_lite_kv() -> Config {
        Config {
            deepseek2: true,
            n_layer: 27,
            n_head: 16,
            n_kv: 1,
            head_dim: 192,
            n_embd: 2048,
            kv_lora_rank: 512,
            qk_rope_dim: 64,
            head_k_mla: 128,
            v_head_dim: 128,
            ..Default::default()
        }
    }

    /// The B41 defect in one assertion: an MLA layer's cached row is `kv_lora_rank + qk_rope_dim`
    /// with NO V side, not `n_kv * head_dim` on both sides.
    #[test]
    fn kv_row_elems_mla_is_the_compressed_row_with_no_v_side() {
        let cfg = deepseek_v2_lite_kv();
        let (k, v) = super::kv_row_elems(&cfg, 0);
        assert_eq!(k, cfg.kv_lora_rank + cfg.qk_rope_dim, "MLA K row");
        assert_eq!(k, 576);
        assert_eq!(v, 0, "MLA has no V cache — V is a prefix view of the K row");
        assert_ne!(
            k,
            cfg.layer_n_kv(0) * cfg.layer_head_dim(0),
            "the open-coded product (1 x 192) is what three of the five sites used"
        );
        // Every non-MLA arch keeps the plain per-side product on both sides.
        let dense = qwen3_14b();
        assert_eq!(
            super::kv_row_elems(&dense, 0),
            (
                dense.layer_n_kv(0) * dense.layer_head_dim(0),
                dense.layer_n_kv(0) * dense.layer_head_dim(0)
            )
        );
        // The side an arch does not cache still gets a bindable placeholder, not a zero-size
        // allocation — and a real side is never rewritten.
        assert_eq!(super::kv_side_elems(v), super::KV_PLACEHOLDER_ELEMS);
        assert_eq!(super::kv_side_elems(k), k);
    }

    /// The VRAM estimate must price the row the runner ALLOCATES. Before B41 it priced
    /// `2 x (n_kv x head_dim)` = 384 elements/token/layer against a reality of 576 K-only —
    /// under-reserving by exactly 1.5x, with the context clamp and the resident-fit sweep computing
    /// off that.
    #[test]
    fn the_cpu_repack_cache_is_priced_only_where_it_can_fill() {
        let t = |name: &str, dtype| infr_core::loader::TensorInfo {
            name: name.to_string(),
            shape: vec![1],
            dtype,
            offset: 0,
            nbytes: 1,
        };
        let ec = EngineConfig::default();
        let budget = (ec.kernels.cpu.repack_mb as u64) << 20;
        let fused = [t("blk.0.ffn_gate_up_exps.weight", DType::Q4K)];
        assert_eq!(cpu_repack_reserve(&ec, &fused, true), budget);
        assert_eq!(cpu_repack_reserve(&ec, &fused, false), 0, "no VNNI path");
        let split = [
            t("blk.0.ffn_gate_exps.weight", DType::Q4K),
            t("blk.0.ffn_up_exps.weight", DType::Q4K),
        ];
        assert_eq!(cpu_repack_reserve(&ec, &split, true), 0, "split banks");
        let q6 = [t("blk.0.ffn_gate_up_exps.weight", DType::Q6K)];
        assert_eq!(cpu_repack_reserve(&ec, &q6, true), 0, "not Q4_K");
        let mut small = EngineConfig::default();
        small.kernels.cpu.repack_mb = 7;
        assert_eq!(cpu_repack_reserve(&small, &fused, true), 7 << 20);
    }

    #[test]
    fn kv_bytes_estimate_prices_the_mla_row_it_allocates() {
        let cfg = deepseek_v2_lite_kv();
        let ec = EngineConfig::default();
        let (ctx, ubatch) = (4096usize, super::ubatch_rows(&ec));
        let est = super::kv_bytes_estimate_fmt(
            &cfg,
            ctx,
            false,
            ubatch,
            super::KvAlign::NONE,
            DType::F16,
            DType::F16,
        );
        // Per layer: the context's rows of the compressed K row in f16, and the V placeholder.
        let k_side = ctx * (cfg.kv_lora_rank + cfg.qk_rope_dim) * 2;
        let want = (cfg.n_layer * (k_side + super::kv_side_bytes(DType::F16, 0))) as u64;
        assert_eq!(est, want);
        // The pre-fix pricing, spelled out: K+V at the head-dim product.
        let old = ctx * 2 * (cfg.n_kv * cfg.head_dim) * 2;
        assert_eq!(k_side, old * 3 / 2, "the estimate was 1.5x short");
    }

    /// deepseek4 stores its K=V row once (`build_attn_mha(q, k_all, k_all, …)`), so the footprint
    /// is the K side alone and the V side is the bindable placeholder. Pinned at the V4-Flash
    /// geometry (`deepseek-ai/DeepSeek-V4-Flash` `config.json`: 43 layers, head dim 512, MQA,
    /// window 128) from hand-computed byte counts; a V side priced like K doubles every figure.
    #[test]
    fn kv_footprint_of_deepseek4_is_the_k_side_alone() {
        let cfg = Config {
            n_layer: 43,
            n_embd: 4096,
            n_head: 64,
            n_kv: 1,
            head_dim: 512,
            swa_window: 128,
            deepseek4: true,
            ..Default::default()
        };
        assert_eq!(super::kv_row_elems(&cfg, 0), (512, 0));
        // Full context 4096: 4096 rows x 512 elements x 2 bytes (f16) of K and the 8-byte V
        // placeholder, x 43 layers.
        let full = super::kv_bytes_estimate_fmt(
            &cfg,
            4096,
            false,
            512,
            super::KvAlign::NONE,
            DType::F16,
            DType::F16,
        );
        assert_eq!(full, 180_355_416);
        // Ring: min(4096, (128 + 512) rounded up to 64) = 640 rows per layer.
        let ring = super::kv_bytes_estimate_fmt(
            &cfg,
            4096,
            true,
            512,
            super::KvAlign::NONE,
            DType::F16,
            DType::F16,
        );
        assert_eq!(ring, 28_180_824);
        // The allocation: 4096 x 512 x 2 bytes of K, and the placeholder V (4 f16 elements).
        let alloc = super::kv_layer_alloc_bytes(
            &cfg,
            0,
            4096,
            false,
            512,
            KvRowAlign::always(1),
            DType::F16,
            DType::F16,
        );
        assert_eq!(alloc, (4_194_304, 8));
    }

    /// The V4-Flash footprint with its compressed tiers, from hand-computed byte counts at the
    /// real file's geometry (`compress_ratios` `[0, 0, 4, 128, 4, 128, …, 4]` over 43 layers: 21
    /// CSA, 20 HCA, 2 ratio-0; head dim 512, indexer key width 128, window 128) at a 4096-token
    /// f16 context with full-context raw caches. A compressed buffer left out of the estimate,
    /// sized at another row count or ring height, or priced in another dtype changes the total.
    #[test]
    fn kv_footprint_of_deepseek4_flash_counts_its_compressed_tiers() {
        let ratios: Vec<usize> = (0..43)
            .map(|l| match l {
                0 | 1 => 0,
                l if l % 2 == 0 => 4,
                _ => 128,
            })
            .collect();
        let cfg = Config {
            n_layer: 43,
            n_embd: 4096,
            n_head: 64,
            n_kv: 1,
            head_dim: 512,
            swa_window: 128,
            indexer_head_size: 128,
            compress_ratios: ratios,
            deepseek4: true,
            ..Default::default()
        };
        // An HCA layer: 4096/128 = 32 rows x 512 x 2 bytes of cache, and a ring of 128 rows x 512
        // f32, kv and score.
        let hca: Vec<usize> = super::dsv4_comp_bufs(&cfg, 3, 4096, DType::F16)
            .iter()
            .map(super::Dsv4CompBuf::bytes)
            .collect();
        assert_eq!(hca, [32_768, 262_144, 262_144]);
        // A CSA layer: 4096/4 = 1024 rows x 512 x 2 bytes, a ring of 8 rows x 1024 f32 (kv,
        // score); then the indexer's 1024 rows x 128 x 2 bytes and its ring of 8 rows x 256 f32.
        let csa: Vec<usize> = super::dsv4_comp_bufs(&cfg, 2, 4096, DType::F16)
            .iter()
            .map(super::Dsv4CompBuf::bytes)
            .collect();
        assert_eq!(csa, [1_048_576, 32_768, 32_768, 262_144, 8_192, 8_192]);
        assert!(super::dsv4_comp_bufs(&cfg, 1, 4096, DType::F16).is_empty());
        // The raw caches as before (`kv_footprint_of_deepseek4_is_the_k_side_alone`: 180_355_416),
        // plus 20 HCA layers x 557_056 = 11_141_120 and 21 CSA layers x 1_392_640 = 29_245_440.
        let full = super::kv_bytes_estimate_fmt(
            &cfg,
            4096,
            false,
            512,
            super::KvAlign::NONE,
            DType::F16,
            DType::F16,
        );
        assert_eq!(full, 220_741_976);
        // The pre-load floor lists each compressed buffer as an allocation of its own beside the
        // layer's K/V pair: 43 pairs, 20 x 3 HCA buffers and 21 x 6 CSA ones.
        let floor = super::kv_floor_alloc_bytes(
            &cfg,
            &EngineConfig::default(),
            4096,
            1,
            KvRowAlign::always(1),
            DType::F16,
            DType::F16,
        );
        assert_eq!(floor.len(), 43 + 20 * 3 + 21 * 6);
    }

    /// TurboQuant's 128-element groups must tile every V4 cache row, the compressed ones too: a
    /// V4-Flash geometry passes, and the same geometry with a 64-wide indexer (an LID row of half a
    /// group) does not, though its raw head would.
    #[test]
    fn kv_turbo_layout_holds_deepseek4_compressed_rows() {
        let cfg = |indexer_head_size| Config {
            n_layer: 3,
            head_dim: 512,
            indexer_head_size,
            compress_ratios: vec![0, 4, 128],
            deepseek4: true,
            ..Default::default()
        };
        assert!(super::kv_turbo_align_ok(&cfg(128)));
        assert!(!super::kv_turbo_align_ok(&cfg(64)));
        let ratio0 = Config {
            compress_ratios: vec![0, 0, 0],
            ..cfg(64)
        };
        assert!(super::kv_turbo_align_ok(&ratio0));
    }

    /// deepseek4 has no V cache, so a V format setting must not gate anything for it: not the SWA
    /// ring (`kv_ring_wanted`, `placement_ring`), not anything else. The same settings on a
    /// model with a real V cache keep gating, which is what shows the predicate is doing the work.
    #[test]
    fn v_kv_type_gates_nothing_for_deepseek4() {
        let dsv4 = Config {
            n_layer: 2,
            n_kv: 1,
            head_dim: 128,
            swa_window: 128,
            deepseek4: true,
            ..Default::default()
        };
        let swa = Config {
            deepseek4: false,
            ..dsv4.clone()
        };
        let v_only = |dt| EngineConfig {
            kv: infr_core::config::KvCfg {
                type_v: Some(dt),
                type_v_specified: true,
                ..Default::default()
            },
            ..Default::default()
        };
        for dt in [DType::Turbo3, DType::Q4_0, DType::F32] {
            let ec = v_only(dt);
            assert!(super::kv_ring_wanted(&dsv4, &ec), "{dt:?}: ring gated");
            assert!(
                super::placement_ring(&dsv4, &ec, DType::F16, dt),
                "{dt:?}: placement ring gated"
            );
            assert_eq!(super::kv_v_fmt(&dsv4, DType::F16, dt), DType::F16);
            // The control: a V cache that exists is gated by its format.
            assert!(!super::kv_ring_wanted(&swa, &ec), "{dt:?}: control ring");
            assert!(!super::placement_ring(&swa, &ec, DType::F16, dt));
            assert_eq!(super::kv_v_fmt(&swa, DType::F16, dt), dt);
        }
    }

    /// A recurrent layer's state does not grow with the context, so the estimate prices it at the
    /// fixed size the runner allocates (`Config::recurrent_state_elems`), while an attention layer
    /// beside it still scales with the rows. The state is priced twice: the live copy and the one
    /// snapshot a slot can hold beside it (`SeamKv::mtp_delta_ckpt`, shared by MTP rollback and the
    /// prefill-boundary snapshot), whose allocation would otherwise reach past a context fitted
    /// to fill VRAM.
    #[test]
    fn kv_bytes_estimate_prices_recurrent_state_at_its_fixed_size() {
        let cfg = Config {
            n_layer: 2,
            n_embd: 64,
            n_head: 4,
            n_kv: 2,
            head_dim: 16,
            lfm3: true,
            shortconv_layers: vec![true, false],
            shortconv_l_cache: 4,
            ..Default::default()
        };
        let est = |ctx| {
            super::kv_bytes_estimate_fmt(
                &cfg,
                ctx,
                false,
                512,
                super::KvAlign::NONE,
                DType::F16,
                DType::F16,
            )
        };
        let state = ((cfg.shortconv_l_cache - 1) * cfg.n_embd + 1) * 4;
        for ctx in [1024usize, 4096] {
            let attn = ctx * 2 * (cfg.n_kv * cfg.head_dim) * 2;
            assert_eq!(est(ctx), (2 * state + attn) as u64, "ctx {ctx}");
        }
    }

    /// qwen35's MTP rollback snapshots the DeltaNet state of every recurrent layer (conv history
    /// and `S`) and fails the request when that allocation is refused, so the estimate must hold
    /// room for the copy: two of each recurrent layer's state, one attention layer's rows.
    #[test]
    fn kv_bytes_estimate_prices_the_qwen35_snapshot_copy() {
        let cfg = qwen35_small();
        let recurrent: Vec<usize> = (0..cfg.n_layer)
            .filter(|&l| cfg.is_recurrent_layer(l))
            .collect();
        assert_eq!(
            recurrent,
            [0, 1, 2],
            "three DeltaNet layers, then attention"
        );
        let (k, v) = cfg.recurrent_state_elems(0).expect("a DeltaNet layer");
        let ctx = 2048usize;
        let attn = ctx * 2 * (cfg.n_kv * cfg.head_dim) * 2;
        let want = recurrent.len() * 2 * (k + v) * 4 + attn;
        let est = super::kv_bytes_estimate_fmt(
            &cfg,
            ctx,
            false,
            512,
            super::KvAlign::NONE,
            DType::F16,
            DType::F16,
        );
        assert_eq!(est, want as u64);
    }

    /// An MLA model's rows are block-aligned (576 is 18 whole 32-blocks), so the layout gate
    /// answers yes for it: the CPU backend, whose `Op::Mla` dequantizes every KV dtype, honors an
    /// explicit q8 request; the GPU's f16-only MLA kernels are held to f16 by `mla_kv_fmt`.
    #[test]
    fn mla_rows_are_block_aligned() {
        assert!(
            super::kv_row_align_ok(&deepseek_v2_lite_kv()),
            "576 % 32 == 0"
        );
        assert!(super::kv_row_align_ok(&qwen3_14b()));
    }

    /// B42: the GPU MLA kernels read the cache as f16 unconditionally, so a deepseek2 session on a
    /// GPU backend is f16 on both sides — a NAMED non-f16 format is refused rather than silently
    /// downgraded, and the CPU backend (dtype-correct `Op::Mla`) is untouched.
    #[test]
    fn mla_kv_fmt_forces_f16_on_gpu_and_refuses_a_named_format() {
        let mla = deepseek_v2_lite_kv();
        let unset = EngineConfig::default();

        // Nothing named: whatever the ladder resolved is forced to f16.
        for be in ["vulkan", "metal"] {
            assert_eq!(
                super::mla_kv_fmt(&mla, be, &unset, DType::Q8_0, DType::Q8_0).expect("forced"),
                (DType::F16, DType::F16)
            );
        }
        // Named non-f16, on either side or both, is refused.
        for ec in [
            kv_ec(Some(DType::Q8_0), None),
            kv_ec(None, Some(DType::Turbo3)),
            kv_ec(Some(DType::Q8_0), Some(DType::Q8_0)),
        ] {
            let err = super::mla_kv_fmt(&mla, "vulkan", &ec, DType::F16, DType::F16)
                .expect_err("must refuse");
            assert!(
                err.to_string().contains("f16-only"),
                "unhelpful refusal: {err}"
            );
        }
        // f16 asked for explicitly is not a refusal.
        assert_eq!(
            super::mla_kv_fmt(
                &mla,
                "vulkan",
                &kv_ec(Some(DType::F16), Some(DType::F16)),
                DType::F16,
                DType::F16
            )
            .expect("f16 is what MLA runs"),
            (DType::F16, DType::F16)
        );
        // CPU keeps its dtype freedom (its MLA arm dequantizes), and a non-MLA model is untouched
        // on every backend.
        assert_eq!(
            super::mla_kv_fmt(
                &mla,
                "cpu",
                &kv_ec(Some(DType::Q8_0), Some(DType::Q8_0)),
                DType::Q8_0,
                DType::Q8_0
            )
            .expect("cpu passthrough"),
            (DType::Q8_0, DType::Q8_0)
        );
        assert_eq!(
            super::mla_kv_fmt(&qwen3_14b(), "vulkan", &unset, DType::Q8_0, DType::Q8_0)
                .expect("non-MLA passthrough"),
            (DType::Q8_0, DType::Q8_0)
        );
    }

    // ── context-fit math (`kv_fit_ctx_for`) ──────────────────────────────────────────────────
    //
    // GPU-free: the function takes the weight footprint and the device's byte figures as plain
    // arguments, so every case below is exact arithmetic. Model geometry and weight footprints are
    // read off the real GGUFs (`Config::from_gguf` + `weights::weight_footprint`); the byte figures
    // are this box's 7900 XTX (`/sys/class/drm/card1/device/mem_info_vram_total` = 25 753 026 560,
    // live free ~23.94 GiB on an idle desktop).

    /// RX 7900 XTX, 24 GB.
    const XTX_TOTAL: u64 = 25_753_026_560;
    /// Live FREE bytes on an idle XTX (~23.94 GiB) — the raw `VramInfo::available` figure, which is
    /// NOT the budget: see [`xtx_room`].
    const XTX_FREE: u64 = 25_701_257_216;

    /// A softmax MoE shape for the placement tests: `n_expert` experts of `n_ff_exp` width, `n_used`
    /// per token.
    pub(super) fn test_moe(n_expert: usize, n_used: usize, n_ff_exp: usize) -> crate::MoeConfig {
        crate::MoeConfig {
            n_expert,
            n_used,
            n_ff_exp,
            scale: 1.0,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
        }
    }

    /// That box's VRAM snapshot at an arbitrary free figure, as the backend would report it.
    fn xtx(available: u64) -> infr_vulkan::VramInfo {
        infr_vulkan::VramInfo {
            total: XTX_TOTAL,
            available,
            live: true,
            uma: false,
            limited_from: None,
            ..Default::default()
        }
    }

    /// What [`VramInfo::alloc_room`] yields for [`xtx`] at [`XTX_FREE`]: live free minus the guard
    /// headroom the snapshot carries. Anything a fit or placement decision plans past this the VRAM
    /// guard will refuse, so this — not the raw free figure — is the budget.
    fn xtx_room() -> u64 {
        xtx(XTX_FREE).alloc_room()
    }

    /// gemma-3-12b-it-Q4_K_M — the reported case. Geometry from the GGUF metadata.
    fn gemma3_12b() -> Config {
        Config {
            n_layer: 48,
            n_head: 16,
            n_kv: 8,
            n_kv_swa: 8,
            head_dim: 256,
            head_dim_swa: 256,
            n_embd: 3840,
            n_ff: 15360,
            swa_window: 1024,
            swa_pattern: 6,
            n_ctx_train: 131072,
            ..Default::default()
        }
    }
    /// `weights::weight_footprint` of that GGUF.
    const GEMMA3_12B_WEIGHTS: u64 = 7_292_694_912;

    /// A plain dense model with NO sliding window and head_dim 128 — the flash tier, so
    /// `dense_act_reserve_at`'s score-tile term is zero and the KV grows strictly linearly.
    /// Qwen3-14B's geometry.
    fn qwen3_14b() -> Config {
        Config {
            n_layer: 40,
            n_head: 40,
            n_kv: 8,
            head_dim: 128,
            n_embd: 5120,
            n_ff: 17408,
            n_ctx_train: 40960,
            ..Default::default()
        }
    }

    /// The context fit prices the decode logits row a session holds on the device: a budget that
    /// holds exactly `n` tokens of a vocabulary-free model holds fewer once the model has a
    /// vocabulary, and holds `n` again when raised by the row's bytes.
    #[test]
    fn the_fit_prices_the_decode_logits_row() {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let ec = EngineConfig::default();
        let bare = qwen3_14b();
        let cfg = Config {
            vocab: 151_936,
            ..qwen3_14b()
        };
        let (k, v, ub, n) = (DType::F16, DType::F16, 512usize, 4096usize);
        let align = super::KvAlign::NONE;
        let fit = |c: &Config, budget: u64| {
            super::kv_fit_ctx_in_budget(c, &ec, budget, &[ub], align, k, v).expect("attention")
        };
        let ring = super::placement_ring(&bare, &ec, k, v);
        let budget = super::kv_bytes_estimate_fmt(&bare, n, ring, ub, align, k, v)
            + super::dense_act_reserve_at(&bare, n, ub)
            + super::forced_layer_major_bytes(&bare, &ec, n, ub);
        assert_eq!(fit(&bare, budget), n);
        assert!(fit(&cfg, budget) < n, "the logits row was not priced");
        assert_eq!(fit(&cfg, budget + super::logits_row_bytes(&cfg)), n);
    }

    /// A session whose decode row is written to the host buffer directly
    /// (`logits.decode_row = direct`) holds no device bytes for it: the reserve, the extra slots
    /// and the fork check price none, and the fit holds as many tokens as a vocabulary-free model.
    #[test]
    fn a_direct_decode_row_is_not_priced() {
        let pins = PlacementPins {
            logits_direct: true,
            ..Default::default()
        };
        let _scope = PlacementScope::enter(std::sync::Arc::new(pins));
        let ec = EngineConfig::default();
        let bare = qwen3_14b();
        let cfg = Config {
            vocab: 151_936,
            ..qwen3_14b()
        };
        let (k, v, ub, n) = (DType::F16, DType::F16, 512usize, 4096usize);
        assert_eq!(super::logits_row_bytes(&cfg), 0);
        assert_eq!(super::extra_slot_logits_rows(&cfg, 3), 0);
        assert_eq!(
            super::dense_act_reserve_at(&cfg, n, ub),
            super::dense_act_reserve_at(&bare, n, ub),
            "the reserve priced a device row"
        );
        let ring = super::placement_ring(&bare, &ec, k, v);
        let budget = super::kv_bytes_estimate_fmt(&bare, n, ring, ub, super::KvAlign::NONE, k, v)
            + super::dense_act_reserve_at(&bare, n, ub)
            + super::forced_layer_major_bytes(&bare, &ec, n, ub);
        let fit = super::kv_fit_ctx_in_budget(&cfg, &ec, budget, &[ub], super::KvAlign::NONE, k, v)
            .expect("attention");
        assert_eq!(fit, n, "the fit charged a device row");
    }

    /// Every slot of a parallel engine holds a decode logits row of its own, while the activation
    /// reserve, taken once per backend, holds one: a spilled split of two slots keeps in device
    /// memory what a vocabulary-free model's keeps with both rows taken off the room.
    #[test]
    fn each_slot_prices_its_own_logits_row() {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let mut ec = EngineConfig::default();
        ec.kv.overflow = true;
        let bare = qwen3_14b();
        let cfg = Config {
            vocab: 151_936,
            ..qwen3_14b()
        };
        let row = super::logits_row_bytes(&cfg);
        assert_eq!(super::extra_slot_logits_rows(&cfg, 1), 0);
        assert_eq!(super::extra_slot_logits_rows(&cfg, 3), 2 * row);
        let split = |c: &Config, room: u64| {
            super::spill_split_held(
                c,
                &ec,
                8192,
                2,
                super::KvAlign::NONE,
                DType::F16,
                DType::F16,
                room,
                0,
                0,
                false,
                super::POST_KV_DEVICE_RESERVE,
            )
        };
        // The split moves a whole buffer at a time, so take a room where two rows decide one.
        let room = (0..4096)
            .map(|i| (1u64 << 30) + i * row)
            .find(|&r| split(&bare, r) != split(&bare, r - 2 * row))
            .expect("a room where the two rows move a buffer");
        let unpriced = split(&bare, room);
        assert!(unpriced.host > 0, "the case must spill: {unpriced:?}");
        assert_eq!(split(&cfg, room), split(&bare, room - 2 * row));
        assert_ne!(
            split(&cfg, room),
            unpriced,
            "the logits rows were not priced"
        );
    }

    /// Re-derive the accept predicate from the shared primitives and assert `fit` is EXACTLY its
    /// boundary: it fits, and one more token does not. Returns nothing — it panics with detail.
    fn assert_exact_boundary(
        cfg: &Config,
        ec: &EngineConfig,
        weights: u64,
        room: u64,
        k: DType,
        v: DType,
        fit: usize,
    ) {
        let ring = super::kv_ring_wanted(cfg, ec)
            && matches!(k, DType::F16 | DType::Q8_0)
            && matches!(v, DType::F16 | DType::Q8_0);
        let need = |ctx: usize, ub: usize| {
            weights
                + super::kv_bytes_estimate_fmt(cfg, ctx, ring, ub, super::KvAlign::NONE, k, v)
                + super::dense_act_reserve_at(cfg, ctx, ub)
        };
        let cands = super::ubatch_candidates(ec);
        let best = |ctx: usize| cands.iter().map(|&ub| need(ctx, ub)).min().expect("ladder");
        assert!(
            best(fit) <= room,
            "fit {fit} must FIT: cheapest need {} > room {room}",
            best(fit)
        );
        assert!(
            best(fit + 1) > room,
            "fit {fit} must be the LARGEST: {} tokens also fits (need {} <= room {room})",
            fit + 1,
            best(fit + 1)
        );
    }

    /// The linear (no-ring) branch, both element sizes: the returned context is the exact largest
    /// that fits, not an approximation of it. A `0.95` haircut or a `saturating_sub(64)` on the
    /// RESULT — what this replaced — fails the second half of the boundary check.
    #[test]
    fn kv_fit_linear_is_the_exact_largest_context() {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let cfg = qwen3_14b();
        let ec = EngineConfig::default();
        let weights = 9 * (1u64 << 30);
        for (k, v) in [(DType::F16, DType::F16), (DType::Q8_0, DType::Q8_0)] {
            let fit = super::kv_fit_ctx_for(
                &cfg,
                &ec,
                weights,
                &xtx(XTX_FREE),
                super::KvAlign::NONE,
                k,
                v,
            )
            .expect("has KV");
            assert_exact_boundary(&cfg, &ec, weights, xtx_room(), k, v, fit);
        }
        // q8 is ~half the bytes per token, so it must buy materially more context than f16.
        let f16 = super::kv_fit_ctx_for(
            &cfg,
            &ec,
            weights,
            &xtx(XTX_FREE),
            super::KvAlign::NONE,
            DType::F16,
            DType::F16,
        )
        .expect("has KV");
        let q8 = super::kv_fit_ctx_for(
            &cfg,
            &ec,
            weights,
            &xtx(XTX_FREE),
            super::KvAlign::NONE,
            DType::Q8_0,
            DType::Q8_0,
        )
        .expect("has KV");
        assert!(q8 > f16, "q8 {q8} must beat f16 {f16}");
        assert!(q8 < 2 * f16, "q8 {q8} is ~2x f16 {f16}, not more");
    }

    /// The SWA-ring branch, both element sizes. A window layer's KV stops growing with context
    /// once the ring caps its rows, so the fit is enormously larger than the same model priced
    /// without the ring — and it is still the EXACT boundary.
    #[test]
    fn kv_fit_swa_ring_is_exact_and_much_larger_than_linear() {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let cfg = gemma3_12b();
        let no_ring = EngineConfig {
            kv: infr_core::config::KvCfg {
                ring: false,
                ..Default::default()
            },
            ..Default::default()
        };
        let ring = EngineConfig::default();
        assert!(super::kv_ring_wanted(&cfg, &ring) && !super::kv_ring_wanted(&cfg, &no_ring));
        for (k, v) in [(DType::F16, DType::F16), (DType::Q8_0, DType::Q8_0)] {
            let a = super::kv_fit_ctx_for(
                &cfg,
                &ring,
                GEMMA3_12B_WEIGHTS,
                &xtx(XTX_FREE),
                super::KvAlign::NONE,
                k,
                v,
            )
            .expect("has KV");
            let b = super::kv_fit_ctx_for(
                &cfg,
                &no_ring,
                GEMMA3_12B_WEIGHTS,
                &xtx(XTX_FREE),
                super::KvAlign::NONE,
                k,
                v,
            )
            .expect("has KV");
            assert_exact_boundary(&cfg, &ring, GEMMA3_12B_WEIGHTS, xtx_room(), k, v, a);
            assert_exact_boundary(&cfg, &no_ring, GEMMA3_12B_WEIGHTS, xtx_room(), k, v, b);
            assert!(
                a > b * 4,
                "40 of 48 layers ring: {a} should dwarf the full-cache fit {b}"
            );
        }
    }

    /// **Regression, the reported case.** gemma-3-12b at its trained 131072 window on a 24 GiB
    /// XTX fits at f16 — it never needed the q8 cache the clamp used to pin. What used to make it
    /// miss is priced here explicitly: the DEFAULT 1024-row prefill chunk's activation reserve
    /// does not fit, a SHORTER rung of the same ladder the dense placement sweep walks does, and
    /// the sweep would have shrunk to it anyway. Pricing only the default chunk decided the KV
    /// format against an assumption the very next step abandoned.
    ///
    /// Deliberately does not name the winning rung. Which one it is moves with the reserve's own
    /// coefficients and that is not what this is guarding — the invariant is "the default chunk
    /// misses, a lower rung on the SHARED ladder saves it, and f16 therefore reaches the trained
    /// window".
    ///
    /// (Whole-run confirmation is `infr bench -d 120000` on the real model, which peaks at
    /// 17.5 GiB of 24.0 GiB — GPU + 8 GiB of weights, so not something a unit test can host.)
    #[test]
    fn kv_fit_walks_the_placement_chunk_ladder_gemma3_12b() {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let cfg = gemma3_12b();
        let ec = EngineConfig::default();
        let want = cfg.n_ctx_train;
        let need = |ub: usize| {
            GEMMA3_12B_WEIGHTS
                + super::kv_bytes_estimate_fmt(
                    &cfg,
                    want,
                    true,
                    ub,
                    super::KvAlign::NONE,
                    DType::F16,
                    DType::F16,
                )
                + super::dense_act_reserve_at(&cfg, want, ub)
        };
        let cands = super::ubatch_candidates(&ec);
        assert_eq!(cands[0], 1024, "the default chunk leads the ladder");
        // With the measured reserve this model now fits at the DEFAULT chunk — it no longer needs
        // a shorter rung to reach its trained window, which is a strictly better outcome than the
        // one this test was written for (and matches the device: `infr bench -p 131056` runs at
        // ubatch 1024, 780 t/s, peaking 4735 MiB of activations against a 7146 MiB reserve).
        // What still has to hold is that SOME rung of the shared ladder serves it.
        assert!(
            cands.iter().any(|&ub| need(ub) <= xtx_room()),
            "a rung of the shared ladder must serve the trained window: {:?}",
            cands.iter().map(|&ub| (ub, need(ub))).collect::<Vec<_>>()
        );

        let fit = super::kv_fit_ctx_for(
            &cfg,
            &ec,
            GEMMA3_12B_WEIGHTS,
            &xtx(XTX_FREE),
            super::KvAlign::NONE,
            DType::F16,
            DType::F16,
        )
        .expect("has KV");
        assert!(
            fit >= want,
            "f16 must reach the trained window ({want}); got {fit} — the clamp would cut the window"
        );
    }

    /// The reserve is the model documented on `dense_act_reserve_at`, term by term, at
    /// gemma-4-31B's shape and a 128-row chunk — so changing a coefficient, or dropping the pad,
    /// fails HERE rather than as a `VRAM budget exceeded` on someone's deep prefill.
    ///
    /// The two numbers this pins that a reader is most likely to "simplify": the score tile is ONE
    /// live pool (`4 * n_head * ctx_pad`), not two, and the only fixed byte term is the decode
    /// logits row — the non-activation slop a 256 MiB constant used to stand in for is measured by
    /// `reclamp_ctx_to_live_room` instead of estimated twice.
    #[test]
    fn act_reserve_is_the_measured_model() {
        let cfg = Config {
            n_head: 32,
            head_dim: 512,
            head_dim_swa: 256,
            swa_window: 1024,
            swa_pattern: 6,
            n_embd: 5376,
            n_ff: 21504,
            vocab: 262_144,
            ..Default::default()
        };
        let (ctx, ubatch) = (16384usize, 128usize);
        let rows: u64 = 128; // already a multiple of 64
        let attn_pv: u64 = 32 * 32 * 768; // n_head x (head_dim + head_dim_swa), both shapes live
        let attn_s: u64 = 4 * 32 * 16384; // ONE non-flash score tile: hd 512 misses the flash tier
        let per_row = 12 * 21504 + 96 * 5376 + attn_pv + attn_s;
        let unpadded = rows * per_row;
        let row = 262_144 * 4; // the decode logits row, an f32 per vocabulary entry
        let got = super::dense_act_reserve_at(&cfg, ctx, ubatch);
        assert_eq!(
            got,
            unpadded * super::ACT_RESERVE_PAD.0 / super::ACT_RESERVE_PAD.1 + row,
            "reserve must be the per-row model times the pad, plus the logits row"
        );
        assert_eq!(got, 703_332_352);
        // No other fixed term: halving the rows must halve the reserve above the logits row, which
        // a constant would floor.
        let half = super::dense_act_reserve_at(&cfg, ctx, 64);
        assert_eq!(
            (half - row) * 2,
            got - row,
            "the reserve above the logits row is purely per-row"
        );
    }

    /// The score term stops at what one chunk's tile can allocate: 1024 rows of a 16-head model at
    /// a 131,072-token context would be 8.6 GB at 4 bytes a score, past the largest binding
    /// (`NONFA_TILE_BIND_CAP`), so the reserve prices the binding and not the tile.
    #[test]
    fn act_reserve_caps_the_score_tile_at_one_binding() {
        let cfg = Config {
            n_head: 16,
            head_dim: 256,
            n_embd: 4096,
            n_ff: 12288,
            vocab: 32_000,
            ..Default::default()
        };
        let (ctx, ubatch) = (131_072usize, 1024usize);
        let rows: u64 = 1024;
        let attn_pv: u64 = 32 * 16 * 256;
        let per_row = 12 * 12288 + 96 * 4096 + attn_pv;
        let row = 32_000 * 4;
        let pad = |x: u64| x * super::ACT_RESERVE_PAD.0 / super::ACT_RESERVE_PAD.1;
        let uncapped = 4 * 16 * ctx as u64;
        assert!(rows * uncapped > super::NONFA_TILE_BIND_CAP);
        let got = super::dense_act_reserve_at(&cfg, ctx, ubatch);
        assert_eq!(
            got,
            pad(rows * (per_row + super::NONFA_TILE_BIND_CAP / rows)) + row
        );
        // Below the cap the tile is priced whole, as the measured-model test pins.
        let shallow = super::dense_act_reserve_at(&cfg, 32_768, ubatch);
        assert_eq!(shallow, pad(rows * (per_row + 4 * 16 * 32_768)) + row);
    }

    /// The ladder is ONE list. Both readers — `vulkan_moe_binder`'s residency /
    /// streaming sweeps and `kv_fit_ctx_for` — call [`super::ubatch_candidates`], so a rung added
    /// or removed cannot reach one and miss the other. This pins its shape, including the two
    /// rules that are easy to lose in a refactor: the current height leads, and a user-pinned
    /// `INFR_UBATCH` collapses the list to that one height.
    #[test]
    fn dense_ubatch_ladder_is_the_only_one() {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        assert_eq!(super::DENSE_UBATCH_LADDER, [512, 256, 128]);
        let unset = EngineConfig::default();
        assert_eq!(super::ubatch_rows(&unset), 1024);
        assert_eq!(super::ubatch_candidates(&unset), vec![1024, 512, 256, 128]);

        // Rungs at or above the current height are filtered out — a SHRINK ladder must never
        // raise an integrated GPU past its watchdog-safe default.
        let pinned = |rows: usize| EngineConfig {
            device: infr_core::config::DeviceCfg {
                ubatch: Some(rows),
                ubatch_specified: true,
                ..Default::default()
            },
            ..Default::default()
        };
        assert_eq!(super::ubatch_candidates(&pinned(256)), vec![256]);
        assert_eq!(super::ubatch_candidates(&pinned(2048)), vec![2048]);
    }

    /// **Drift guard.** Every VRAM budget in this file — the residency predicate, the
    /// streaming budget, the MoE expert budget — must be taken against the ALLOCATOR's ceiling
    /// (`VramInfo::alloc_room` = free minus the guard headroom the snapshot carries), never the raw
    /// free figure. The placement sweeps used to compare against `vram.available`, so they could
    /// declare a model resident, or hand a pager an arena, past anything `check_vram_budget` will
    /// ever allocate — which surfaces as a failed activation alloc mid-prefill.
    ///
    /// Each assertion below is placed ONE BYTE either side of the ceiling, so restoring any
    /// `vram.available` comparison flips it: the raw figure accepts every "must not" case here.
    #[test]
    fn budgets_agree_with_the_allocator_ceiling() {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let vram = xtx(XTX_FREE);
        assert_eq!(vram.alloc_room(), xtx_room());
        assert_eq!(
            vram.available - vram.alloc_room(),
            vram.guard_headroom,
            "the ceiling is the free figure minus the guard headroom"
        );

        let cfg = gemma3_12b();
        let ec = EngineConfig::default();
        let (ctx, ub) = (32768usize, 256usize);
        let f16 = (DType::F16, DType::F16);
        // Weights that make a resident session land EXACTLY on the ceiling (KV + reserve priced
        // from the shared primitives, weights = whatever is left of the ceiling).
        let kv_and_act =
            super::dense_resident_need(&cfg, 0, ctx, true, ub, super::KvAlign::NONE, f16.0, f16.1);
        let exact = xtx_room() - kv_and_act;
        let fits = |w: u64| {
            super::dense_placement_fits(
                &cfg,
                &ec,
                w,
                &vram,
                ctx,
                ub,
                super::KvAlign::NONE,
                f16.0,
                f16.1,
            )
        };
        assert!(
            fits(exact),
            "a session that exactly fills the ceiling is resident"
        );
        assert!(
            !fits(exact + 1),
            "one byte PAST the guard's ceiling must not be placed resident"
        );
        assert!(
            exact + 1 + kv_and_act <= vram.available,
            "…and that byte is one the raw free figure would have accepted, which is the bug"
        );

        // Streaming budget: exhausted at the ceiling, and it never offers the guard's headroom.
        // A streamed session also prefills layer-major, whose whole-prompt residual stream is
        // allocated AFTER the arenas out of the same VRAM — so the budget holds that back, beside
        // the upload staging and the post-load re-clamp's reserve.
        let lm = super::layer_major_act_bytes(&cfg, ctx, ub);
        assert!(
            lm > 0,
            "the layer-major term must be a real subtraction here"
        );
        let staging = 16 << 20;
        let reserve = super::POST_KV_DEVICE_RESERVE;
        let budget = |w: u64| {
            super::dense_stream_budget_at(
                &cfg,
                &ec,
                w,
                staging,
                &vram,
                ctx,
                ub,
                super::KvAlign::NONE,
                f16.0,
                f16.1,
            )
        };
        assert_eq!(
            budget(exact),
            0,
            "nothing left to stream into at the ceiling"
        );
        assert_eq!(
            budget(exact - (1 << 30)),
            super::net_of_preload_weight_overhead(
                (1 << 30) - lm - staging - reserve,
                infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP
            ),
            "and it is exactly the room below the ceiling less the residual stream, the upload \
             staging and the re-clamp's reserve, net of the pre-load weight/driver overhead, not \
             the free figure"
        );
        // Forcing chunk-major back on gives those bytes to the arena, which is the knob's point.
        let chunk_major = EngineConfig {
            paging: infr_core::config::PagingCfg {
                layer_major: Some(false),
                ..ec.paging.clone()
            },
            ..ec.clone()
        };
        assert_eq!(
            super::dense_stream_budget_at(
                &cfg,
                &chunk_major,
                exact - (1 << 30),
                staging,
                &vram,
                ctx,
                ub,
                super::KvAlign::NONE,
                f16.0,
                f16.1
            ),
            super::net_of_preload_weight_overhead(
                (1 << 30) - staging - reserve,
                infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP
            ),
            "paging.layer_major = false takes the residual-stream reserve back off the budget"
        );

        // MoE expert placement: same ceiling, minus the resident weights, the staging ring, the
        // post-load re-clamp's reserve and the activation reserve it is handed, net of the
        // pre-load weight/driver overhead.
        let act = 1 << 30;
        let held = super::POST_KV_DEVICE_RESERVE;
        assert_eq!(
            super::moe_expert_budget(&vram, 0, 0, 0, act),
            Some(super::net_of_preload_weight_overhead(
                xtx_room() - held - act,
                infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP
            ))
        );
        assert_eq!(
            super::moe_expert_budget(&vram, 0, 1 << 20, 0, act),
            Some(super::net_of_preload_weight_overhead(
                xtx_room() - held - (1 << 20) - act,
                infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP
            )),
            "the upload staging is held back beside the weights"
        );
        assert_eq!(
            super::moe_expert_budget(&vram, xtx_room() - held, 0, 0, act),
            Some(0)
        );
        assert_eq!(
            super::moe_expert_budget(&vram, xtx_room() - held + 1, 0, 0, act),
            None,
            "a resident half past the ceiling (staging and reserve included) is a hard error, \
             not a 256 MiB overdraft"
        );
        assert!(
            xtx_room() < vram.available,
            "…again a case the raw free figure would have waved through"
        );
    }

    /// An MoE model's expert budget holds back the model's own activation reserve. A model of a
    /// few MB keeps its experts resident in the room a 2 GiB card has left, where a fixed 2 GiB
    /// held back nothing for them; a large model's reserve (Llama 4 Scout's shape) still covers
    /// more than its pager placement is known to need; and ERNIE-4.5-21B-A3B at a 32K context
    /// holds back less than the fixed 2 GiB did. The shapes are the models' published configs, as
    /// infr reads them (`feed_forward_length` into `n_ff`).
    #[test]
    fn an_moe_model_holds_back_its_own_activation_reserve() {
        const GIB: u64 = 1 << 30;
        const FIXED: u64 = 2 * GIB;
        // The NVIDIA MX550's free figure at a session's first load, and heap 0's size (the budget
        // reads only the free figure).
        let mx550 = infr_vulkan::VramInfo {
            total: 2_147_483_648,
            available: 1_819_869_184,
            live: true,
            uma: false,
            limited_from: None,
            ..Default::default()
        };
        let tiny = Config {
            n_layer: 2,
            n_head: 4,
            head_dim: 16,
            n_embd: 64,
            n_ff: 128,
            moe: Some(test_moe(64, 2, 128)),
            ..Default::default()
        };
        let (dense, kv, experts) = (2_511_936u64, 262_144u64, 6_291_456u64);
        let act = super::dense_act_reserve_at(&tiny, 214, 1024);
        let budget =
            super::moe_expert_budget(&mx550, dense, 0, kv, act).expect("resident half fits");
        assert!(
            budget >= experts,
            "budget {budget} < the experts' {experts}"
        );
        assert_eq!(
            super::moe_expert_budget(&mx550, dense, 0, kv, FIXED),
            Some(0)
        );

        // Llama 4 Scout 17B-16E: hidden 5120, FFN 16384, expert FFN 8192, 40 heads of 128, one
        // expert used. Its pager placement is known to need more than 512 MiB.
        let scout = Config {
            n_head: 40,
            head_dim: 128,
            n_embd: 5120,
            n_ff: 16384,
            moe: Some(test_moe(16, 1, 8192)),
            ..Default::default()
        };
        let scout_act = super::dense_act_reserve_at(&scout, 32768, 1024);
        assert!(scout_act >= GIB, "Scout's reserve {scout_act}");

        // ERNIE-4.5-21B-A3B: hidden 2560, FFN 12288, expert FFN 1536, 20 heads of 128, 6 used.
        let ernie = Config {
            n_head: 20,
            head_dim: 128,
            n_embd: 2560,
            n_ff: 12288,
            moe: Some(test_moe(64, 6, 1536)),
            ..Default::default()
        };
        let ernie_act = super::dense_act_reserve_at(&ernie, 32768, 1024);
        assert!(ernie_act < FIXED, "ERNIE-21B's reserve {ernie_act}");
    }

    /// The start-up VRAM wait stops at the FIRST reading whose placement decision improves, and
    /// returns THAT reading — not the stale first one and not the last read. Three reads, two
    /// sleeps: the bound is up to a second away and must not be waited out.
    #[test]
    fn a_settling_vram_read_stops_at_the_first_improving_reading() {
        let stale = xtx(XTX_FREE - (16 << 30));
        let clearer = xtx(XTX_FREE - (8 << 30));
        let clear = xtx(XTX_FREE);
        // A fourth entry no run may reach: reading past the improvement fails the script.
        let script = [stale, clearer, clear, xtx(0)];
        let (mut i, mut sleeps) = (0usize, 0usize);
        let (got, reads) = super::settle_vram_reading(
            || {
                let v = script[i];
                i += 1;
                v
            },
            |v| v.available >= XTX_FREE - (1 << 30),
            || sleeps += 1,
        );
        assert_eq!(reads, 3, "stops at the first improvement, not at the bound");
        assert_eq!(sleeps, 2, "one sleep between each pair of reads");
        assert_eq!(
            got.available, clear.available,
            "the improved reading is the one the decision uses"
        );
    }

    /// With nothing improving, the wait ends at exactly the bound's read count and hands back the
    /// LAST reading: the run then pages (or refuses) on what the device actually has, exactly as it
    /// would without the wait.
    #[test]
    fn a_settling_vram_read_gives_up_at_the_bound_with_the_last_reading() {
        let mut reads_made = 0usize;
        let mut sleeps = 0usize;
        let (got, reads) = super::settle_vram_reading(
            || {
                reads_made += 1;
                xtx(XTX_FREE - (reads_made as u64) * (1 << 20))
            },
            |_| false,
            || sleeps += 1,
        );
        let bound = super::vram_settle_reads();
        assert_eq!(reads, bound);
        assert_eq!(reads_made, bound, "every read the bound allows was made");
        assert_eq!(sleeps, bound - 1, "…and one sleep between each pair");
        assert_eq!(
            got.available,
            XTX_FREE - (bound as u64) * (1 << 20),
            "the last reading is what the decision uses"
        );
    }

    /// The bench's `experts paged N/M` counts EXPERT layers, read off the file: a dense lead is not
    /// one, a layer whose `_exps` tensor is not a weight bank is not one, and a dense model has
    /// none. `cfg.n_layer` would count the dense lead too.
    #[test]
    fn the_expert_layer_count_skips_dense_layers() {
        use infr_testkit::gguf::{Fill, SyntheticModel, TempGguf, TensorSpec};
        let tensor = |name: &str| TensorSpec::new(name, vec![2, 2], Fill::Rand(0.1));
        let g = TempGguf::write(
            "moe-expert-layers",
            &SyntheticModel {
                meta: vec![],
                tensors: vec![
                    // Layer 0 is the dense lead: no `_exps` bank.
                    tensor("blk.0.ffn_gate.weight"),
                    // Split banks and a fused one on layer 2 both count once per layer.
                    tensor("blk.1.ffn_gate_exps.weight"),
                    tensor("blk.1.ffn_up_exps.weight"),
                    tensor("blk.1.ffn_down_exps.weight"),
                    tensor("blk.2.ffn_gate_up_exps.weight"),
                    tensor("blk.3.ffn_down_exps.weight"),
                    // Carries `_exps` but is not an expert weight bank.
                    tensor("blk.3.ffn_gate_inp_exps.weight"),
                ],
            },
        );
        let g = Gguf::open(g.path()).expect("open the fixture");
        let cfg = Config {
            n_layer: 4,
            n_layer_dense_lead: 1,
            moe: Some(test_moe(4, 1, 8)),
            ..Default::default()
        };
        assert_eq!(super::moe_expert_layers(&g, &cfg), 3);
        assert_eq!(
            super::moe_expert_layers(
                &g,
                &Config {
                    moe: None,
                    ..cfg.clone()
                }
            ),
            0,
            "a dense model has no expert layers"
        );
    }

    /// A reading that already decides the placement costs exactly one read and no sleep — the
    /// reason arming the wait only on a short reading is acceptable.
    #[test]
    fn a_healthy_vram_reading_costs_one_read_and_no_sleep() {
        let mut reads = 0usize;
        let mut sleeps = 0usize;
        let (got, n) = super::settle_vram_reading(
            || {
                reads += 1;
                xtx(XTX_FREE)
            },
            |_| true,
            || sleeps += 1,
        );
        assert_eq!(n, 1, "a healthy first reading is the whole wait");
        assert_eq!(reads, 1);
        assert_eq!(sleeps, 0);
        assert_eq!(got.available, XTX_FREE);
    }

    /// Plan 14 Q's promotion boundary is exact: the room freed since load must cover the layer's
    /// banks, the observed activation peak AND the slack, at the byte. Demanding one more layer's
    /// banks would fail the exact case; omitting them would fail the one-byte-short case (it would
    /// promote there); a strict comparison would fail the exact case too.
    #[test]
    fn a_promotion_needs_the_exact_room_for_banks_peak_and_slack() {
        let (banks, peak, slack) = (700u64, 200u64, 64u64);
        assert_eq!(
            super::next_promotable(banks + peak + slack, &[banks], peak, slack),
            Some(0),
            "at the exact byte the layer fits"
        );
        assert_eq!(
            super::next_promotable(banks + peak + slack - 1, &[banks], peak, slack),
            None,
            "one byte short declines — a sum without the layer's banks would promote here"
        );
        assert_eq!(
            super::next_promotable(banks + peak + slack, &[banks + 1, banks], peak, slack),
            Some(1),
            "a layer too big for the room is skipped, not blocking a later one"
        );
    }

    /// Two qualifying room readings a named interval apart, and only the second may promote: a
    /// one-off figure (another process freeing and re-taking memory) must not cost the next
    /// forward its room. A reading that never qualifies costs one read and no wait.
    #[test]
    fn a_promotion_waits_for_a_second_qualifying_reading() {
        let banks = [10u64];
        let mut sleeps = 0usize;
        let mut reads = [100u64, 100].into_iter();
        let got = super::confirm_promotion(
            || reads.next().expect("two readings"),
            |room| super::next_promotable(room, &banks, 0, 0),
            || sleeps += 1,
        );
        assert_eq!(got, Some(0), "the confirmed reading promotes the layer");
        assert_eq!(sleeps, 1, "the second reading is one named interval later");

        let mut sleeps = 0usize;
        let mut reads = [100u64, 1].into_iter();
        let got = super::confirm_promotion(
            || reads.next().expect("two readings"),
            |room| super::next_promotable(room, &banks, 0, 0),
            || sleeps += 1,
        );
        assert_eq!(
            got, None,
            "a room that dropped before the second reading promotes nothing"
        );
        assert_eq!(sleeps, 1, "the second reading is still taken");

        let mut sleeps = 0usize;
        let got = super::confirm_promotion(
            || 1u64,
            |room| super::next_promotable(room, &banks, 0, 0),
            || sleeps += 1,
        );
        assert_eq!(got, None);
        assert_eq!(sleeps, 0, "no qualifying reading, no wait");
    }

    /// A refused allocation backs the policy off instead of asking on every safe point, and asks
    /// again once the named retry interval has run out.
    #[test]
    fn a_refused_promotion_backs_off_instead_of_retrying() {
        let now = std::time::Instant::now();
        let mut promo =
            super::MoePromotion::new(1, false, true, false, Some(1 << 30)).expect("armed");
        assert!(promo.may_ask(now), "armed with no refusal on record");
        promo.refused(now);
        assert!(
            !promo.may_ask(now + std::time::Duration::from_millis(1)),
            "a refused allocation must not be retried on the next safe point"
        );
        assert!(
            promo.may_ask(now + super::MOE_PROMOTE_RETRY),
            "…but the policy asks again once the backoff has run out"
        );
    }

    /// The three disarms plus the two shapes that leave nothing to promote: unified memory, no live
    /// VRAM budget, an explicit `paging.cache`, no paged layer, and no room figure.
    #[test]
    fn a_promotion_is_disarmed_on_uma_without_a_live_budget_and_under_an_explicit_cache() {
        let room = Some(1u64 << 30);
        assert!(
            super::MoePromotion::new(4, false, true, false, room).is_some(),
            "paged, discrete, live budget, automatic placement: armed"
        );
        assert!(
            super::MoePromotion::new(4, true, true, false, room).is_none(),
            "unified memory has no separate VRAM to promote into"
        );
        assert!(
            super::MoePromotion::new(4, false, false, false, room).is_none(),
            "no live budget: no delta to measure"
        );
        assert!(
            super::MoePromotion::new(4, false, true, true, room).is_none(),
            "an explicit paging.cache pins paging"
        );
        assert!(
            super::MoePromotion::new(0, false, true, false, room).is_none(),
            "nothing is paged"
        );
        assert!(
            super::MoePromotion::new(4, false, true, false, None).is_none(),
            "the backend reports no allocatable room"
        );
    }

    /// The planner prices the DELTA above the load baseline, never the raw room: a free that
    /// happened before the load finished is not spent again, and the first paged layer is the one
    /// selected.
    #[test]
    fn a_promotion_plans_from_room_freed_since_load() {
        let layer = |layer: usize, bytes: u64| PagedMoeLayer {
            layer,
            buf_ids: vec![layer + 1],
            bytes,
        };
        let now = std::time::Instant::now();

        let mut promo =
            super::MoePromotion::new(2, false, true, false, Some(1 << 30)).expect("armed");
        let mut reads = [3u64 << 30, 3 << 30].into_iter();
        let mut sleeps = 0usize;
        let picked = super::plan_promotion(
            &mut promo,
            now,
            || reads.next(),
            Some(0),
            vec![layer(3, 300 << 20), layer(7, 300 << 20)],
            || sleeps += 1,
        )
        .expect("2 GB above the baseline holds a layer");
        assert_eq!(picked.layer, 3, "the first paged layer, in layer order");
        assert_eq!(
            picked.buf_ids,
            vec![4],
            "its registered identities, unchanged"
        );
        assert_eq!(sleeps, 1, "the second reading confirmed it");

        let mut promo =
            super::MoePromotion::new(2, false, true, false, Some(1 << 30)).expect("armed");
        let mut sleeps = 0usize;
        assert!(
            super::plan_promotion(
                &mut promo,
                now,
                || Some(900 << 20),
                Some(0),
                vec![layer(3, 1 << 20)],
                || sleeps += 1,
            )
            .is_none(),
            "room below the load baseline is not room freed since load"
        );
        assert_eq!(sleeps, 0);
    }

    /// The policy never goes back over a promoted layer: the backend removes it from the live set,
    /// so the same room selects the next paged layer, and the load baseline is never re-based
    /// (there is no demotion path at all).
    #[test]
    fn the_promotion_policy_never_goes_back_over_a_promoted_layer() {
        let layer = |layer: usize| PagedMoeLayer {
            layer,
            buf_ids: vec![layer],
            bytes: 1 << 20,
        };
        let now = std::time::Instant::now();
        let mut promo = super::MoePromotion::new(2, false, true, false, Some(0)).expect("armed");
        let mut reads = [128u64 << 20, 128 << 20].into_iter();
        let first = super::plan_promotion(
            &mut promo,
            now,
            || reads.next(),
            Some(0),
            vec![layer(2), layer(5)],
            || {},
        )
        .expect("the first layer fits");
        assert_eq!(first.layer, 2);
        // The backend's live paged set after that promotion: layer 2 is gone.
        let mut reads = [128u64 << 20, 128 << 20].into_iter();
        let second = super::plan_promotion(
            &mut promo,
            now,
            || reads.next(),
            Some(0),
            vec![layer(5)],
            || {},
        )
        .expect("the next layer fits");
        assert_eq!(
            second.layer, 5,
            "the next un-promoted layer, never the promoted one again"
        );
        assert_eq!(promo.baseline, 0, "the load baseline is never re-based");
    }

    /// An MoE model whose activation reserve grows with the context (head dim 256: score tiles)
    /// keeps its experts resident at a shorter prefill chunk where the tallest chunk would page
    /// them, the walk the dense placement makes; and with no room at any chunk there is no rung.
    #[test]
    fn an_moe_model_takes_a_shorter_chunk_to_keep_its_experts_resident() {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let cfg = Config {
            n_layer: 30,
            n_head: 16,
            n_kv: 8,
            head_dim: 256,
            n_embd: 2816,
            n_ff: 2112,
            moe: Some(test_moe(128, 8, 704)),
            ..Default::default()
        };
        let ec = EngineConfig::default();
        let ctx = 131072;
        let align = super::KvAlign::NONE;
        let rungs = super::ubatch_candidates(&ec);
        let (tall, short) = (rungs[0], *rungs.last().unwrap());
        let (dense, experts) = (2 * (1u64 << 30), 12 * (1u64 << 30));
        let need = |ub| {
            let (kv, act) = super::moe_kv_and_act_at(&cfg, &ec, ctx, ub, align);
            dense
                + kv
                + act
                + super::with_preload_weight_overhead(
                    experts,
                    infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP,
                )
        };
        assert!(
            need(short) < need(tall),
            "the reserve shrinks with the chunk"
        );
        // A card whose room the shortest chunk fits and the tallest does not, wholly free. The
        // slack covers the allocator guard's headroom and the post-load reserve, both of which
        // the budget holds back (and neither of which `need` counts).
        let card = |free: u64| infr_vulkan::VramInfo {
            total: free,
            available: free,
            live: true,
            uma: false,
            limited_from: None,
            ..Default::default()
        };
        let reserves = card(0);
        let slack = reserves.guard_headroom + reserves.post_kv_reserve;
        let vram = card(need(short) + slack);
        assert!(super::moe_expert_budget(&vram, dense, 0, 0, 0).is_some());
        let rung = super::moe_resident_rung(&cfg, &ec, dense, 0, experts, &vram, ctx, align)
            .expect("a chunk that keeps the experts resident");
        assert!(rung < tall, "rung {rung}");
        let (kv, act) = super::moe_kv_and_act_at(&cfg, &ec, ctx, rung, align);
        assert!(super::moe_expert_budget(&vram, dense, 0, kv, act).unwrap() >= experts);
        // One byte short of the shortest chunk's need: no rung.
        let short_of = card(need(short) + slack - 1);
        assert_eq!(
            super::moe_resident_rung(&cfg, &ec, dense, 0, experts, &short_of, ctx, align),
            None
        );
    }

    /// A forced layer-major prefill holds the whole prompt's residual stream beside the reserve, so
    /// the context fit prices it: the same budget admits a shorter context with it forced than
    /// with the order left to placement, and exactly the context whose cache, reserve and stream
    /// fit.
    #[test]
    fn a_forced_layer_major_prefill_admits_a_shorter_context() {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let cfg = gemma3_12b();
        let free = EngineConfig::default();
        let mut forced = EngineConfig::default();
        forced.paging.layer_major = Some(true);
        let (budget, ub) = (8u64 << 30, 512usize);
        let (k, v) = (DType::F16, DType::F16);
        let align = super::KvAlign::NONE;
        let fit = |ec: &EngineConfig| {
            super::kv_fit_ctx_in_budget(&cfg, ec, budget, &[ub], align, k, v).expect("attention")
        };
        let (unforced, layer_major) = (fit(&free), fit(&forced));
        assert!(layer_major < unforced, "{layer_major} !< {unforced}");
        let ring = super::placement_ring(&cfg, &forced, k, v);
        let need = |ctx| {
            super::kv_bytes_estimate_fmt(&cfg, ctx, ring, ub, align, k, v)
                + super::dense_act_reserve_at(&cfg, ctx, ub)
                + super::layer_major_act_bytes(&cfg, ctx, ub)
        };
        assert!(need(layer_major) <= budget && need(layer_major + 1) > budget);
    }

    /// The context the pre-load fit admits for an MoE model is one at which its placement keeps
    /// the experts resident: both price the activation reserve on the same chunk ladder. The model
    /// is one whose reserve, not its cache, bounds the context: a small cache per token (few
    /// layers, one KV head) and many query heads at head dim 256, whose score tiles grow with the
    /// context; on cards of several sizes.
    #[test]
    fn an_moe_context_the_fit_admits_keeps_its_experts_resident() {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let cfg = Config {
            n_layer: 4,
            n_head: 128,
            n_kv: 1,
            head_dim: 256,
            n_embd: 2816,
            n_ff: 2112,
            moe: Some(test_moe(128, 8, 704)),
            ..Default::default()
        };
        let ec = EngineConfig::default();
        let align = super::KvAlign::NONE;
        let (dense, experts) = (2 * (1u64 << 30), 12 * (1u64 << 30));
        let weights = dense
            + super::with_preload_weight_overhead(experts, infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP)
            + super::POST_KV_DEVICE_RESERVE;
        for gib in [16u64, 20, 24, 32] {
            let free = gib << 30;
            let vram = infr_vulkan::VramInfo {
                total: free,
                available: free,
                live: true,
                uma: false,
                limited_from: None,
                ..Default::default()
            };
            let fit =
                super::kv_fit_ctx_for(&cfg, &ec, weights, &vram, align, DType::F16, DType::F16)
                    .expect("an attention model");
            assert!(fit > 0, "{gib} GiB: nothing fits");
            assert!(
                super::moe_resident_rung(&cfg, &ec, dense, 0, experts, &vram, fit, align).is_some(),
                "{gib} GiB: the fit admits {fit} tokens, at which the placement pages the experts"
            );
        }
    }

    /// Placement's pager grant and the paged default-context fit hold back the same bytes, so a
    /// window the fit admits is one the post-load re-clamp keeps: the grant is exactly the pager's
    /// arenas and upload ring, and the room left after the load is the fit's own KV + activation
    /// budget plus the reserve the re-clamp takes. Before the alignment the grant was everything
    /// left after the resident weights, so it also spent the fit's upload staging and the
    /// re-clamp's reserve, and the re-clamp's budget came up short by both.
    #[test]
    fn the_pager_grant_leaves_the_fitted_context_its_room() {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let cfg = Config {
            n_layer: 4,
            n_head: 8,
            n_kv: 4,
            head_dim: 128,
            n_embd: 512,
            n_ff: 1024,
            moe: Some(test_moe(8, 2, 512)),
            ..Default::default()
        };
        let ec = EngineConfig::default();
        let align = super::KvAlign::NONE;
        let vram = infr_vulkan::VramInfo {
            total: 8 << 30,
            available: 8 << 30,
            live: true,
            uma: false,
            limited_from: None,
            ..Default::default()
        };
        // The bytes a paged MoE placement commits beside its arenas, as `paged_load_held` prices
        // them; the resident arena floor is stated rather than estimated, so the room below is
        // what a load committing exactly these bytes leaves.
        let resident = 1 << 30;
        let staging = 128 << 20;
        let floor = 256 << 20;
        // A pool slot well inside half the ring, as the model this prices has; the ring is
        // `max(ring_bytes, 2 * max_slot)`, and this keeps it at its configured fraction.
        let max_slot = 32 << 20;
        let ring = super::pager_ring_over(floor, ec.paging.ring, max_slot);
        assert!(ring > 0, "the pager's ring is a real holdback");
        let held = resident
            + super::with_preload_weight_overhead(
                floor + ring,
                infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP,
            )
            + staging
            + super::POST_KV_DEVICE_RESERVE;
        let fit = super::kv_fit_ctx_for(&cfg, &ec, held, &vram, align, DType::F16, DType::F16)
            .expect("an attention model");
        assert!(fit >= super::MIN_SESSION_CTX, "a fit of {fit} tokens");
        // The grant placement computes at the window the clamp opened.
        let ub = super::ubatch_rows(&ec);
        let (kv, act) = super::moe_kv_and_act_at(&cfg, &ec, fit, ub, align);
        let grant = super::moe_expert_budget(&vram, resident, staging, kv, act)
            .expect("the resident half fits");
        // The pager spends it: its upload ring first, then arenas down to their floor. A grant
        // smaller than the ring plus the floor leaves the pager at that floor — the fit priced a
        // shorter chunk than the placement's default one, and the re-clamp walks the ladder again.
        let ring_grant = super::pager_ring_bytes(grant, ec.paging.ring, max_slot);
        let pager_total = grant.max(floor + ring_grant);
        // What the re-clamp measures with those resident, less its own reserve.
        let room = vram.alloc_room() - resident - staging - pager_total;
        let budget = room - super::POST_KV_DEVICE_RESERVE;
        let served = super::kv_fit_ctx_in_budget(
            &cfg,
            &ec,
            budget,
            &super::ubatch_candidates(&ec),
            align,
            DType::F16,
            DType::F16,
        )
        .expect("an attention model");
        assert!(
            served >= fit,
            "the fit admitted {fit} tokens, the re-clamp keeps {served}: the pager spent the room \
             the fit reserved for the cache"
        );
    }

    /// A default-context fit for a model whose experts PAGE prices the session's chunk — the one
    /// the paged placement prices ([`super::moe_kv_and_act_at`] at [`super::ubatch_rows`]) — and
    /// not the shortest rung a window can happen to fit at. On a shape whose activation reserve
    /// differs by more than the pager's floor and ring between the shortest rung and the session's
    /// chunk, a fit that walked the ladder admitted a window the grant cannot host.
    #[test]
    fn the_paged_fit_and_the_pager_grant_price_one_chunk() {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let cfg = Config {
            n_layer: 4,
            n_head: 32,
            n_kv: 4,
            head_dim: 192,
            n_embd: 2048,
            n_ff: 4096,
            moe: Some(test_moe(8, 2, 512)),
            ..Default::default()
        };
        let ec = EngineConfig::default();
        let align = super::KvAlign::NONE;
        let vram = infr_vulkan::VramInfo {
            total: 8 << 30,
            available: 8 << 30,
            live: true,
            uma: false,
            limited_from: None,
            ..Default::default()
        };
        let ub = super::ubatch_rows(&ec);
        let short = *super::ubatch_candidates(&ec).last().expect("a ladder");
        assert_eq!(super::paged_fit_candidates(&ec), vec![ub], "one chunk");
        assert!(short < ub, "the ladder must be able to disagree");
        // The floor and ring a pager holds back, stated rather than estimated, as in the
        // `the_pager_grant_leaves_the_fitted_context_its_room` test beside.
        let floor = 256 << 20;
        let max_slot = 32 << 20;
        let staging = 128 << 20;
        let driver = super::POST_KV_DEVICE_RESERVE;
        let ring = super::pager_ring_over(floor, ec.paging.ring, max_slot);
        // A room that holds the minimum window at the session's chunk and not one token more.
        let (kv, act) = super::moe_kv_and_act_at(&cfg, &ec, super::MIN_SESSION_CTX, ub, align);
        let held = vram.alloc_room() - (kv + act);
        let pager_cost = super::with_preload_weight_overhead(
            floor + ring,
            infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP,
        );
        assert!(
            held > pager_cost + staging + driver,
            "the test's resident half must be a real footprint"
        );
        let resident = held - pager_cost - staging - driver;
        // The fit placement serves: the minimum window, and its grant leaves exactly the floor
        // and ring the fit held back for the pager.
        let fit = super::paged_fit_ctx(&cfg, &ec, held, &vram, align, DType::F16, DType::F16)
            .expect("an attention model");
        assert_eq!(
            fit,
            super::MIN_SESSION_CTX,
            "the fit at the session's chunk"
        );
        let grant = super::moe_expert_budget(&vram, resident, staging, kv, act)
            .expect("the resident half fits");
        assert_eq!(
            grant,
            floor + ring,
            "the fit and the grant must price one chunk"
        );
        // What the ladder acceptance used to admit: a far larger window, whose grant at the
        // session's chunk is below the floor — the pager would take more than the fit left.
        let budget = vram.alloc_room().saturating_sub(held);
        let ladder = super::kv_fit_ctx_in_budget(
            &cfg,
            &ec,
            budget,
            &super::ubatch_candidates(&ec),
            align,
            DType::F16,
            DType::F16,
        )
        .expect("an attention model");
        assert!(
            ladder > fit,
            "the shape must make the ladder admit more than the session's chunk does \
             ({ladder} vs {fit})"
        );
        let (kv_l, act_l) = super::moe_kv_and_act_at(&cfg, &ec, ladder, ub, align);
        let grant_l = super::moe_expert_budget(&vram, resident, staging, kv_l, act_l)
            .expect("the ladder window's cache still fits beside the resident half");
        // What the ladder window costs beyond the minimum's: its extra cache and activation. More
        // than the floors the fit left, so the grant at the session's chunk is overdrawn whole.
        let extra = kv_l.saturating_sub(kv) + act_l.saturating_sub(act);
        assert!(
            extra > floor + ring,
            "the ladder fit of {ladder} tokens costs {extra} bytes more than the minimum at the \
             {ub}-row chunk, not more than the {floor}-byte floor + {ring}-byte ring"
        );
        assert_eq!(
            grant_l, 0,
            "the ladder fit of {ladder} tokens grants {grant_l} at the {ub}-row chunk: the \
             {floor}-byte floor + {ring}-byte ring are not covered"
        );
        // The rungs disagree by more than the floors allow: the activation reserve alone, between
        // the shortest rung and the session's chunk, exceeds them at the admitted window.
        let act_short = super::moe_kv_and_act_at(&cfg, &ec, ladder, short, align).1;
        let act_chunk = super::moe_kv_and_act_at(&cfg, &ec, ladder, ub, align).1;
        assert!(
            act_chunk - act_short > floor + ring,
            "the rungs disagree by {} bytes, not more than the {} the floors allow",
            act_chunk - act_short,
            floor + ring
        );
    }

    /// A room sized so the LADDER fit ([`super::kv_fit_ctx_for`], which accepts a window at any
    /// rung of [`super::ubatch_candidates`]) admits a target window holds fewer tokens when the
    /// PAGED fit prices it, wherever the session's chunk is above the ladder's shortest rung: the
    /// paged fit prices only that chunk. That is a discrete-class chunk (1024 rows), where a room
    /// bisected with the ladder fit overstates what the engine's pre-load fit
    /// (`SeamModel::paged_preload_fit`) admits. At an integrated-class chunk (already the
    /// shortest rung) the ladder is that one chunk and the two fits agree.
    #[test]
    fn the_paged_fit_and_a_ladder_fit_disagree_only_above_the_shortest_rung() {
        let cfg = Config {
            n_layer: 4,
            n_head: 32,
            n_kv: 4,
            head_dim: 192,
            n_embd: 2048,
            n_ff: 4096,
            moe: Some(test_moe(8, 2, 512)),
            ..Default::default()
        };
        let ec = EngineConfig::default();
        let align = super::KvAlign::NONE;
        let held = 1u64 << 30;
        let target = 2 * super::MIN_SESSION_CTX;
        // The room at which the ladder fit first admits the target, and the paged fit there, under
        // pins for a backend reporting `caps`.
        let rooms = |caps: infr_core::backend::Capabilities| {
            let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::for_caps(&caps)));
            let vram_with = |room: u64| infr_vulkan::VramInfo {
                total: room,
                available: room,
                live: false,
                uma: false,
                limited_from: None,
                ..Default::default()
            };
            let ladder = |room: u64| {
                super::kv_fit_ctx_for(
                    &cfg,
                    &ec,
                    held,
                    &vram_with(room),
                    align,
                    DType::F16,
                    DType::F16,
                )
                .expect("an attention model")
            };
            let paged = |room: u64| {
                super::paged_fit_ctx(
                    &cfg,
                    &ec,
                    held,
                    &vram_with(room),
                    align,
                    DType::F16,
                    DType::F16,
                )
                .expect("an attention model")
            };
            // The fit is monotone in the room, so bisect it.
            let (mut lo, mut hi) = (held, 64u64 << 30);
            assert!(
                ladder(lo) < target && ladder(hi) >= target,
                "the ladder fit never reaches {target} tokens: {} .. {}",
                ladder(lo),
                ladder(hi)
            );
            while hi - lo > (1 << 20) {
                let mid = lo + (hi - lo) / 2;
                if ladder(mid) >= target {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            (super::ubatch_rows(&ec), ladder(hi), paged(hi))
        };

        let (rows, ladder, paged) = rooms(infr_core::backend::Capabilities::default());
        assert_eq!(rows, 1024, "a discrete GPU's chunk");
        assert!(
            paged < target && ladder >= target,
            "at {rows} rows the ladder fit admits {ladder} tokens and the paged fit {paged}, \
             which must be fewer than {target}"
        );

        let igpu = infr_core::backend::Capabilities {
            integrated: true,
            compute_units: 2,
            ..Default::default()
        };
        let (rows, ladder, paged) = rooms(igpu);
        assert_eq!(
            rows,
            *super::DENSE_UBATCH_LADDER.last().expect("a ladder"),
            "an integrated GPU's chunk is the shortest rung"
        );
        assert_eq!(ladder, paged, "at {rows} rows the two fits price one chunk");
    }

    /// The streamed fit's rung is the chunk its grant prices. With a room that holds a window at
    /// the shortest rung but not at the session's chunk, the fit must report that rung
    /// ([`super::dense_stream_fit_rung`], pinned by `streamed_preload_fit`) — pricing the chunk
    /// without the pin leaves the arenas below their floor.
    #[test]
    fn the_streamed_fit_pins_the_chunk_its_grant_prices() {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let cfg = Config {
            n_layer: 4,
            n_head: 32,
            n_kv: 4,
            head_dim: 128,
            n_embd: 2048,
            n_ff: 1024,
            ..Default::default()
        };
        let ec = EngineConfig::default();
        let align = super::KvAlign::NONE;
        let vram = infr_vulkan::VramInfo {
            total: 5 << 30,
            available: 5 << 30,
            live: true,
            uma: false,
            limited_from: None,
            ..Default::default()
        };
        let ub = super::ubatch_rows(&ec);
        let short = *super::ubatch_candidates(&ec).last().expect("a ladder");
        assert!(short < ub, "the ladder must be able to disagree");
        // One streamable pool: its floor is two of its slots and its ring is the pager's 256 MiB.
        let pools = vec![(DType::F16, 4 << 20, 8)];
        let floor = super::dense_stream_floor(&pools);
        let max_slot = super::dense_stream_max_slot(&pools);
        let ring = super::pager_ring_over(floor, ec.paging.ring, max_slot);
        let staging = 128 << 20;
        let driver = super::POST_KV_DEVICE_RESERVE;
        // A window's terms at a rung: KV cache + activation reserve + layer-major residual stream.
        let ctx = 4096usize;
        let terms_at = |ubatch: usize| {
            super::kv_bytes_estimate_fmt(
                &cfg,
                ctx,
                super::placement_ring(&cfg, &ec, DType::F16, DType::F16),
                ubatch,
                align,
                DType::F16,
                DType::F16,
            ) + super::dense_act_reserve_at(&cfg, ctx, ubatch)
                + super::stream_layer_major_bytes(&cfg, &ec, ctx, ubatch)
        };
        let (req_short, req_chunk) = (terms_at(short), terms_at(ub));
        assert!(
            req_chunk - req_short > floor + ring,
            "the rungs must disagree by more than the {floor}-byte floor + {ring}-byte ring \
             ({req_chunk} vs {req_short})"
        );
        // The room the fit leaves is exactly what the shortest rung needs, no more.
        let held = vram.alloc_room() - req_short;
        let stream_cost = super::with_preload_weight_overhead(
            floor + ring,
            infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP,
        );
        assert!(
            held > stream_cost + staging + driver,
            "the test's resident half must be a real footprint"
        );
        let resident = held - stream_cost - staging - driver;
        let fit =
            super::dense_stream_fit_ctx(&cfg, &ec, held, &vram, align, DType::F16, DType::F16)
                .expect("an attention model");
        assert_eq!(
            fit, ctx,
            "the window fits at the shortest rung, and only there"
        );
        let rung = super::dense_stream_fit_rung(
            &cfg,
            &ec,
            held,
            fit,
            &vram,
            align,
            DType::F16,
            DType::F16,
        )
        .expect("the fit holds at a rung");
        assert_eq!(rung, short, "the fit's own rung");
        // Pricing that rung leaves exactly the floor and the ring the fit held back.
        let grant = super::dense_stream_budget_at(
            &cfg,
            &ec,
            resident,
            staging,
            &vram,
            fit,
            rung,
            align,
            DType::F16,
            DType::F16,
        );
        assert_eq!(grant, floor + ring, "the grant at the fit's rung");
        let ring_grant = super::pager_ring_bytes(grant, ec.paging.ring, max_slot);
        assert_eq!(grant - ring_grant, floor, "the arenas keep their floor");
        // Pricing the session's chunk instead — what placement would price without the pin —
        // overdraws the grant whole: the fit's floors less the chunk's extra activation, which
        // saturates to nothing.
        let chunk_grant = super::dense_stream_budget_at(
            &cfg,
            &ec,
            resident,
            staging,
            &vram,
            fit,
            ub,
            align,
            DType::F16,
            DType::F16,
        );
        assert_eq!(
            chunk_grant, 0,
            "pricing the {ub}-row chunk grants {chunk_grant}, not nothing against the \
             {floor}-byte floor + {ring}-byte ring"
        );
    }

    /// [`super::pin_streamed_fit_rung`] pins the rung of the window the session SERVES, not of the
    /// raw fit: when the fit holds more than `want`, [`super::post_load_ctx`] serves `want`, whose
    /// room admits a TALLER rung. Pinning the raw fit's shorter rung (often the 128-row floor)
    /// would pin away the streaming sweep's own choice and cost prefill throughput. The pin is the
    /// assertion's own state, so deleting it or passing the raw `fit` fails this test.
    #[test]
    fn the_streamed_fit_pins_the_served_windows_rung() {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let cfg = Config {
            n_layer: 4,
            n_head: 32,
            n_kv: 4,
            head_dim: 128,
            n_embd: 2048,
            n_ff: 1024,
            ..Default::default()
        };
        let ec = EngineConfig::default();
        let align = super::KvAlign::NONE;
        let vram = infr_vulkan::VramInfo {
            total: 5 << 30,
            available: 5 << 30,
            live: true,
            uma: false,
            limited_from: None,
            ..Default::default()
        };
        let ub = super::ubatch_rows(&ec);
        assert_eq!(ub, 1024, "the default chunk");
        let terms_at = |ctx: usize, ubatch: usize| {
            super::kv_bytes_estimate_fmt(
                &cfg,
                ctx,
                super::placement_ring(&cfg, &ec, DType::F16, DType::F16),
                ubatch,
                align,
                DType::F16,
                DType::F16,
            ) + super::dense_act_reserve_at(&cfg, ctx, ubatch)
                + super::stream_layer_major_bytes(&cfg, &ec, ctx, ubatch)
        };
        // A room that holds `want` at 512 rows and not at the session's chunk, and a fit above
        // `want` that only holds at a shorter rung still.
        let (want, fit) = (2048usize, 4096usize);
        assert!(fit > want, "the shape must make the fit exceed the window");
        let held = vram.alloc_room() - terms_at(want, 512);
        let want_rung = super::dense_stream_fit_rung(
            &cfg,
            &ec,
            held,
            want,
            &vram,
            align,
            DType::F16,
            DType::F16,
        )
        .expect("the served window holds at a rung");
        assert_eq!(want_rung, 512, "the rung the served window admits");
        let fit_rung = super::dense_stream_fit_rung(
            &cfg,
            &ec,
            held,
            fit,
            &vram,
            align,
            DType::F16,
            DType::F16,
        )
        .expect("the fit holds at a shorter rung");
        assert!(
            fit_rung < want_rung,
            "the shape must make the rungs disagree ({fit_rung} vs {want_rung})"
        );
        assert_ne!(
            want_rung, ub,
            "the pinned rung must differ from the default, or a deleted pin would pass"
        );
        assert_eq!(
            super::pin_streamed_fit_rung(
                &cfg,
                &ec,
                held,
                fit,
                want,
                &vram,
                align,
                DType::F16,
                DType::F16,
            ),
            Some(want_rung),
            "the served window's rung, not the raw fit's {fit_rung}"
        );
        assert_eq!(
            super::ubatch_rows(&ec),
            want_rung,
            "the served window's rung is the one pinned"
        );
    }

    /// The split the pre-load spill check runs prices the footprint the refusal retake took, and
    /// the reserve the way the re-clamp prices it: a load whose layers stream holds the
    /// layer-major residual stream back, so the same device room seats less of the cache in VRAM.
    /// A window whose streamed footprint leaves it wholly in VRAM is admitted; the resident
    /// footprint (what the check used to price for every model) spills the whole cache to the host
    /// and is refused, and so is a streamed footprint that leaves too little.
    ///
    /// This drives `spill_split_held` and `refuse_unhostable_kv` directly, so it guards the split's
    /// `held`/`streamed` arithmetic and NOT the wiring in `SeamModel::preload_spill_split`, which
    /// needs a `SeamModel` and a backend to reach.
    #[test]
    fn a_spills_split_prices_the_retake_footprint() {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let cfg = Config {
            n_layer: 4,
            n_head: 8,
            n_kv: 4,
            head_dim: 128,
            n_embd: 512,
            n_ff: 1024,
            ..Default::default()
        };
        let mut ec = EngineConfig::default();
        ec.kv.overflow = true;
        let align = super::KvAlign::NONE;
        let ctx = 4096usize;
        let ub = super::spill_ubatch(&ec);
        let cache = super::kv_bytes_estimate_fmt(
            &cfg,
            ctx,
            super::placement_ring(&cfg, &ec, DType::F16, DType::F16),
            ub,
            align,
            DType::F16,
            DType::F16,
        );
        assert_eq!(cache, 32 << 20, "4 layers x 2 sides x 4096 rows x 512 x 2B");
        let reserve_streamed =
            super::kv_spill_reserve(&cfg, &ec, ctx, ub, true, super::POST_KV_DEVICE_RESERVE);
        let reserve_resident =
            super::kv_spill_reserve(&cfg, &ec, ctx, ub, false, super::POST_KV_DEVICE_RESERVE);
        assert_eq!(
            reserve_streamed - reserve_resident,
            super::stream_layer_major_bytes(&cfg, &ec, ctx, ub),
            "the streamed reserve holds the layer-major prefill back, as the re-clamp does"
        );
        let room = 512 << 20;
        let host_free = Some(64 << 20);
        let split = |weights: u64, streamed: bool| {
            super::spill_split_held(
                &cfg,
                &ec,
                ctx,
                1,
                align,
                DType::F16,
                DType::F16,
                room,
                weights,
                0,
                streamed,
                super::POST_KV_DEVICE_RESERVE,
            )
        };
        let admit = |s: super::KvSplit| {
            super::refuse_unhostable_kv(ctx, s, host_free, 0, DType::F16, DType::F16)
        };
        // The streamed footprint leaves room for the whole cache in VRAM: admitted.
        let streamed = split(128 << 20, true);
        assert_eq!(
            streamed.vram, cache,
            "the streamed footprint seats the whole cache"
        );
        assert_eq!(streamed.host, 0, "nothing spills to the host");
        admit(streamed).expect("the streamed footprint's spill fits the host");
        // The resident footprint, which the check used to price regardless: the room is gone and
        // the whole cache spills — more than the 64 MiB host can spare.
        let resident = split(room - (16 << 20), false);
        assert_eq!(resident.vram, 0, "the resident footprint leaves no room");
        assert_eq!(resident.host, cache, "the whole cache spills");
        admit(resident).expect_err("a host with no spare bytes cannot seat the spill");
        // A streamed footprint too heavy for its own reserve: 12 MiB of the cache stay in VRAM
        // (the placement keeps one buffer's room free past the reserve, so three of the eight fit
        // where four filled the room exactly) and the other 20 MiB spill, which the host still
        // cannot spare.
        let tight = split(room - reserve_streamed - (16 << 20), true);
        assert_eq!(tight.vram, 12 << 20, "three of the eight cache buffers fit");
        assert_eq!(tight.host, cache - (12 << 20), "the rest spills");
        admit(tight).expect_err("the tighter streamed footprint still cannot spill");
        // The same split is admitted once the host has room for it: the spill, not the footprint,
        // is what the check refuses on.
        super::refuse_unhostable_kv(ctx, tight, Some(2 << 30), 0, DType::F16, DType::F16)
            .expect("2 GiB of host seats a 20 MiB spill");
    }

    /// Placement's streaming budget and the streamed default-context fit hold back the same bytes,
    /// so a window the fit admits is one the post-load re-clamp keeps: at the fitted context the
    /// grant, less the ring the pager allocates, still holds the pools' slot floor. Before the
    /// alignment the budget priced the resident half at its raw footprint, omitted the upload
    /// staging and the re-clamp's reserve, and took only `ring_bytes` of the ring — so it spent
    /// bytes the fit had kept, and a pool slot wider than half the configured ring made the pager
    /// allocate more ring than the budget had subtracted.
    #[test]
    fn the_streaming_budget_leaves_the_fitted_context_its_room() {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let cfg = Config {
            n_layer: 4,
            n_head: 8,
            n_kv: 4,
            head_dim: 128,
            n_embd: 512,
            n_ff: 1024,
            ..Default::default()
        };
        let ec = EngineConfig::default();
        let align = super::KvAlign::NONE;
        let vram = infr_vulkan::VramInfo {
            total: 8 << 30,
            available: 8 << 30,
            live: true,
            uma: false,
            limited_from: None,
            ..Default::default()
        };
        // The resident half and the stream arenas, as `dense_stream_resident_held` and
        // `dense_stream_load_held` price them; stated rather than estimated, so the room the fit
        // leaves is what a load committing exactly these bytes leaves.
        let resident = 1 << 30;
        let staging = 128 << 20;
        // One narrow and one wide pool. The wide slot exceeds half of what `ring_bytes` prices at
        // the arena floor, so the ring the pager allocates is two slots, not the configured
        // fraction.
        let pools = vec![(DType::Q4K, 32 << 20, 8), (DType::F16, 400 << 20, 2)];
        let floor = super::dense_stream_floor(&pools);
        let max_slot = super::dense_stream_max_slot(&pools);
        let ring = super::pager_ring_over(floor, ec.paging.ring, max_slot);
        assert_eq!(ring, 2 * max_slot, "the wide slot sets the ring");
        let configured = infr_core::pager::ring_bytes(floor, ec.paging.ring) as u64;
        assert!(
            ring > configured,
            "the widening is not exercised: {ring} vs a configured {configured}"
        );
        let held = resident
            + super::with_preload_weight_overhead(
                floor + ring,
                infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP,
            )
            + staging
            + super::POST_KV_DEVICE_RESERVE;
        let fit =
            super::dense_stream_fit_ctx(&cfg, &ec, held, &vram, align, DType::F16, DType::F16)
                .expect("an attention model");
        assert!(fit >= super::MIN_SESSION_CTX, "a fit of {fit} tokens");
        // The rung the fit priced, as `streamed_preload_fit` pins it.
        let rung = super::dense_stream_fit_rung(
            &cfg,
            &ec,
            held,
            fit,
            &vram,
            align,
            DType::F16,
            DType::F16,
        )
        .expect("the fit holds at a rung");
        // The grant placement computes at the window the clamp opened.
        let grant = super::dense_stream_budget_at(
            &cfg,
            &ec,
            resident,
            staging,
            &vram,
            fit,
            rung,
            align,
            DType::F16,
            DType::F16,
        );
        // The pager spends it: its upload ring first, then the arenas down to their floor. A
        // grant below the ring plus the floor leaves the pager at that floor, as the MoE pager
        // does, and the re-clamp walks the ladder again.
        let ring_grant = super::pager_ring_bytes(grant, ec.paging.ring, max_slot);
        assert_eq!(
            ring_grant,
            2 * max_slot,
            "the pager allocates two wide slots at this grant, not the configured fraction"
        );
        assert!(
            grant.saturating_sub(ring_grant) >= floor,
            "the fit admitted {fit} tokens, but its {grant}-byte grant less a {ring_grant}-byte \
             ring leaves less than the {floor}-byte floor"
        );
        // A budget priced the old way — the configured ring, unwidened — differs at this grant.
        let unwidened = infr_core::pager::ring_bytes(grant, ec.paging.ring) as u64;
        assert!(
            unwidened < ring_grant,
            "a stale budget would not differ here: {unwidened} vs {ring_grant}"
        );
        let streamed_total = grant.max(floor + ring_grant);
        // What the re-clamp measures with those resident, less its own reserve.
        let budget =
            vram.alloc_room() - resident - staging - streamed_total - super::POST_KV_DEVICE_RESERVE;
        let served = super::kv_fit_ctx_in_budget(
            &cfg,
            &ec,
            budget,
            &super::ubatch_candidates(&ec),
            align,
            DType::F16,
            DType::F16,
        )
        .expect("an attention model");
        assert!(
            served >= fit,
            "the fit admitted {fit} tokens, the re-clamp keeps {served}: the streaming budget \
             spent the room the fit reserved for the cache"
        );
    }

    /// `with_preload_weight_overhead` and `net_of_preload_weight_overhead` are exact inverses at
    /// the byte: every allocation `x` round-trips through `net(with(x)) == x`, one byte less never
    /// admits `x`, and `with(net(b)) <= b` never exceeds the raw budget.
    #[test]
    fn preload_weight_overhead_and_net_budget_are_exact_inverses() {
        let mut samples: Vec<u64> = (0..=64).collect();
        samples.extend([
            1 << 20,
            (1 << 20) + 1,
            (1 << 20) + 13,
            128 << 20,
            1 << 30,
            16_350 * (1 << 20),
            17_340 * (1 << 20),
        ]);
        // The generic 2%, a sub-percent share, the share nothing is added at, and the whole.
        for bp in [infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP, 8, 80, 0, 10_000] {
            for &x in &samples {
                let gross = super::with_preload_weight_overhead(x, bp);
                assert_eq!(
                    super::net_of_preload_weight_overhead(gross, bp),
                    x,
                    "round-trip failed for x={x} bp={bp} (gross={gross})"
                );
                if x > 0 {
                    assert!(
                        super::net_of_preload_weight_overhead(gross - 1, bp) < x,
                        "one byte short of gross={gross} still admitted x={x} at bp={bp}"
                    );
                }
                assert!(
                    super::with_preload_weight_overhead(
                        super::net_of_preload_weight_overhead(x, bp),
                        bp
                    ) <= x,
                    "net budget {x} overdrew itself when overhead was added back at bp={bp}"
                );
            }
        }
        // 2% of a byte count is `ceil(bytes / 50)`, as before the share was a setting.
        for x in [0u64, 1, 25, 26, 51, 1 << 30] {
            assert_eq!(
                super::preload_weight_overhead(x, infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP),
                x.div_ceil(50)
            );
        }
        // A share below one percent is exact: 8 parts per ten thousand of 396,061,696 bytes.
        assert_eq!(super::preload_weight_overhead(396_061_696, 8), 316_850);
        assert_eq!(super::preload_weight_overhead(396_061_696, 0), 0);
    }

    /// The weight-upload staging ring is freed before the post-load re-clamp reads the room, so a
    /// pre-load fit that already holds [`POST_KV_DEVICE_RESERVE`] holds back only the part of the
    /// ring that exceeds that reserve (`staging_past_reserve`).
    #[test]
    fn staging_past_reserve_charges_only_the_excess_above_the_post_kv_reserve() {
        let reserve = super::POST_KV_DEVICE_RESERVE;
        assert_eq!(super::staging_past_reserve(0, reserve), 0);
        assert_eq!(super::staging_past_reserve(128 << 20, reserve), 0);
        assert_eq!(super::staging_past_reserve(reserve - 1, reserve), 0);
        assert_eq!(super::staging_past_reserve(reserve, reserve), 0);
        assert_eq!(super::staging_past_reserve(reserve + 1, reserve), 1);
        assert_eq!(
            super::staging_past_reserve(reserve + (64 << 20), reserve),
            64 << 20
        );
    }

    /// A near-ceiling MoE model like Qwen3-30B-A3B Q4_K_M (17.3 GiB weights) at 32k context on a
    /// 24 GiB card (RX 7900 XTX under Windows WDDM) must page experts rather than over-committing
    /// all 48 layers resident and letting `reclamp_ctx_to_live_room` clamp context below 32k; and
    /// the pager grant itself must hold back the pre-load overhead so the post-load live room
    /// still serves all 32,784 tokens even after real arena tails and driver memory overhead. At
    /// shallow/medium contexts (4k, 16k) on the same card the experts still stay 100% resident.
    #[test]
    fn near_ceiling_moe_at_32k_pages_experts_instead_of_overcommitting_resident() {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        // Qwen3-30B-A3B geometry (48 layers, 32 Q heads, 4 KV heads, head_dim 128, 128E / top-8).
        let cfg = Config {
            n_layer: 48,
            n_head: 32,
            n_kv: 4,
            head_dim: 128,
            n_embd: 2048,
            n_ff: 6144,
            moe: Some(test_moe(128, 8, 768)),
            ..Default::default()
        };
        let ec = EngineConfig::default();
        let align = super::KvAlign::NONE;
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        // Qwen3-30B-A3B Q4_K_M footprint: ~0.93 GiB always-resident (~0.99 GiB arena floor),
        // 16.35 GiB stacked expert banks, 128 MiB staging ring.
        let resident_floor = 1014 * MIB;
        let resident_held = super::with_preload_weight_overhead(
            resident_floor,
            infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP,
        );
        let experts = 16_742 * MIB; // ~16.35 GiB
        let staging = 128 * MIB;
        // 24 GiB RX 7900 XTX under Windows WDDM with desktop running: ~21.05 GiB allocatable room
        // (21.30 GiB free minus 256 MiB guard headroom). Without the pre-load overhead allowance,
        // 21.05 - 0.99 - 0.125 - 0.25 - 3.001 - 0.10 = 16.58 GiB >= 16.35 GiB, so placement
        // wrongly loaded all 48 layers resident and reclamp_ctx_to_live_room clamped 32784 -> 28928.
        let vram = infr_vulkan::VramInfo {
            total: 24 * GIB,
            available: 21 * GIB + 308 * MIB,
            live: true,
            uma: false,
            limited_from: None,
            ..Default::default()
        };
        let want_ctx = 32784usize;
        // 1. At 32k context, placement must NOT keep all experts resident (must page instead).
        assert_eq!(
            super::moe_resident_rung(
                &cfg,
                &ec,
                resident_held,
                staging,
                experts,
                &vram,
                want_ctx,
                align
            ),
            None,
            "at 32k context near the 24 GiB ceiling, experts must page rather than over-commit \
             resident and get clamped after the weight load"
        );
        // 2. The pager grant leaves enough real VRAM for the driver/arena overhead (~300 MiB) so
        //    reclamp_ctx_to_live_room still serves all 32,784 tokens without clamping.
        let ub = super::ubatch_rows(&ec);
        let (kv, act) = super::moe_kv_and_act_at(&cfg, &ec, want_ctx, ub, align);
        let pager_grant = super::moe_expert_budget(&vram, resident_held, staging, kv, act)
            .expect("resident half + 32k KV fit");
        assert!(
            pager_grant < experts,
            "pager grant {pager_grant} must be below full experts {experts}"
        );
        // Simulate real post-load VRAM: resident_floor + pager_grant + staging + 300 MiB of real
        // arena-tail and driver-usage overhead (>2x the measured 0.14 GiB usage overhead on
        // Qwen3-30B-A3B).
        let real_driver_and_tails = 300 * MIB;
        let live_room = vram
            .alloc_room()
            .saturating_sub(resident_floor + pager_grant + staging + real_driver_and_tails);
        let live_budget = live_room.saturating_sub(super::POST_KV_DEVICE_RESERVE);
        let served = super::kv_fit_ctx_in_budget(
            &cfg,
            &ec,
            live_budget,
            &super::ubatch_candidates(&ec),
            align,
            DType::F16,
            DType::F16,
        )
        .expect("attention model");
        assert!(
            served >= want_ctx,
            "after paging with grant {pager_grant} and {real_driver_and_tails} bytes of real \
             driver/arena overhead, live room only fits {served} < {want_ctx} tokens"
        );
        // 3. At 4k and 16k context on the exact same card, all 48 layers still stay 100% resident.
        for ctx in [4096usize, 16384] {
            assert!(
                super::moe_resident_rung(
                    &cfg,
                    &ec,
                    resident_held,
                    staging,
                    experts,
                    &vram,
                    ctx,
                    align
                )
                .is_some(),
                "at {ctx} tokens on 24 GiB, Qwen3-30B-A3B must remain 100% resident"
            );
        }
    }

    /// A mixed-dtype role splits an MoE's expert banks into pools of different slot sizes and
    /// block counts; when the grant is close to the floors, reserving each pool's floor first keeps
    /// the arenas inside it. The old split gave every pool a proportional share and lifted the
    /// below-floor pools afterwards, so the arenas took the grant plus every lifted pool's
    /// shortfall — hundreds of MiB on a model whose bumped layers leave most pools below their
    /// floor.
    #[test]
    fn moe_pool_floors_do_not_overdraw_the_grant() {
        const MIB: u64 = 1 << 20;
        let n_expert = 8usize;
        // One narrow layer of Gate and five wider layers of Down: the narrow Gate pool's
        // proportional share falls below its own floor, while the wider Down pool's stays above
        // it — so the old clamp lifted Gate and overran the grant.
        let pools = vec![
            (infr_vulkan::pager::Role::Gate, 18 * MIB as usize, n_expert),
            (
                infr_vulkan::pager::Role::Down,
                20 * MIB as usize,
                5 * n_expert,
            ),
        ];
        let floor: u64 = pools
            .iter()
            .map(|&(_, sb, _)| n_expert as u64 * sb as u64)
            .sum();
        for budget in [floor, floor + 100 * MIB] {
            let slots = super::moe_pool_slots(&pools, n_expert, budget);
            let committed: u64 = pools
                .iter()
                .zip(&slots)
                .map(|(&(_, sb, _), &n)| sb as u64 * n as u64)
                .sum();
            assert!(
                committed <= budget,
                "{committed} bytes committed from a {budget}-byte grant: {slots:?} slots"
            );
            assert!(
                slots
                    .iter()
                    .zip(&pools)
                    .all(|(&n, &(_, _, nb))| n >= n_expert.min(nb).max(1) && n <= nb),
                "a pool outside its floor..=blocks: {slots:?}"
            );
        }
        assert_eq!(
            super::moe_pool_slots(&pools, n_expert, floor),
            vec![n_expert, n_expert],
            "a grant at the floor total leaves every pool at its floor"
        );
        // The excess above the floors still gets spent, on the pool with room for it.
        let slots = super::moe_pool_slots(&pools, n_expert, floor + 100 * MIB);
        assert!(
            slots[1] > n_expert,
            "the wider pool did not grow from the excess: {slots:?}"
        );
    }

    /// A dense pool's slot floor is two slots where it has the blocks for them (so the next block's
    /// upload overlaps the previous block's dispatch) and one otherwise; the floor total is that per
    /// pool, in bytes, and never more than the pools' own bytes. The exact value separates it from
    /// a one-slot-per-pool floor (which would serialize the pool) and from a whole-pool arena.
    #[test]
    fn dense_pool_floor_is_two_slots_per_pool() {
        const MIB: usize = 1 << 20;
        // A seven-block pool, a single-block one (`2.min(1)` is why the one-slot case exists), and
        // a two-block one whose stride makes its two slots the largest term.
        let pools = vec![
            (DType::Q4K, 3 * MIB, 7),
            (DType::F16, 5 * MIB, 1),
            (DType::Q8_0, 9 * MIB, 2),
        ];
        assert_eq!(
            super::dense_stream_floor(&pools),
            (2 * 3 * MIB + 5 * MIB + 2 * 9 * MIB) as u64
        );
        let total: u64 = pools.iter().map(|&(_, s, nb)| (s * nb) as u64).sum();
        assert!(
            super::dense_stream_floor(&pools) <= total,
            "the floor is a lower bound on the pool bytes"
        );
        assert_eq!(
            super::dense_stream_floor(&[]),
            0,
            "a model with no streamable group has no arena to floor"
        );
        // One slot per pool, and every block resident, are both different from the value above.
        assert_ne!(
            super::dense_stream_floor(&pools),
            (3 * MIB + 5 * MIB + 9 * MIB) as u64
        );
        assert_ne!(
            super::dense_stream_floor(&pools),
            (7 * 3 * MIB + 5 * MIB + 2 * 9 * MIB) as u64
        );
    }

    /// `dense_stream_max_slot` is the LARGEST pool stride — the value `DensePagerSession::new`
    /// floors each of its ring's two halves at — not the first, the last, or a sum; 0 with no pools.
    #[test]
    fn dense_max_slot_is_the_largest_pool_stride() {
        const MIB: usize = 1 << 20;
        let pools = vec![
            (DType::F16, 3 * MIB, 4),
            (DType::Q8_0, 7 * MIB, 2),
            (DType::Q4K, 5 * MIB, 7),
        ];
        assert_eq!(super::dense_stream_max_slot(&pools), (7 * MIB) as u64);
        assert_eq!(super::dense_stream_max_slot(&[]), 0);
        // The first and the last pool's strides are both different from the max.
        assert_ne!(super::dense_stream_max_slot(&pools), (3 * MIB) as u64);
        assert_ne!(super::dense_stream_max_slot(&pools), (5 * MIB) as u64);
        // A pool wider than every other one alone sets it.
        assert_eq!(
            super::dense_stream_max_slot(&[(DType::F32, 4, 1), (DType::F16, 64, 1)]),
            64
        );
    }

    /// Pools key on `(dtype, stride)`: equal strides of one dtype share a pool in first-seen order
    /// and take block ids in layer order, while another stride opens its own pool.
    #[test]
    fn dense_pools_share_a_pool_per_dtype_and_stride() {
        let group = |dtype: DType, raw: usize| super::DenseStreamGroup {
            comps: vec!["blk.0.ffn_down.weight".to_string()],
            dtype,
            raw,
        };
        let groups = vec![
            group(DType::F16, 4096),
            group(DType::F16, 8192),
            group(DType::F16, 4096),
        ];
        let stride = infr_vulkan::linear::dense_stream_slot_stride;
        let pools = super::dense_stream_pools(&groups);
        assert_eq!(
            pools,
            vec![
                (DType::F16, stride(DType::F16, 4096), 2),
                (DType::F16, stride(DType::F16, 8192), 1),
            ],
            "equal strides share a pool, first-seen order keeps the ids stable"
        );
        assert_eq!(
            super::dense_stream_plan(&groups, &pools),
            vec![(0, 0), (1, 0), (0, 1)],
            "block ids run in layer order within each pool"
        );
    }

    /// The paged fit holds back the ring the pager allocates, whose fixed point is over
    /// `ring_bytes(arena + ring)`, not `ring_bytes` of the arena floor alone. The two differ: at a
    /// 4 GiB floor the fixed point is over half a GiB of ring, well above the 512 MiB the floor by
    /// itself prices.
    #[test]
    fn the_pager_ring_holdback_is_the_allocated_ring() {
        let ec = EngineConfig::default();
        let floor = 4 << 30;
        // The smallest slot `moe_pool_blocks` can produce, so the ring is its configured fraction.
        let max_slot = 4;
        let r = super::pager_ring_over(floor, ec.paging.ring, max_slot);
        assert!(
            r > infr_core::pager::ring_bytes(floor, ec.paging.ring) as u64,
            "the holdback {r} did not grow with the grant"
        );
        assert_eq!(
            r,
            super::pager_ring_bytes(floor + r, ec.paging.ring, max_slot),
            "the holdback is not the ring's fixed point"
        );
        // A pool slot wider than half the configured ring widens it to two slots.
        let fitted = infr_core::pager::ring_bytes(256 << 20, ec.paging.ring) as u64;
        let wide = super::pager_ring_bytes(256 << 20, ec.paging.ring, 200 << 20);
        assert_eq!(wide, 2 * (fitted / 2).max(200 << 20));
        assert!(
            wide > fitted,
            "the slot did not widen the ring: {wide} vs {fitted}"
        );
    }

    /// The holdback [`super::pager_ring_vram_over`] returns for `arena`, and the two properties it
    /// must have at its price (`doubled`): the grant leaves the arena exactly `arena` once the
    /// ring's charge is out of it, and one byte less does not.
    fn assert_ring_holdback_minimal(
        arena: u64,
        ring: Option<infr_core::SizeSpec>,
        max_slot: u64,
        cap: u64,
        doubled: bool,
        label: &str,
    ) -> u64 {
        let over = super::pager_ring_vram_over(arena, ring, max_slot, cap, doubled);
        let grant = arena.saturating_add(over);
        let left = grant.saturating_sub(super::pager_ring_vram_bytes(
            grant, ring, max_slot, cap, doubled,
        ));
        assert!(
            left >= arena,
            "{label}: grant {grant} (arena {arena} + over {over}) leaves {left} < {arena}"
        );
        if over > 0 {
            let prev = grant - 1;
            let prev_left = prev.saturating_sub(super::pager_ring_vram_bytes(
                prev, ring, max_slot, cap, doubled,
            ));
            assert!(
                prev_left < arena,
                "{label}: over {over} is not minimal; grant-1 ({prev}) still leaves \
                 {prev_left} >= {arena}"
            );
        }
        over
    }

    /// `pager_ring_vram_bytes` and `pager_ring_vram_over` price the ring against VRAM only when
    /// it fits `staging_vram_cap`, and find the exact minimal holdback across the BAR crossover
    /// without oscillating.
    #[test]
    fn pager_ring_vram_holdback_respects_bar_cap_and_minimality() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        // A device whose guard charges the ring its own bytes, once.
        let assert_minimal = |arena: u64,
                              ring: Option<infr_core::SizeSpec>,
                              max_slot: u64,
                              cap: u64,
                              label: &str| {
            assert_ring_holdback_minimal(arena, ring, max_slot, cap, false, label)
        };

        // UMA (`u64::MAX`): matches `pager_ring_bytes` and `pager_ring_over`.
        let uma_floor = 4 * GIB;
        assert_eq!(
            super::pager_ring_vram_bytes(uma_floor, None, 4, u64::MAX, false),
            super::pager_ring_bytes(uma_floor, None, 4)
        );
        assert_eq!(
            assert_minimal(uma_floor, None, 4, u64::MAX, "uma"),
            super::pager_ring_over(uma_floor, None, 4)
        );

        // MX550 (246 MiB BAR): default 256 MiB ring spills to host RAM -> 0 VRAM cost/holdback.
        let mx550_cap = 246 * MIB;
        assert_eq!(
            super::pager_ring_vram_bytes(512 * MIB, None, 4, mx550_cap, false),
            0
        );
        assert_eq!(
            assert_minimal(512 * MIB, None, 4, mx550_cap, "mx550 auto"),
            0
        );

        // Explicit ring overrides on MX550's 246 MiB BAR: 128 MiB fits BAR, 256 MiB spills.
        let ring_128 = Some(infr_core::SizeSpec::Bytes(128 * MIB));
        let ring_256 = Some(infr_core::SizeSpec::Bytes(256 * MIB));
        assert_eq!(
            super::pager_ring_vram_bytes(512 * MIB, ring_128, 4, mx550_cap, false),
            128 * MIB
        );
        assert_eq!(
            assert_minimal(512 * MIB, ring_128, 4, mx550_cap, "mx550 128 MiB override"),
            128 * MIB
        );
        assert_eq!(
            super::pager_ring_vram_bytes(512 * MIB, ring_256, 4, mx550_cap, false),
            0
        );
        assert_eq!(
            assert_minimal(512 * MIB, ring_256, 4, mx550_cap, "mx550 256 MiB override"),
            0
        );

        // Wide `max_slot > cap` (e.g. 200 MiB slot -> 400 MiB ring on a 246 MiB BAR): spills.
        assert_eq!(
            super::pager_ring_vram_bytes(512 * MIB, ring_128, 200 * MIB, mx550_cap, false),
            0
        );
        assert_eq!(
            assert_minimal(512 * MIB, ring_128, 200 * MIB, mx550_cap, "wide slot > cap"),
            0
        );

        // Mid-range BAR (`512 MiB` even and `512 MiB + 1` odd): exercise `r0 <= cap < full`.
        // At `arena = 4000 MiB`: `r0 = 500 MiB <= 512 MiB < full (~571.4 MiB)`.
        let mid_arena = 4000 * MIB;
        for (cap, label) in [
            (512 * MIB, "mid-BAR even 512 MiB"),
            (512 * MIB + 1, "mid-BAR odd 512 MiB + 1"),
        ] {
            let r0 = super::pager_ring_bytes(mid_arena, None, 4);
            let full = super::pager_ring_over(mid_arena, None, 4);
            assert!(r0 <= cap && cap < full, "{label}: {r0} <= {cap} < {full}");
            let over = assert_minimal(mid_arena, None, 4, cap, label);
            assert!(
                over > 0 && over < full,
                "{label}: {over} strictly between 0 and {full}"
            );
            assert_eq!(
                super::pager_ring_vram_bytes(mid_arena + over, None, 4, cap, false),
                0,
                "{label}: at arena + over the ring must have crossed into host RAM"
            );
        }

        // Below the crossover on the same 512 MiB BAR (`full <= cap`): stays in VRAM at `full`.
        let small_arena = 2 * GIB;
        let small_full = super::pager_ring_over(small_arena, None, 4);
        assert!(small_full <= 512 * MIB);
        assert_eq!(
            assert_minimal(small_arena, None, 4, 512 * MIB, "mid-BAR below crossover"),
            small_full
        );
    }

    /// A device whose driver lowers the staging heap's budget by what is placed in it charges
    /// twice for every counted ring byte ([`infr_vulkan::VulkanBackend::staging_ring_doubled`]),
    /// so a paged or dense-streaming fit holds back twice the ring the pager allocates. The
    /// holdback is that charge at its own fixed point, not twice the single price: the ring grows
    /// with the grant, so doubling moves the grant the charge settles at.
    #[test]
    fn a_doubled_staging_ring_is_held_at_twice_its_bytes() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let mx550_cap = 246 * MIB;
        // An explicit ring is the same bytes at any grant, so the charge is its price outright.
        let ring_128 = Some(infr_core::SizeSpec::Bytes(128 * MIB));
        assert_eq!(
            super::pager_ring_vram_bytes(512 * MIB, ring_128, 4, mx550_cap, false),
            128 * MIB
        );
        assert_eq!(
            super::pager_ring_vram_bytes(512 * MIB, ring_128, 4, mx550_cap, true),
            256 * MIB,
            "a counted ring on a heap the driver charges twice costs twice"
        );
        assert_eq!(
            assert_ring_holdback_minimal(512 * MIB, ring_128, 4, mx550_cap, false, "single charge"),
            128 * MIB
        );
        assert_eq!(
            assert_ring_holdback_minimal(512 * MIB, ring_128, 4, mx550_cap, true, "doubled charge"),
            256 * MIB,
            "the paged fit holds back the doubled ring, and one byte less does not cover it"
        );

        // A ring that spills to host RAM is uncounted, so there is nothing on the heap to charge.
        let ring_256 = Some(infr_core::SizeSpec::Bytes(256 * MIB));
        assert_eq!(
            super::pager_ring_vram_bytes(512 * MIB, ring_256, 4, mx550_cap, true),
            0
        );
        assert_eq!(
            assert_ring_holdback_minimal(512 * MIB, ring_256, 4, mx550_cap, true, "spilled ring"),
            0
        );

        // An unset ring is its grant's eighth (above a 2 GiB grant): `over = charge(ring(arena +
        // over))` has the fixed point `arena / 7` at one charge and `arena / 3` at two, so the
        // doubled holdback is above twice the single one rather than equal to it.
        let arena = 2 * GIB;
        let cap = 8 * GIB;
        let single =
            assert_ring_holdback_minimal(arena, None, 4, cap, false, "unset ring, single charge");
        let doubled =
            assert_ring_holdback_minimal(arena, None, 4, cap, true, "unset ring, doubled charge");
        assert!(
            single.abs_diff(arena / 7) < MIB,
            "the single charge settles at {single}, not the {}-byte fixed point",
            arena / 7
        );
        assert!(
            doubled.abs_diff(arena / 3) < MIB,
            "the doubled charge settles at {doubled}, not the {}-byte fixed point",
            arena / 3
        );
        assert!(
            doubled > 2 * single,
            "the doubled holdback {doubled} is not above twice the single one ({single})"
        );

        // Just below the crossover (`full <= cap < doubled`) the doubled charge walks past the
        // unpriced fixed point before the ring crosses, so the holdback is the crossing and not
        // that fixed point: at one ring's bytes a doubled charge is not covered.
        let cap = 512 * MIB;
        let arena = 6 * cap + cap / 2;
        let full = super::pager_ring_over(arena, None, 4);
        assert!(
            full <= cap && super::pager_ring_bytes(arena, None, 4) <= cap,
            "the test's arena must start inside the BAR: {full} against {cap}"
        );
        let doubled = assert_ring_holdback_minimal(
            arena,
            None,
            4,
            cap,
            true,
            "crossing past the fixed point",
        );
        assert!(
            doubled > full,
            "the doubled holdback {doubled} is not past the {full}-byte unpriced ring"
        );
        assert_eq!(
            super::pager_ring_vram_bytes(arena + doubled, None, 4, cap, true),
            0,
            "at the holdback the ring must have crossed into host RAM"
        );
    }

    /// `dense_stream_pool_slots` reserves every pool's floor before splitting excess, so
    /// heterogeneous pools never overshoot `budget` when `budget >= dense_stream_floor(pools)`.
    #[test]
    fn dense_stream_pool_slots_reserves_floors_before_sharing_excess() {
        const MIB: usize = 1 << 20;
        // Small-stride/many-block pool beside a large-stride/few-block pool: a naive proportional
        // split followed by clamping up to the floor gives the small pool >10 slots and overshoots
        // a tight budget.
        let pools = vec![(DType::Q4K, MIB, 20), (DType::Q6K, 10 * MIB, 2)];
        let floor = super::dense_stream_floor(&pools);
        assert_eq!(floor, (22 * MIB) as u64);

        for budget in [floor, floor + 3 * MIB as u64, (40 * MIB) as u64] {
            let slots = super::dense_stream_pool_slots(&pools, budget);
            let alloc: u64 = pools
                .iter()
                .zip(&slots)
                .map(|(&(_, stride, nb), &n)| {
                    assert!(n >= super::dense_stream_floor_slots(nb) && n <= nb);
                    (stride * n) as u64
                })
                .sum();
            assert!(
                alloc <= budget,
                "budget {budget}: floor-first split allocated {alloc} > {budget} ({slots:?})"
            );
        }
    }

    /// Segments are runs of whole consecutive chunks of at most `max_rows` rows, a chunk taller
    /// than that alone, every chunk in exactly one, in order.
    #[test]
    fn layer_major_segments_take_whole_chunks_up_to_the_cap() {
        let chunks = [(0, 37), (37, 74), (74, 111), (111, 148), (148, 150)];
        assert_eq!(super::layer_major_segments(&chunks, usize::MAX), vec![0..5]);
        assert_eq!(
            super::layer_major_segments(&chunks, 80),
            vec![0..2, 2..5],
            "two 37-row chunks fit 80 rows, a third does not; 37 + 37 + 2 do"
        );
        assert_eq!(
            super::layer_major_segments(&chunks, 74),
            vec![0..2, 2..4, 4..5],
            "a segment may fill the cap exactly"
        );
        assert_eq!(
            super::layer_major_segments(&chunks, 10),
            vec![0..1, 1..2, 2..3, 3..4, 4..5],
            "a chunk taller than the cap is a segment alone"
        );
        assert!(super::layer_major_segments(&[], 10).is_empty());
    }

    /// The automatic segment holds what [`super::LAYER_MAJOR_CARRY_BYTES`] carries: at DeepSeek
    /// V4-Flash's geometry (`n_embd` 4096, four hyper-connection streams) a row costs the four
    /// streams and the embedded input row in f32 plus its id and position, 81 928 bytes, so a
    /// GiB holds 13 105 rows. Every other family carries the whole prompt unless
    /// `paging.layer_major_rows` says otherwise, and that setting wins on V4 too.
    #[test]
    fn layer_major_segments_carry_one_gib_at_v4_flash_geometry() {
        let v4 = Config {
            deepseek4: true,
            hc_mult: 4,
            n_embd: 4096,
            ..Config::default()
        };
        assert_eq!(super::layer_major_row_bytes(&v4), 5 * 4096 * 4 + 8);
        let ec = EngineConfig::default();
        assert_eq!(super::layer_major_segment_rows(&ec, &v4), 13_105);
        let dense = Config {
            n_embd: 4096,
            ..Config::default()
        };
        assert_eq!(super::layer_major_segment_rows(&ec, &dense), usize::MAX);
        let mut capped = EngineConfig::default();
        capped.paging.layer_major_rows = Some(512);
        assert_eq!(super::layer_major_segment_rows(&capped, &v4), 512);
        assert_eq!(super::layer_major_segment_rows(&capped, &dense), 512);
        let min = super::HOST_LAYER_MAJOR_MIN_ROWS;
        assert!(super::host_layer_major(&v4, min, false));
        assert!(super::host_layer_major(&v4, 1024, false));
        assert!(!super::host_layer_major(&v4, min - 1, false));
        assert!(!super::host_layer_major(&v4, 32, false));
        assert!(!super::host_layer_major(&dense, 1024, false));
        // A request sharing the backend (`infr serve --parallel`) keeps chunk-major at any height,
        // its own parallel chunk height included.
        let parallel = super::ubatch_rows_parallel(&ec);
        assert!(!super::host_layer_major(&v4, parallel, true));
        assert!(!super::host_layer_major(&v4, 1024, true));
    }

    /// The per-prompt half of the layer-major gate: auto runs it only where it can save a read
    /// (several chunks over a cache that cannot hold every block), and `true` forces it anyway.
    #[test]
    fn layer_major_runs_only_where_it_saves_a_read() {
        let with = |lm: Option<bool>| EngineConfig {
            paging: infr_core::config::PagingCfg {
                layer_major: lm,
                ..Default::default()
            },
            ..Default::default()
        };
        let auto = with(None);
        // (wanted, chunks, holds every block) -> layer-major
        let cases = [
            ((true, 1, false), false),
            ((true, 1, true), false),
            ((true, 3, true), false),
            ((true, 3, false), true),
            ((false, 3, false), false),
        ];
        for ((wanted, n, holds), want) in cases {
            assert_eq!(
                super::layer_major_this_prompt(&auto, wanted, n, holds),
                want,
                "auto: wanted={wanted} chunks={n} holds_every_block={holds}"
            );
        }
        let forced = with(Some(true));
        for (n, holds) in [(1, true), (1, false), (3, true)] {
            assert!(
                super::layer_major_this_prompt(&forced, true, n, holds),
                "paging.layer_major = true forces it (chunks={n}, holds={holds})"
            );
        }
        // `false` reaches here as not wanted (`layer_major_prefill` refuses it first).
        assert!(!super::layer_major_this_prompt(
            &with(Some(false)),
            false,
            3,
            false
        ));
    }

    /// **Drift guard, the rung half.** The shared `ubatch_candidates` ladder exists so
    /// the context-fit math and the placement sweep settle on the SAME prefill chunk. They only do
    /// while both budget against the same ceiling: with the sweep on `vram.available` and the fit
    /// math on `alloc_room()`, gemma-3-12b @131072 was validated at one rung and placed at a taller
    /// one (the reported case). Re-derives the expected rung from the primitives — weights + KV +
    /// reserve against `xtx_room()` — rather than from the function under test.
    #[test]
    fn fit_math_and_placement_pick_the_same_rung() {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let cfg = gemma3_12b();
        let ec = EngineConfig::default();
        let vram = xtx(XTX_FREE);
        let (k, v) = (DType::F16, DType::F16);
        let cands = super::ubatch_candidates(&ec);
        let need = |ctx: usize, ub: usize| {
            GEMMA3_12B_WEIGHTS
                + super::kv_bytes_estimate_fmt(&cfg, ctx, true, ub, super::KvAlign::NONE, k, v)
                + super::dense_act_reserve_at(&cfg, ctx, ub)
        };
        let expect_rung = |ctx: usize| {
            cands
                .iter()
                .copied()
                .find(|&ub| need(ctx, ub) <= xtx_room())
        };

        // A shape where the ladder is genuinely WALKED — otherwise "they agree" would be satisfied
        // by both picking the default rung and the guard would prove nothing. Derived, not
        // hardcoded: the heaviest weights that still fit at the 512-row rung, which by construction
        // cannot fit at 1024. (The reported gemma-3-12b @131072 case no longer needs a shorter rung
        // at all — the measured reserve is small enough that the default chunk holds it — so the
        // agreement is checked here and the trained-window outcome in
        // `kv_fit_walks_the_placement_chunk_ladder_gemma3_12b`.)
        let want = cfg.n_ctx_train;
        let heavy = xtx_room()
            - super::kv_bytes_estimate_fmt(&cfg, want, true, 512, super::KvAlign::NONE, k, v)
            - super::dense_act_reserve_at(&cfg, want, 512);
        let need_heavy = |ub: usize| {
            heavy
                + super::kv_bytes_estimate_fmt(&cfg, want, true, ub, super::KvAlign::NONE, k, v)
                + super::dense_act_reserve_at(&cfg, want, ub)
        };
        assert!(need_heavy(1024) > xtx_room(), "the default chunk must miss");
        assert!(
            need_heavy(512) <= xtx_room(),
            "…and the 512-row rung must save it"
        );
        assert_eq!(
            super::dense_resident_rung(&cfg, &ec, heavy, &vram, want, super::KvAlign::NONE, k, v),
            Some(512),
            "placement must settle on the rung the fit math priced"
        );

        // And at the exact boundary the fit math hands out: placement takes it resident, and one
        // token past it neither of them accepts.
        let fit = super::kv_fit_ctx_for(
            &cfg,
            &ec,
            GEMMA3_12B_WEIGHTS,
            &vram,
            super::KvAlign::NONE,
            k,
            v,
        )
        .expect("has KV");
        assert_eq!(
            super::dense_resident_rung(
                &cfg,
                &ec,
                GEMMA3_12B_WEIGHTS,
                &vram,
                fit,
                super::KvAlign::NONE,
                k,
                v
            ),
            expect_rung(fit),
        );
        assert!(
            super::dense_resident_rung(
                &cfg,
                &ec,
                GEMMA3_12B_WEIGHTS,
                &vram,
                fit,
                super::KvAlign::NONE,
                k,
                v
            )
            .is_some(),
            "the advertised context must be one placement can hold resident"
        );
        assert_eq!(
            super::dense_resident_rung(
                &cfg,
                &ec,
                GEMMA3_12B_WEIGHTS,
                &vram,
                fit + 1,
                super::KvAlign::NONE,
                k,
                v
            ),
            None,
            "one token past the advertised context must miss at EVERY rung — a placement that \
             still says yes here is budgeting against a wider ceiling than the fit math"
        );
    }

    /// The refuse rung's input: when the weights leave no usable room, the fit reports the honest
    /// small number (possibly `0`) rather than a floored 1024 that reads as "a session fits".
    /// `clamp_default_ctx` turns that into an error naming the numbers; that half needs a live
    /// backend, so it is only exercised by the GPU tests.
    #[test]
    fn kv_fit_reports_below_the_floor_instead_of_pretending() {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let cfg = gemma3_12b();
        let ec = EngineConfig::default();
        // Weights fill the card: room left is under the 256 MiB fixed activation reserve alone.
        let fit = super::kv_fit_ctx_for(
            &cfg,
            &ec,
            xtx_room() - 64 * 1024 * 1024,
            &xtx(XTX_FREE),
            super::KvAlign::NONE,
            DType::F16,
            DType::F16,
        )
        .expect("has KV");
        assert!(
            fit < super::MIN_SESSION_CTX,
            "must report the real (unusable) fit, got {fit}"
        );
    }

    /// A pure recurrent-state arch has no per-token KV to size — `None`, not `0`, so callers keep
    /// the trained window instead of clamping to nothing.
    #[test]
    fn kv_fit_is_none_without_a_per_token_cache() {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let cfg = Config {
            n_layer: 24,
            n_ctx_train: 32768,
            ..Default::default() // n_kv == head_dim == 0
        };
        assert!(super::kv_fit_ctx_for(
            &cfg,
            &EngineConfig::default(),
            1 << 30,
            &xtx(XTX_FREE),
            super::KvAlign::NONE,
            DType::F16,
            DType::F16,
        )
        .is_none());
    }

    /// A host with memory to spare for any cache these tests spill, handed to the re-clamp in
    /// place of the machine's own reading: what is under test is the device-side rule, and a
    /// runner short of memory would otherwise be refused by [`super::refuse_unhostable_kv`].
    const ROOMY_HOST: Option<u64> = Some(1 << 40);

    /// A `Backend` that reports nothing but a name and a live allocation budget — enough to drive
    /// [`super::reclamp_ctx_to_live_room`], which touches no other method. `room: None` stands in
    /// for the CPU/Metal backends, which have no budget to report.
    struct RoomOnly {
        room: Option<u64>,
        /// What it reports for `Backend::post_kv_reserve`; `None` falls back to the seam's
        /// generic default, as a backend without a live device does.
        post_kv_reserve: Option<u64>,
        name: &'static str,
        /// Whether it reports its weights streamed (`Backend::dense_paged`).
        streamed: bool,
        /// Whether it reports the KV spill armed (`Backend::kv_spill_armed`).
        armed: bool,
        /// Whether it reports the packed int8 dot (`Capabilities::i8_dot`).
        caps_i8_dot: bool,
        /// What it reports for `Backend::moe_experts_int8`; `None` = no tuning layer.
        moe_experts: Option<bool>,
        /// What it holds back that a release returns (`Backend::device_reclaimable`).
        held: Option<Held>,
    }

    /// What a [`RoomOnly`] holds that nothing uses: an `estimate` it reports, and the `returned`
    /// bytes of room its release gives, which a driver can make more than the estimate.
    struct Held {
        estimate: u64,
        returned: u64,
        released: std::sync::atomic::AtomicBool,
    }

    impl RoomOnly {
        /// A backend no KV-format pin applies to.
        fn new(room: Option<u64>) -> Self {
            Self {
                room,
                post_kv_reserve: None,
                name: "room-only",
                streamed: false,
                armed: false,
                caps_i8_dot: false,
                moe_experts: None,
                held: None,
            }
        }

        /// A backend named as Vulkan.
        fn vulkan(room: u64) -> Self {
            Self {
                room: Some(room),
                post_kv_reserve: None,
                name: "vulkan",
                streamed: false,
                armed: false,
                caps_i8_dot: false,
                moe_experts: None,
                held: None,
            }
        }

        /// This backend reporting the packed int8 dot.
        fn with_i8_dot(self, i8_dot: bool) -> Self {
            Self {
                caps_i8_dot: i8_dot,
                ..self
            }
        }

        /// This backend reporting `moe.int8_experts` (`None` = no tuning layer).
        fn with_moe_experts(self, experts: Option<bool>) -> Self {
            Self {
                moe_experts: experts,
                ..self
            }
        }

        /// This backend with the spill armed or not.
        fn armed(self, armed: bool) -> Self {
            Self { armed, ..self }
        }

        /// This backend reporting `reserve` as the device memory it commits after the KV cache
        /// (`Backend::post_kv_reserve`, `memory.post_kv_reserve_mib`).
        fn reserved(self, reserve: u64) -> Self {
            Self {
                post_kv_reserve: Some(reserve),
                ..self
            }
        }

        /// This backend holding `estimate` bytes it reports as reclaimable, whose release returns
        /// `returned` bytes of room.
        fn holding(self, estimate: u64, returned: u64) -> Self {
            Self {
                held: Some(Held {
                    estimate,
                    returned,
                    released: std::sync::atomic::AtomicBool::new(false),
                }),
                ..self
            }
        }

        /// [`RoomOnly::vulkan`] reporting its weights streamed.
        fn streaming(room: u64) -> Self {
            Self {
                streamed: true,
                ..Self::vulkan(room)
            }
        }
    }

    impl infr_core::backend::Backend for RoomOnly {
        fn name(&self) -> &str {
            self.name
        }
        fn capabilities(&self) -> infr_core::backend::Capabilities {
            infr_core::backend::Capabilities {
                i8_dot: self.caps_i8_dot,
                ..Default::default()
            }
        }
        fn alloc(
            &self,
            _bytes: usize,
            _usage: infr_core::backend::BufferUsage,
        ) -> infr_core::Result<Box<dyn infr_core::backend::Buffer>> {
            unreachable!("the re-clamp allocates nothing")
        }
        fn upload(
            &self,
            _dst: &dyn infr_core::backend::Buffer,
            _src: &[u8],
        ) -> infr_core::Result<()> {
            unreachable!("the re-clamp uploads nothing")
        }
        fn download(
            &self,
            _src: &dyn infr_core::backend::Buffer,
            _dst: &mut [u8],
        ) -> infr_core::Result<()> {
            unreachable!("the re-clamp downloads nothing")
        }
        fn compile(
            &self,
            _graph: &infr_core::graph::Graph,
        ) -> infr_core::Result<Box<dyn infr_core::backend::Plan>> {
            unreachable!("the re-clamp compiles nothing")
        }
        fn execute(
            &self,
            _plan: &dyn infr_core::backend::Plan,
            _bindings: &infr_core::backend::Bindings,
        ) -> infr_core::Result<()> {
            unreachable!("the re-clamp executes nothing")
        }
        fn sync(&self) -> infr_core::Result<()> {
            Ok(())
        }
        fn device_alloc_room(&self) -> Option<u64> {
            let returned = self.held.as_ref().map_or(0, |h| {
                if h.released.load(std::sync::atomic::Ordering::SeqCst) {
                    h.returned
                } else {
                    0
                }
            });
            self.room.map(|room| room + returned)
        }
        fn device_reclaimable(&self) -> Option<u64> {
            let held = self.held.as_ref()?;
            let released = held.released.load(std::sync::atomic::Ordering::SeqCst);
            Some(if released { 0 } else { held.estimate })
        }
        fn release_reclaimable(&self) {
            if let Some(held) = &self.held {
                held.released
                    .store(true, std::sync::atomic::Ordering::SeqCst);
            }
        }
        fn post_kv_reserve(&self) -> Option<u64> {
            self.post_kv_reserve
        }
        fn moe_experts_int8(&self) -> Option<bool> {
            self.moe_experts
        }
        fn dense_paged(&self) -> bool {
            self.streamed
        }
        fn kv_spill_armed(&self) -> bool {
            self.armed
        }
    }

    /// The room a spill is priced from is read after the backend has given back what it holds
    /// where the cache can spill, and not before: the release returns more than the estimate, so a
    /// reading taken ahead of it prices fewer buffers in device memory than the placement keeps.
    /// Where nothing can spill, nothing is released and the estimate is carried as it was.
    #[test]
    fn the_placement_room_is_read_after_the_release_where_the_cache_can_spill() {
        let (room, estimate, returned) = (400 << 20, 4 << 20, 12 << 20);
        let be = RoomOnly::vulkan(room).holding(estimate, returned);
        let (read_room, read_reclaimable) = super::placement_room(&be, false);
        assert_eq!(
            (read_room, read_reclaimable),
            (Some(room), Some(estimate)),
            "a cache that cannot spill releases nothing"
        );

        let (read_room, read_reclaimable) = super::placement_room(&be, true);
        assert_eq!(
            (read_room, read_reclaimable),
            (Some(room + returned), Some(0)),
            "the release comes before the readings, and what it returned is room"
        );
    }

    /// The post-load re-clamp only ever SHRINKS, and only a context the session chose. Each arm is
    /// a decision someone could quietly invert: a backend that cannot report a budget must leave
    /// the window alone (CPU/Metal), a roomy device must not touch it, a tight one must cut it to
    /// something that fits its OWN measured budget, and a user-pinned `--ctx` is documented as
    /// verbatim — the alloc-time guard is its backstop, not this.
    #[test]
    fn reclamp_only_shrinks_and_never_a_pinned_ctx() {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let cfg = gemma3_12b();
        let ec = EngineConfig::default();
        let (k, v) = (DType::F16, DType::F16);
        let want = 32768;
        let call = |be: &dyn infr_core::backend::Backend, ec: &EngineConfig| {
            let live = super::reclamp_ctx_to_live_room(be, &cfg, ec, want, k, v).expect("reclamp");
            assert_eq!(
                (live.k_fmt, live.v_fmt),
                (k, v),
                "a backend with a room is refused alike"
            );
            assert!(!live.spilled, "nothing spills without kv.overflow");
            live.ctx
        };

        // No budget to report: the caller's window survives untouched.
        assert_eq!(call(&RoomOnly::new(None), &ec), want);

        // Roomy: the fit is past `want`, so the window is kept rather than raised.
        let roomy =
            super::kv_bytes_estimate_fmt(&cfg, want, true, 1024, super::KvAlign::NONE, k, v)
                + super::dense_act_reserve_at(&cfg, want, 1024)
                + super::POST_KV_DEVICE_RESERVE
                + (1 << 30);
        assert_eq!(call(&RoomOnly::new(Some(roomy)), &ec), want);

        // Tight: cut, and cut to a window that really fits the budget it was given.
        let tight = roomy / 3;
        let got = call(&RoomOnly::new(Some(tight)), &ec);
        assert!(got < want, "a tight device must shrink the window: {got}");
        let ub = super::ubatch_rows(&ec);
        let need = super::kv_bytes_estimate_fmt(&cfg, got, true, ub, super::KvAlign::NONE, k, v)
            + super::dense_act_reserve_at(&cfg, got, ub);
        assert!(
            need <= tight - super::POST_KV_DEVICE_RESERVE,
            "the clamped window must fit the measured budget: {need} > {tight}"
        );

        // Pinned by the user: honored verbatim, however tight the device is.
        let pinned = EngineConfig {
            device: infr_core::config::DeviceCfg {
                ctx: Some(infr_core::SizeSpec::Bytes(want as u64)),
                ..Default::default()
            },
            ..Default::default()
        };
        assert_eq!(call(&RoomOnly::new(Some(tight)), &pinned), want);

        // Not one token fits: refused with the measured room, not handed on as a context of 0
        // for the request to overflow later ("exceeds the session KV capacity 0").
        let err = super::reclamp_ctx_to_live_room(
            &RoomOnly::new(Some(super::POST_KV_DEVICE_RESERVE)),
            &cfg,
            &ec,
            want,
            k,
            v,
        )
        .expect_err("a room holding only the driver reserve must refuse");
        let msg = err.to_string();
        assert!(
            msg.contains("does not fit") && msg.contains("0.25 GiB allocatable"),
            "{msg}"
        );
    }

    /// The post-KV reserve the backend's snapshot carries is the one the post-load fit holds back
    /// (`memory.post_kv_reserve_mib`, `Backend::post_kv_reserve`), not the generic default and not
    /// nothing: the window is served against `room - reserve` exactly. The bytes the run then
    /// allocates leave no more than that reserve free, so the allocator guard — which refuses once
    /// the driver's own later memory takes the free figure that far down — is spending it, and one
    /// byte past it is the overcommit the reserve exists to prevent. A reserve that undercuts the
    /// driver's real later use is a window this leaves nothing for.
    #[test]
    fn the_fit_holds_back_the_devices_post_kv_reserve() {
        let cfg = gemma3_12b();
        let ec = EngineConfig::default();
        let (k, v) = (DType::F16, DType::F16);
        let want = cfg.n_ctx_train;
        let align = super::KvAlign::NONE;
        let room = 1 << 30;
        // Neither zero nor the generic default: serving with either instead of the device's own
        // reserve moves the window (a larger reserve cuts it, zero raises it).
        let reserve = 96 << 20;
        assert_ne!(reserve, super::POST_KV_DEVICE_RESERVE);
        let serve = |reserve: u64| {
            let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
            let be = RoomOnly::vulkan(room).reserved(reserve);
            let live = super::reclamp_ctx_with_host(&be, &cfg, &ec, want, k, v, ROOMY_HOST)
                .expect("reclamp");
            (live.ctx, super::ubatch_rows(&ec))
        };
        let (with, ub) = serve(reserve);
        let (without, _) = serve(0);
        assert!(
            with >= super::MIN_SESSION_CTX,
            "a room this size must serve a usable window, got {with}"
        );
        assert!(
            with < without,
            "the reserve must hold context back: {with} with {reserve} bytes, {without} without"
        );
        // The exact fit against the budget the reserve leaves.
        let fit_at = |budget: u64| {
            super::kv_fit_ctx_in_budget(
                &cfg,
                &ec,
                budget,
                &super::ubatch_candidates(&ec),
                align,
                k,
                v,
            )
            .expect("an attention model")
        };
        assert_eq!(with, fit_at(room - reserve));
        assert_eq!(without, fit_at(room));
        // What the served session's own allocations take leaves no more than the reserve free.
        let need = super::kv_bytes_estimate_fmt(&cfg, with, true, ub, align, k, v)
            + super::dense_act_reserve_at(&cfg, with, ub)
            + super::forced_layer_major_bytes(&cfg, &ec, with, ub);
        assert!(
            need <= room - reserve,
            "the fit priced past the reserve: {need} > {}",
            room - reserve
        );
        assert!(
            need.saturating_add(reserve) <= room,
            "a driver growing by exactly the reserve must still fit: {need} + {reserve} > {room}"
        );
        assert!(
            need.saturating_add(reserve).saturating_add(1) > room,
            "the reserve is exactly what the fit leaves, so one byte more is an overcommit: \
             {need} + {reserve} + 1 <= {room}"
        );
    }

    /// `post_load_ctx` as it stood before B62's spill reached the explicit window (HEAD 21c005f6),
    /// transcribed without the q8_0 rung the automatic-q8 removal took out, for the equivalence
    /// check below.
    fn post_load_ctx_before_b62(
        want: usize,
        explicit: bool,
        overflow: bool,
        fit: usize,
    ) -> super::CtxRung {
        use super::CtxRung::{Refuse, Serve, Spill};
        if fit >= want || explicit {
            return Serve(want);
        }
        let floor = want.min(super::MIN_SESSION_CTX);
        if fit >= floor {
            return Serve(fit);
        }
        if overflow {
            return Spill(floor);
        }
        Refuse
    }

    /// The re-clamp's rule is the one it was wherever the spill is not armed, over every window
    /// and fit at and around each boundary (zero, the minimum, the window), both window
    /// kinds; with the spill armed only an explicit window that does not fit changes, from
    /// "served as asked" to "spilled as asked", the same window either way.
    #[test]
    fn post_load_ctx_changes_only_the_armed_explicit_spill() {
        use super::CtxRung::{Serve, Spill};
        let min = super::MIN_SESSION_CTX;
        let wants = [1, min / 2, min - 1, min, min + 1, 4 * min, 40 * min];
        let mut points: Vec<usize> = vec![0, 1, 2];
        for &w in &wants {
            points.extend([w.saturating_sub(1), w, w + 1]);
        }
        points.sort_unstable();
        points.dedup();
        let mut checked = 0usize;
        for &want in &wants {
            for &fit in &points {
                for explicit in [false, true] {
                    for overflow in [false, true] {
                        let now = super::post_load_ctx(want, explicit, overflow, fit);
                        let was = post_load_ctx_before_b62(want, explicit, overflow, fit);
                        let case = format!(
                            "want {want}, fit {fit}, explicit {explicit}, overflow {overflow}"
                        );
                        if overflow && explicit && fit < want {
                            assert_eq!((was, now), (Serve(want), Spill(want)), "{case}");
                        } else {
                            assert_eq!(now, was, "{case}");
                        }
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 400, "only {checked} cases checked");
    }

    /// A spilled session runs at the shortest chunk the ladder allows when `INFR_UBATCH` is not
    /// pinned, and its reserve is priced there: where nothing fits at any height, a room holding
    /// the reserve at that chunk opens spilled and pins the chunk, and a byte less is refused.
    /// With the chunk pinned, the pinned height is the one priced.
    #[test]
    fn a_spilled_session_takes_the_shortest_chunk() {
        let cfg = gemma3_12b();
        let (k, v) = (DType::F16, DType::F16);
        let want = 8192;
        for pinned in [None, Some(512)] {
            let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
            let mut ec = EngineConfig::default();
            ec.kv.overflow = true;
            ec.device.ctx = Some(infr_core::SizeSpec::Bytes(want as u64));
            ec.device.ubatch = pinned;
            ec.device.ubatch_specified = pinned.is_some();
            let chunk = pinned.unwrap_or_else(|| {
                super::ubatch_candidates(&ec)
                    .into_iter()
                    .min()
                    .expect("a ladder")
            });
            assert!(
                pinned.is_some() || chunk < super::ubatch_rows(&ec),
                "a ladder to walk"
            );
            let reserve = super::kv_spill_reserve(
                &cfg,
                &ec,
                want,
                chunk,
                false,
                super::POST_KV_DEVICE_RESERVE,
            );
            let reclamp = |room: u64| {
                let be = RoomOnly::vulkan(room).armed(true);
                super::reclamp_ctx_with_host(&be, &cfg, &ec, want, k, v, ROOMY_HOST)
            };
            reclamp(reserve - 1).expect_err("a byte under the reserve at its chunk is refused");
            let live = reclamp(reserve).expect("the reserve at the spilled chunk opens");
            assert!(live.spilled, "pinned {pinned:?}: {live:?}");
            assert_eq!(super::ubatch_rows(&ec), chunk, "pinned {pinned:?}");
        }
    }

    /// After the load, a spilled session whose measured room is under the spill reserve it holds
    /// is refused, naming the sizes, before a KV buffer is allocated; at the reserve it opens
    /// spilled. Driven through the re-clamp with a backend that reports a chosen room
    /// (`RoomOnly`), the test seam for "the weights landed just short": a real device cannot be
    /// steered to a room within a byte of the reserve. Both kinds of window: an explicit one,
    /// kept spilled, and an auto-sized one, spilled at the minimum.
    #[test]
    fn a_spilled_session_short_of_its_reserve_is_refused_after_the_load() {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let cfg = gemma3_12b();
        let (k, v) = (DType::F16, DType::F16);
        let ub = 512;
        let want = 8192;
        for explicit in [true, false] {
            let mut ec = EngineConfig::default();
            ec.kv.overflow = true;
            ec.device.ubatch = Some(ub);
            ec.device.ubatch_specified = true;
            if explicit {
                ec.device.ctx = Some(infr_core::SizeSpec::Bytes(want as u64));
            }
            let ctx = if explicit {
                want
            } else {
                super::MIN_SESSION_CTX
            };
            let reserve =
                super::kv_spill_reserve(&cfg, &ec, ctx, ub, false, super::POST_KV_DEVICE_RESERVE);
            let reclamp = |room: u64| {
                let be = RoomOnly::vulkan(room).armed(true);
                super::reclamp_ctx_with_host(&be, &cfg, &ec, want, k, v, ROOMY_HOST)
            };
            let live = reclamp(reserve).expect("a room at the reserve opens spilled");
            assert_eq!(
                live,
                super::LiveCtx {
                    ctx,
                    k_fmt: k,
                    v_fmt: v,
                    spilled: true
                },
                "explicit {explicit}"
            );
            let err = reclamp(reserve - 1).expect_err("one byte under the reserve is refused");
            let msg = err.to_string();
            assert!(
                msg.contains(&format!("context {ctx} cannot be served")) && msg.contains("GiB"),
                "explicit {explicit}: the refusal names the window and the sizes: {msg}"
            );
        }
    }

    /// The least host room (bytes) for which `admits` says yes, found by bisection: `admits` must
    /// be monotone in it, and say yes at 4 TiB.
    fn least_host_room(admits: impl Fn(u64) -> bool) -> u64 {
        let (mut short, mut enough) = (0u64, 1u64 << 42);
        assert!(admits(enough), "some host room admits the session");
        while enough - short > 1 {
            let mid = short + (enough - short) / 2;
            if admits(mid) {
                enough = mid;
            } else {
                short = mid;
            }
        }
        enough
    }

    /// The re-clamp prices the spilled cache from the room after the backend gave back what it
    /// holds, not from the estimate of it: a release that returns more than `reclaimable` said
    /// leaves the host a smaller part to take. Driven with a backend whose release returns 12 MiB
    /// against a 4 MiB estimate, at a room where those 8 MiB move a whole buffer between device
    /// memory and system RAM: the host room that is just enough for the spilled part priced from
    /// what the release returns admits the session, and is short for the one priced from the
    /// estimate.
    #[test]
    fn the_reclamp_prices_its_spill_from_the_room_after_the_release() {
        const MIB: u64 = 1 << 20;
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let cfg = gemma3_12b();
        let (k, v) = (DType::F16, DType::F16);
        let (ub, want) = (512, 8192);
        let mut ec = EngineConfig::default();
        ec.kv.overflow = true;
        ec.device.ubatch = Some(ub);
        ec.device.ubatch_specified = true;
        ec.device.ctx = Some(infr_core::SizeSpec::Bytes(want as u64));
        let reserve =
            super::kv_spill_reserve(&cfg, &ec, want, ub, false, super::POST_KV_DEVICE_RESERVE);
        let admits = |be: &RoomOnly, host_free: u64| {
            super::reclamp_ctx_with_host(be, &cfg, &ec, want, k, v, Some(host_free)).is_ok()
        };
        let host_needed = |be: &RoomOnly| least_host_room(|host_free| admits(be, host_free));
        let (estimate, returned) = (4 * MIB, 12 * MIB);
        let mut moved = false;
        for step in 0..512 {
            let room = reserve + step * MIB;
            let from_estimate = host_needed(&RoomOnly::vulkan(room + estimate).armed(true));
            let from_release = host_needed(&RoomOnly::vulkan(room + returned).armed(true));
            if from_release >= from_estimate {
                continue;
            }
            moved = true;
            let holding = |room: u64| {
                RoomOnly::vulkan(room)
                    .armed(true)
                    .holding(estimate, returned)
            };
            assert!(
                admits(&holding(room), from_release),
                "room {room}: the host room that fits the spill priced after the release admits it"
            );
            assert!(
                !admits(&holding(room), from_release - 1),
                "room {room}: a byte less is short, so the price is the release's and not looser"
            );
            break;
        }
        assert!(
            moved,
            "a room where the release moves a buffer to the device"
        );
    }

    /// The forks' host check prices the forks' spill from the room after the backend gave back
    /// what it holds, as the re-clamp does: with a release that returns 12 MiB against a 4 MiB
    /// estimate, at a room where those 8 MiB move a whole buffer, the least host room that admits
    /// the forks is the one priced after the release, and a byte less is refused.
    #[test]
    fn the_forks_check_prices_their_spill_from_the_room_after_the_release() {
        const MIB: u64 = 1 << 20;
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let cfg = gemma3_12b();
        let (k, v) = (DType::F16, DType::F16);
        let (ub, ctx) = (512, 8192);
        let mut ec = EngineConfig::default();
        ec.kv.overflow = true;
        let source = super::ForkSource {
            ctx,
            ubatch: ub,
            ring: true,
            k_fmt: k,
            v_fmt: v,
        };
        let reserve =
            super::kv_spill_reserve(&cfg, &ec, ctx, ub, false, super::POST_KV_DEVICE_RESERVE);
        let admits = |be: &RoomOnly, host_free: u64| {
            super::refuse_unhostable_forks_with_host(be, &cfg, &ec, source, 1, || Some(host_free))
                .is_ok()
        };
        let host_needed = |be: &RoomOnly| least_host_room(|host_free| admits(be, host_free));
        let (estimate, returned) = (4 * MIB, 12 * MIB);
        let base = reserve + super::logits_row_bytes(&cfg);
        let mut moved = false;
        for step in 0..1024 {
            let room = base + step * MIB;
            let from_estimate = host_needed(&RoomOnly::vulkan(room + estimate).armed(true));
            let from_release = host_needed(&RoomOnly::vulkan(room + returned).armed(true));
            if from_release >= from_estimate {
                continue;
            }
            moved = true;
            let holding = RoomOnly::vulkan(room)
                .armed(true)
                .holding(estimate, returned);
            assert!(
                admits(&holding, from_release),
                "room {room}: the host room that fits the forks priced after the release admits it"
            );
            let holding = RoomOnly::vulkan(room)
                .armed(true)
                .holding(estimate, returned);
            assert!(
                !admits(&holding, from_release - 1),
                "room {room}: a byte less is short, so the price is the release's and not looser"
            );
            break;
        }
        assert!(
            moved,
            "a room where the release moves a buffer to the device"
        );
    }

    /// Arming the spill changes no window the re-clamp serves: for an auto-sized session, every
    /// room where the re-clamp without `kv.overflow` serves a window (in the session's formats or
    /// in q8_0) gives the same window and formats with it, on a resident and on a streamed session,
    /// over every `paging.layer_major` setting, with and without `kv.overflow_reserve_mb`; where
    /// it refuses, the armed one spills the minimum or refuses. Rooms from below the minimum's
    /// need to past the window's.
    #[test]
    fn arming_the_spill_serves_the_windows_it_served() {
        let cfg = gemma3_12b();
        let (k, v) = (DType::F16, DType::F16);
        let ub = 512;
        let want = 16384;
        let mut checked = 0usize;
        for streamed in [false, true] {
            for layer_major in [None, Some(true), Some(false)] {
                for margin in [None, Some(64)] {
                    let config = |overflow: bool| {
                        let mut ec = EngineConfig::default();
                        ec.kv.overflow = overflow;
                        ec.kv.overflow_reserve_mb = margin;
                        ec.device.ubatch = Some(ub);
                        ec.device.ubatch_specified = true;
                        ec.paging.layer_major = layer_major;
                        ec
                    };
                    let (off, on) = (config(false), config(true));
                    let ring = super::placement_ring(&cfg, &off, k, v);
                    let need = |ctx: usize| {
                        super::kv_bytes_estimate_fmt(
                            &cfg,
                            ctx,
                            ring,
                            ub,
                            super::KvAlign::NONE,
                            k,
                            v,
                        ) + super::dense_act_reserve_at(&cfg, ctx, ub)
                            + super::POST_KV_DEVICE_RESERVE
                    };
                    let (lo, hi) = (need(super::MIN_SESSION_CTX / 2), need(want) + (1 << 30));
                    for i in 0..=48u64 {
                        let room = lo + (hi - lo) * i / 48;
                        let be = |armed: bool| {
                            let be = if streamed {
                                RoomOnly::streaming(room)
                            } else {
                                RoomOnly::vulkan(room)
                            };
                            be.armed(armed)
                        };
                        let case = format!(
                            "streamed {streamed}, layer_major {layer_major:?}, margin {margin:?}, \
                             room {room}"
                        );
                        // Each in its own placement scope, so the pins one makes are its own.
                        let reclamp = |armed: bool, ec: &EngineConfig| {
                            let _scope = PlacementScope::enter(Default::default());
                            super::reclamp_ctx_with_host(
                                &be(armed),
                                &cfg,
                                ec,
                                want,
                                k,
                                v,
                                ROOMY_HOST,
                            )
                        };
                        let (was, now) = (reclamp(false, &off), reclamp(true, &on));
                        match was {
                            Ok(was) => assert_eq!(now.ok(), Some(was), "{case}"),
                            Err(_) => assert!(
                                now.as_ref()
                                    .map_or(true, |l| l.spilled && l.ctx == super::MIN_SESSION_CTX),
                                "{case}: refused without the flag, {now:?} with it"
                            ),
                        }
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 500, "only {checked} rooms checked");
    }

    /// The spill is armed exactly when the flag is on, the device is not unified memory and its
    /// driver reports a live budget: one of the eight cases.
    #[test]
    fn kv_spill_is_armed_only_with_a_live_budget_off_unified_memory() {
        for overflow in [false, true] {
            for unified in [false, true] {
                for live in [false, true] {
                    assert_eq!(
                        infr_vulkan::kv_spill_armed(overflow, unified, live),
                        (overflow, unified, live) == (true, false, true),
                        "overflow {overflow}, unified {unified}, live budget {live}"
                    );
                }
            }
        }
    }

    /// The KV refuse rung reads the spill flag it is handed where it read `kv.overflow` before:
    /// with the flag off nothing changes, over buffers past, at and under the room, with and
    /// without the guard, on either kind of device; with it on, only a unified-memory device (where
    /// nothing spills) now refuses, and exactly what the rung refuses without the flag.
    #[test]
    fn kv_refuse_rung_reads_the_armed_spill() {
        let (k, v) = (DType::F16, DType::F16);
        let mib = 1usize << 20;
        let sizes = vec![(64 * mib, 64 * mib); 4];
        let need = 512 * (mib as u64);
        // `refuse_unallocatable_kv` as it stood at HEAD 21c005f6: whether it refused.
        let before = |room: Option<u64>, ec: &EngineConfig| {
            room.is_some_and(|r| !ec.kv.overflow && !ec.kernels.vulkan.no_vram_guard && need > r)
        };
        for room in [None, Some(0), Some(need - 1), Some(need), Some(need + 1)] {
            for overflow in [false, true] {
                for no_guard in [false, true] {
                    for unified in [false, true] {
                        let mut ec = EngineConfig::default();
                        ec.kv.overflow = overflow;
                        ec.kernels.vulkan.no_vram_guard = no_guard;
                        let spill = infr_vulkan::kv_spill_armed(overflow, unified, true);
                        let refused = super::refuse_unallocatable_kv(
                            &ec,
                            spill,
                            &sizes,
                            room,
                            32768,
                            k,
                            v,
                            "here",
                            || None,
                        )
                        .is_err();
                        let case = format!(
                            "room {room:?}, overflow {overflow}, no guard {no_guard}, \
                             unified {unified}"
                        );
                        if overflow && unified {
                            let mut off = ec.clone();
                            off.kv.overflow = false;
                            assert_eq!(refused, before(room, &off), "{case}");
                        } else {
                            assert_eq!(refused, before(room, &ec), "{case}");
                        }
                    }
                }
            }
        }
    }

    /// The backend's placement rule, buffer by buffer: a buffer stays in device memory exactly when
    /// it, the reserve and one more buffer of its own size fit what is left (the placement's
    /// granularity, [`infr_vulkan::kv_stays_in_vram`]), so at the boundary it stays and one byte
    /// past it does not; one that does not fit goes to system RAM and a smaller one after it can
    /// still stay; a reserve past the room keeps nothing. Exhaustive over small rooms, reserves and
    /// buffer lists, against the rule written out longhand.
    #[test]
    fn kv_vram_bytes_keeps_the_reserve_free() {
        let none = infr_core::budget::SpillTally::default();
        let stays = |used, budget, reserve, c| {
            infr_vulkan::kv_stays_in_vram(used, budget, reserve, c, &none, None, c)
        };
        let vram = |list: &[u64], room, reserve| {
            infr_vulkan::kv_vram_bytes(list.iter().map(|&b| (b, b)), room, reserve, None)
        };
        assert!(stays(10, 100, 30, 30));
        assert!(!stays(10, 100, 30, 31));
        assert!(!stays(0, 100, u64::MAX, 1));
        assert!(!stays(u64::MAX, 100, 0, 1));
        assert_eq!(vram(&[60, 50, 10], 100, 30), 10);
        assert_eq!(vram(&[10, 20], 5, 10), 0);
        let sizes = [0u64, 1, 2, 3, 5];
        let mut lists: Vec<Vec<u64>> = vec![vec![]];
        for _ in 0..4 {
            let longer: Vec<Vec<u64>> = lists
                .iter()
                .filter(|l| l.len() == lists.last().map_or(0, |l| l.len()))
                .flat_map(|l| {
                    sizes.iter().map(move |&b| {
                        let mut l = l.clone();
                        l.push(b);
                        l
                    })
                })
                .collect();
            lists.extend(longer);
        }
        let mut checked = 0usize;
        for list in &lists {
            for room in 0..=12u64 {
                for reserve in 0..=6u64 {
                    let mut left = room;
                    let mut kept = 0;
                    let mut last = 0;
                    for &b in list {
                        if 2 * b + reserve <= left {
                            left -= b;
                            kept += b;
                            last = b;
                        }
                    }
                    let got = vram(list, room, reserve);
                    assert_eq!(got, kept, "{list:?}, room {room}, reserve {reserve}");
                    // Each buffer kept leaves the reserve and its own size free; a later, smaller
                    // one kept after it leaves its own size instead.
                    assert!(
                        got == 0 || room - got >= reserve + last,
                        "{list:?}, room {room}, reserve {reserve}: {got} kept"
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 50_000, "only {checked} cases checked");
    }

    /// A spilled cache's split: device memory and system RAM add up to the cache as the device
    /// commits it, a room with the reserve, the whole cache and one more buffer spare spills
    /// nothing, a room at or below the reserve keeps nothing in device memory, every room in
    /// between keeps the reserve and one buffer free, and n slots split as n caches one after
    /// another.
    #[test]
    fn kv_spill_split_divides_the_cache_it_prices() {
        let cfg = gemma3_12b();
        let (k, v) = (DType::F16, DType::F16);
        let align = super::KvAlign {
            rows: KvRowAlign::always(1),
            commit: infr_core::backend::KvAllocCost::new(4096, 2 << 20, 1 << 20, 4096),
        };
        let ctx = 8192;
        let ub = 512;
        let total =
            |slots: u64| slots * super::kv_bytes_estimate_fmt(&cfg, ctx, true, ub, align, k, v);
        // The largest buffer's commitment: the room a placement keeps past the reserve for its
        // own granularity (`kv_stays_in_vram`).
        let largest = super::kv_slot_allocs(&cfg, ctx, true, ub, KvRowAlign::always(1), k, v)
            .map(|(a, b)| {
                align
                    .commit
                    .committed(a as u64)
                    .max(align.commit.committed(b as u64))
            })
            .max()
            .unwrap_or(0);
        assert!(largest > 0);
        let reserve = 300 << 20;
        let split = |slots: usize, room: u64| {
            super::kv_spill_split(&cfg, ctx, true, ub, align, k, v, slots, room, reserve, None)
        };
        for slots in [1usize, 2, 3] {
            let whole = total(slots as u64);
            let all = split(slots, whole + reserve + largest);
            assert_eq!(
                all,
                super::KvSplit {
                    vram: whole,
                    host: 0
                },
                "{slots} slots"
            );
            assert!(
                split(slots, whole + reserve).host > 0,
                "{slots} slots: without the one buffer of placement granularity the last buffer \
                 must spill"
            );
            assert!(split(slots, whole + reserve - 1).host > 0, "{slots} slots");
            for room in [0, 1, reserve - 1, reserve] {
                assert_eq!(
                    split(slots, room),
                    super::KvSplit {
                        vram: 0,
                        host: whole
                    },
                    "{slots} slots, room {room}"
                );
            }
            for i in 0..=64u64 {
                let room = reserve + whole * i / 64;
                let s = split(slots, room);
                assert_eq!(s.vram + s.host, whole, "{slots} slots, room {room}");
                assert!(
                    room - s.vram >= reserve,
                    "{slots} slots, room {room}: {s:?}"
                );
            }
        }
        // Two slots in twice the room of one keep at least what one keeps, and at most twice it.
        let one = split(1, reserve + total(1) / 2);
        let two = split(2, reserve + total(1));
        assert!(
            two.vram >= one.vram && two.vram <= 2 * one.vram + total(1),
            "{one:?} {two:?}"
        );
    }

    /// The diagnostic cap (`kv.overflow_vram_mb`) is part of the split as it is of the allocation:
    /// on a device with room for the whole cache, the split keeps in device memory exactly the
    /// buffers whose requested bytes, added in allocation order, stay within the cap (one that
    /// would pass it goes to system RAM and a smaller one after it can still fit), priced at what
    /// they commit; a cap of zero keeps nothing, none keeps everything. Every cap from zero past
    /// the whole cache in steps, against the rule written out longhand.
    #[test]
    fn kv_spill_split_keeps_to_the_cap() {
        let cfg = gemma3_12b();
        let (k, v) = (DType::F16, DType::F16);
        let align = super::KvAlign {
            rows: KvRowAlign::always(1),
            commit: infr_core::backend::KvAllocCost::new(4096, 2 << 20, 1 << 20, 4096),
        };
        let (ctx, ub, reserve) = (8192, 512, 300u64 << 20);
        let buffers: Vec<u64> =
            super::kv_slot_allocs(&cfg, ctx, true, ub, KvRowAlign::always(1), k, v)
                .flat_map(|(a, b)| [a as u64, b as u64])
                .collect();
        let raw: u64 = buffers.iter().sum();
        let whole: u64 = buffers.iter().map(|&b| align.commit.committed(b)).sum();
        // One buffer of room past the reserve: the placement's granularity (`kv_stays_in_vram`).
        let largest = buffers
            .iter()
            .map(|&b| align.commit.committed(b))
            .max()
            .unwrap_or(0);
        let room = whole + reserve + largest;
        let split =
            |cap| super::kv_spill_split(&cfg, ctx, true, ub, align, k, v, 1, room, reserve, cap);
        assert_eq!(split(None).vram, whole);
        assert_eq!(split(Some(0)).vram, 0);
        for i in 0..=40u64 {
            let cap = raw * i / 32;
            let (mut placed, mut kept) = (0u64, 0u64);
            for &b in &buffers {
                if placed + b <= cap {
                    placed += b;
                    kept += align.commit.committed(b);
                }
            }
            let got = split(Some(cap));
            assert_eq!(got.vram, kept, "cap {cap}");
            assert_eq!(got.vram + got.host, whole, "cap {cap}");
        }
    }

    /// The spill reserve's terms at known values, on gemma-3-12b at 8192 tokens and a 512-row
    /// chunk: the layer-major stream is 16 chunks of 512 rows of 3840 f32s (125 829 120 bytes)
    /// where placement prices one — streamed unless `paging.layer_major` is off, resident only when
    /// it is forced on — the generic driver's reserve, the margin `kv.overflow_reserve_mb` in
    /// bytes, and the total their sum with the activation reserve: dropping any term from the
    /// total, or pricing one where placement does not, fails.
    #[test]
    fn kv_spill_reserve_is_its_terms() {
        const LAYER_MAJOR: u64 = 125_829_120;
        let driver = super::POST_KV_DEVICE_RESERVE;
        let cfg = gemma3_12b();
        let (ctx, ub) = (8192, 512);
        let act = super::dense_act_reserve_at(&cfg, ctx, ub);
        assert!(act > 0);
        for (layer_major, margin, streamed, want_lm, want_margin) in [
            (None, None, false, 0, 0),
            (None, None, true, LAYER_MAJOR, 0),
            (Some(true), Some(64), false, LAYER_MAJOR, 67_108_864),
            (Some(true), Some(64), true, LAYER_MAJOR, 67_108_864),
            (Some(false), Some(0), false, 0, 0),
            (Some(false), Some(1), true, 0, 1_048_576),
        ] {
            let mut ec = EngineConfig::default();
            ec.paging.layer_major = layer_major;
            ec.kv.overflow_reserve_mb = margin;
            let case =
                format!("layer_major {layer_major:?}, margin {margin:?}, streamed {streamed}");
            let terms = super::kv_spill_reserve_terms(&cfg, &ec, ctx, ub, streamed, driver);
            assert_eq!(
                (terms.layer_major, terms.driver, terms.margin),
                (want_lm, driver, want_margin),
                "{case}"
            );
            assert_eq!(
                super::kv_spill_reserve(&cfg, &ec, ctx, ub, streamed, driver),
                act + want_lm + driver + want_margin,
                "{case}"
            );
        }
    }

    /// A spilled cache's system-RAM part is refused exactly when it exceeds what the host can spare
    /// a run once `committed` (the weights' host tier) is off, by the headroom rule the repo's host
    /// arenas follow (`infr_core::hostmem::spare_bytes`), and never by an arena's
    /// worth-building floor: a small spilled part fits a small spare. Never when the host cannot
    /// say. Expected values are written out for hosts with 4 and 64 GiB free, where the headroom is
    /// half of what is free; then every boundary of the rule, from free memory at and around the
    /// headroom's minimum, with and without a host tier; the refusal names the sizes.
    #[test]
    fn unhostable_kv_is_refused_past_what_a_run_may_take() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let (k, v) = (DType::F16, DType::F16);
        let split = |host: u64| super::KvSplit {
            vram: 7 * MIB,
            host,
        };
        let refused = |host: u64, free: u64, committed: u64| {
            super::refuse_unhostable_kv(4096, split(host), Some(free), committed, k, v).is_err()
        };
        // 4 GiB free leaves 2 GiB; with a 1800 MiB tier, 248 MiB: an 86 MB spill fits it.
        assert!(!refused(86_000_000, 4 * GIB, 1800 * MIB));
        assert!(!refused(248 * MIB, 4 * GIB, 1800 * MIB));
        assert!(refused(248 * MIB + 1, 4 * GIB, 1800 * MIB));
        // 64 GiB free leaves 32 GiB.
        assert!(!refused(32 * GIB, 64 * GIB, 0));
        assert!(refused(32 * GIB + 1, 64 * GIB, 0));
        let mut checked = 0usize;
        for free in [
            0,
            1,
            GIB,
            2 * GIB - 1,
            2 * GIB,
            2 * GIB + 1,
            3 * GIB,
            64 * GIB,
        ] {
            for committed in [0, MIB, GIB, 3 * GIB] {
                let spare = infr_core::hostmem::spare_bytes(free, committed);
                for host in [0, 1, spare.saturating_sub(1), spare, spare + 1, 4 * GIB] {
                    assert!(
                        super::refuse_unhostable_kv(4096, split(host), None, committed, k, v)
                            .is_ok()
                    );
                    let got =
                        super::refuse_unhostable_kv(4096, split(host), Some(free), committed, k, v);
                    assert_eq!(
                        got.is_err(),
                        host > spare,
                        "host part {host}, free {free}, committed {committed}, spare {spare}"
                    );
                    if let Err(e) = got {
                        let msg = e.to_string();
                        assert!(
                            msg.contains("context 4096") && msg.contains("GiB"),
                            "the refusal names the window and the sizes: {msg}"
                        );
                    }
                    checked += 1;
                }
            }
        }
        assert!(checked > 150, "only {checked} cases checked");
    }

    /// Plan 15 R0, the order system RAM is priced in for a streamed session whose cache spills
    /// whole, through the function the dense placement prices it with ([`super::price_host_tier`]):
    /// the spill first, then the weights' host tier from what it leaves, then the spill checked
    /// beside the arena that tier is built with, all against one reading. 8 GiB available leaves 4
    /// to spare; 6 GiB of weights page in 64 MiB blocks. An automatic tier beside a 3 GiB spill
    /// takes the 1 GiB left and both load, where a tier sized first would take all 4. A spill past
    /// the spare is refused, naming its size and the tier's. An explicit tier keeps exactly its
    /// size, and a spill that does not fit beside it is refused naming both.
    #[test]
    fn a_spilled_cache_is_priced_before_the_weights_host_tier() {
        use infr_core::hostmem::ArenaPlan;
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let available = Some(8 * GIB);
        let classes = [(64 * MIB as usize, 96usize)];
        let auto = EngineConfig::default();
        let fixed = |b: u64| {
            let mut ec = EngineConfig::default();
            ec.paging.dram = Some(infr_core::SizeSpec::Bytes(b));
            ec
        };
        let price = |ec: &EngineConfig, host: u64| {
            let spill = super::StreamedSpill {
                ctx: 4096,
                split: super::KvSplit { vram: 0, host },
                k_fmt: DType::F16,
                v_fmt: DType::F16,
            };
            super::price_host_tier(ec, available, false, &classes, Some(spill))
        };
        let priced = price(&auto, 3 * GIB).expect("a 3 GiB spill beside an automatic tier");
        assert_eq!(
            (priced.plan, priced.arena, priced.kv_spill_host),
            (ArenaPlan::Take(GIB), GIB, 3 * GIB)
        );
        assert_eq!(priced.slots, vec![16]);
        // The spill uses all of the spare: the tier steps aside, and the spill still loads.
        let priced = price(&auto, 4 * GIB).expect("a spill of the whole spare");
        assert_eq!(priced.arena, 0, "{:?}", priced.plan);
        let msg = price(&auto, 4 * GIB + 1)
            .expect_err("a spill past the spare")
            .to_string();
        assert!(
            msg.contains("4.00 GiB of its") && msg.contains("0.00 GiB the weights' host tier"),
            "{msg}"
        );
        // An explicit tier keeps its size beside a spill that fits with it, and one that does not.
        let priced = price(&fixed(GIB), 3 * GIB).expect("a 3 GiB spill beside a 1 GiB tier");
        assert_eq!((priced.plan, priced.arena), (ArenaPlan::Take(GIB), GIB));
        let msg = price(&fixed(2 * GIB), 3 * GIB)
            .expect_err("a spill beside a 2 GiB tier")
            .to_string();
        assert!(
            msg.contains("3.00 GiB of its")
                && msg.contains("2.00 GiB the weights' host tier")
                && msg.contains("INFR_DRAM_CACHE"),
            "{msg}"
        );
        // No spill: the tier takes the half rule's whole spare.
        let priced = super::price_host_tier(&auto, available, false, &classes, None)
            .expect("no spill to refuse");
        assert_eq!(
            (priced.plan, priced.arena),
            (ArenaPlan::Take(4 * GIB), 4 * GIB)
        );
    }

    /// The post-load check credits the spill placement priced against its own reading
    /// ([`super::refuse_unpriced_kv`]): placement read 8 GiB and sized an automatic tier of 1 GiB
    /// beside a 3 GiB spill, leaving exactly the spill. A later reading 64 MiB lower refuses that
    /// spill when it is checked whole, and loads it when the priced part is credited, as it does a
    /// smaller one; growth past the priced part is checked on the later reading, with the tier and
    /// the priced part held: none fits beside that lower reading, and on a reading of 10 GiB, which
    /// leaves 1 GiB, a spill 1 GiB past the priced one loads and a byte more is refused, naming the
    /// part beyond the priced one.
    #[test]
    fn the_post_load_check_credits_the_spill_placement_priced() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let (k, v) = (DType::F16, DType::F16);
        let (tier, priced) = (GIB, 3 * GIB);
        let lower = Some(8 * GIB - 64 * MIB);
        let split = |host| super::KvSplit { vram: 0, host };
        let check = |host, free, credit| {
            super::refuse_unpriced_kv(4096, split(host), free, tier, credit, k, v)
        };
        assert!(
            super::refuse_unhostable_kv(4096, split(priced), lower, tier, k, v).is_err(),
            "the later reading alone must refuse, or this tests nothing"
        );
        assert!(check(priced, lower, priced).is_ok());
        assert!(check(priced - GIB, lower, priced).is_ok());
        assert!(check(priced + 1, lower, priced).is_err());
        assert!(check(priced, lower, 0).is_err());
        let higher = Some(10 * GIB);
        assert!(check(priced + GIB, higher, priced).is_ok());
        let msg = check(priced + GIB + 1, higher, priced)
            .expect_err("a spill past what the later reading leaves")
            .to_string();
        assert!(
            msg.contains("4.00 GiB of its")
                && msg.contains("3.00 GiB of it was priced")
                && msg.contains("1.00 GiB beyond that"),
            "{msg}"
        );
        // No probe refuses nothing.
        assert!(check(priced + GIB, None, 0).is_ok());
    }

    /// The post-load rule, case by case: a window is never cut below the minimum —
    /// `MIN_SESSION_CTX`, or the window itself when it asked for less — and below it the spill
    /// keeps the minimum, else the refusal; a q8_0 cache is never a rung (a window the session's
    /// own formats cannot hold is spilled or refused, not quantized). An explicit window is kept
    /// as asked whatever fits: served without the spill armed, spilled with it when it does not
    /// fit.
    #[test]
    fn post_load_ctx_never_serves_below_the_minimum() {
        use super::CtxRung::{Refuse, Serve, Spill};
        let min = super::MIN_SESSION_CTX;
        let post = super::post_load_ctx;
        // Fits, or set explicitly: as asked.
        assert_eq!(post(8192, false, false, 8192), Serve(8192));
        assert_eq!(post(8192, true, false, 0), Serve(8192));
        // Cut, down to the minimum and no further.
        assert_eq!(post(8192, false, false, 5000), Serve(5000));
        assert_eq!(post(8192, false, false, min), Serve(min));
        assert_eq!(post(8192, false, false, min - 1), Refuse);
        assert_eq!(post(8192, false, false, 64), Refuse);
        // A window below the minimum is its own minimum.
        assert_eq!(post(500, false, false, 500), Serve(500));
        assert_eq!(post(500, false, false, 499), Refuse);
        // The spill keeps the minimum, before the refusal.
        assert_eq!(post(8192, false, true, 64), Spill(min));
        assert_eq!(post(500, false, true, 64), Spill(500));
        // A fit above the minimum is still clamped, never spilled: the clamp comes first.
        assert_eq!(post(8192, false, true, 5000), Serve(5000));
        // An explicit window that does not fit is spilled as asked; one that fits is served.
        assert_eq!(post(8192, true, true, 64), Spill(8192));
        assert_eq!(post(8192, true, true, 8192), Serve(8192));
    }

    /// The pre-load ladder's order (B62): the clamp, then the spill, then the refusal, for a window
    /// the session chose and one the user set, with `kv.overflow` off and on, in every room shape:
    /// the window fits, fits only cut, fits only below the minimum, and fits nowhere. A q8_0 cache
    /// is no rung: where f16 does not fit the answer is a clamp, a spill or a refusal, never a
    /// lower precision.
    #[test]
    fn post_load_ctx_clamps_before_it_spills() {
        use super::CtxRung::{Refuse, Serve, Spill};
        let min = super::MIN_SESSION_CTX;
        let want = 8 * min;
        let pre = |explicit, overflow, fit| super::post_load_ctx(want, explicit, overflow, fit);
        // (room, f16 fit, [auto off, auto overflow, explicit off, explicit overflow]).
        let rooms = [
            ("fits", want, [Serve(want); 4]),
            (
                "fits only cut",
                5 * min,
                [Serve(5 * min), Serve(5 * min), Serve(want), Spill(want)],
            ),
            (
                "below the minimum",
                min / 2,
                [Refuse, Spill(min), Serve(want), Spill(want)],
            ),
            (
                "nothing fits",
                0,
                [Refuse, Spill(min), Serve(want), Spill(want)],
            ),
        ];
        for (room, fit, expect) in rooms {
            let got = [
                pre(false, false, fit),
                pre(false, true, fit),
                pre(true, false, fit),
                pre(true, true, fit),
            ];
            assert_eq!(
                got, expect,
                "{room}: [auto, auto + overflow, explicit, explicit + overflow]"
            );
        }
    }

    /// The order the default context takes its footprints in: the resident rung stands when it is
    /// a window served or a spill that passes the room and host checks, even where a streamed
    /// footprint would serve a window; only a refusal, or a resident spill that fails a check,
    /// retakes the fit with the weights paged or streamed, and there a window served is taken as
    /// it is and a spill is taken when it passes at the lighter footprint's own room.
    #[test]
    fn a_resident_spill_that_passes_beats_a_streamed_serve() {
        use super::CtxRung::{Refuse, Serve, Spill};
        let min = super::MIN_SESSION_CTX;
        let want = 8 * min;
        let resident_spill = super::post_load_ctx(want, false, true, 0);
        let resident_refuse = super::post_load_ctx(want, false, false, 0);
        assert_eq!((resident_spill, resident_refuse), (Spill(min), Refuse));
        let streamed_serve = super::post_load_ctx(want, false, true, 5 * min);
        assert_eq!(streamed_serve, Serve(5 * min));
        // A window the resident weights serve, or a resident spill that passes: no retake, so the
        // streamed serve is never reached.
        assert!(!super::retake_needed(Serve(want), false));
        assert!(!super::retake_needed(Serve(3 * min), false));
        assert!(!super::retake_needed(resident_spill, false));
        // A resident spill that fails the room or host check, or a refusal: retaken, and the
        // streamed serve is taken.
        assert!(super::retake_needed(resident_spill, true));
        assert!(super::retake_needed(resident_refuse, false));
        assert!(super::adopt_retake(streamed_serve, false));
        // Both spill: the retake's spill is taken only when it passes at its own footprint.
        assert!(super::adopt_retake(resident_spill, false));
        assert!(!super::adopt_retake(resident_spill, true));
        // A retake that refuses is never taken. The retake is fitted with the resident rung's own
        // spill flag, so a resident refusal (spill off) is never retaken into a spill: that pair
        // cannot occur and is not asserted.
        assert!(!super::adopt_retake(Refuse, false));
    }

    /// An `INFR_CACHE` percentage is of the allocatable room (plan 13 S3), not of the free figure the
    /// guard keeps its headroom inside, nor of the device's total: on the reference box `100%` is
    /// exactly the bytes the allocator can still hand out. An absolute size is taken as given.
    #[test]
    fn paging_cache_percentage_is_of_the_allocatable_room() {
        use infr_core::SizeSpec::{Bytes, Percent};
        let vram = xtx(XTX_FREE);
        assert!(vram.alloc_room() < vram.available && vram.available < vram.total);
        assert_eq!(super::paging_cache_budget(Percent(1.0), &vram), xtx_room());
        assert_eq!(
            super::paging_cache_budget(Percent(0.5), &vram),
            (xtx_room() as f64 * 0.5) as u64
        );
        assert_eq!(super::paging_cache_budget(Bytes(19 << 30), &vram), 19 << 30);
    }

    /// The re-clamp never lowers the KV precision: on a room where an f16 cache leaves less than
    /// the minimum and a q8_0 one would not, a Vulkan session whose user set no format is refused
    /// (it is not switched to q8_0 and nothing is pinned), with the way out named: a smaller
    /// window, an explicit q8_0 cache, the CPU backend and the spill switch. A user who set q8_0
    /// gets the window that holds.
    #[test]
    fn reclamp_never_switches_to_q8_on_its_own() {
        let cfg = gemma3_12b();
        let (f16, q8) = ((DType::F16, DType::F16), (DType::Q8_0, DType::Q8_0));
        let min = super::MIN_SESSION_CTX;
        let ec = EngineConfig::default();
        let cands = super::ubatch_candidates(&ec);
        let need = |(k, v): (DType, DType), ctx: usize| {
            cands
                .iter()
                .map(|&ub| {
                    super::kv_bytes_estimate_fmt(&cfg, ctx, true, ub, super::KvAlign::NONE, k, v)
                        + super::dense_act_reserve_at(&cfg, ctx, ub)
                })
                .min()
                .expect("the ladder is not empty")
        };
        // Exactly the minimum in q8_0, which f16 cannot hold.
        let room = super::POST_KV_DEVICE_RESERVE + need(q8, min);
        assert!(
            need(f16, min) > need(q8, min),
            "f16 must miss where q8_0 holds"
        );
        let want = 32768;

        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let msg =
            super::reclamp_ctx_to_live_room(&RoomOnly::vulkan(room), &cfg, &ec, want, f16.0, f16.1)
                .expect_err("f16 leaves less than the minimum and nothing lowers it")
                .to_string();
        for way_out in [
            "--ctx N / INFR_CTX=N",
            "INFR_KV_TYPE_K=q8_0",
            "INFR_DEV=cpu",
            "INFR_KV_OVERFLOW",
        ] {
            assert!(msg.contains(way_out), "{way_out} missing from: {msg}");
        }
        let msg = super::reclamp_ctx_to_live_room(
            &RoomOnly::new(Some(room)),
            &cfg,
            &ec,
            want,
            f16.0,
            f16.1,
        )
        .expect_err("a backend with a room is refused alike")
        .to_string();
        assert!(msg.contains("INFR_KV_TYPE_K=q8_0"), "{msg}");

        // The user's own q8_0 cache is priced as such and holds the minimum.
        let mut user_q8 = EngineConfig::default();
        user_q8.kv.type_k = Some(DType::Q8_0);
        user_q8.kv.type_k_specified = true;
        user_q8.kv.type_v = Some(DType::Q8_0);
        user_q8.kv.type_v_specified = true;
        let live = super::reclamp_ctx_to_live_room(
            &RoomOnly::vulkan(room),
            &cfg,
            &user_q8,
            want,
            q8.0,
            q8.1,
        )
        .expect("the user's q8_0 cache holds the minimum");
        assert_eq!((live.k_fmt, live.v_fmt), q8);
        assert!((min..want).contains(&live.ctx), "{}", live.ctx);
    }

    /// The arena floor's rounding goes the safe way: never above what the arena's first-fit
    /// placement commits for the same units in any order (a fit priced with it never counts memory
    /// the arena will not commit for them), never below the units' own rounded bytes, and equal to
    /// the placement where the shared blocks pack whole — with the arena's blocks at their usual
    /// floor and on a device whose `maxMemoryAllocationSize` caps them below it.
    ///
    /// `first_fit` is a hand copy of `VulkanBackend::bda_weight_alloc`'s placement, cap included,
    /// so a change there is not seen here; the GPU test `arena_commits_its_floor_for_a_model`
    /// compares the floor with the real arena's blocks.
    /// The pre-load fit prices a native EXL3 model as the runner uploads it: each linear unfused,
    /// as its trellis and its two sign vectors, one scratch of the largest `W_hat` beside them, the
    /// head dense. The dense modes keep the fused gate/up unit and price the dense weight.
    #[test]
    fn upload_units_price_native_exl3_as_it_is_uploaded() {
        let t = |name: &str, dtype, shape: &[usize], nbytes| infr_core::TensorInfo {
            name: name.into(),
            shape: shape.to_vec(),
            dtype,
            offset: 0,
            nbytes,
        };
        let tensors = vec![
            t(
                "blk.0.ffn_gate.weight",
                infr_core::DType::Exl3,
                &[256, 512],
                3 * 16384,
            ),
            t(
                "blk.0.ffn_up.weight",
                infr_core::DType::Exl3,
                &[256, 512],
                3 * 16384,
            ),
            t(
                "output.weight",
                infr_core::DType::Exl3,
                &[256, 1000],
                3 * 32000,
            ),
        ];
        let mut native = super::upload_units_of_tensors(
            &tensors,
            false,
            false,
            infr_core::Exl3Weights::Native,
            |_| true,
        );
        native.sort_unstable();
        let (trellis, sign_in, sign_out) = (3 * 16384, 256 * 4, 512 * 4);
        let mut want = vec![
            trellis,
            sign_in,
            sign_out,
            trellis,
            sign_in,
            sign_out,       // gate, up
            256 * 1000 * 2, // the head, dense F16
            256 * 512 * 2,  // one scratch
        ];
        want.sort_unstable();
        assert_eq!(native, want);
        // Dense, with gate and up fused into one unit and the trellises priced as dense weights.
        let mut dense = super::upload_units_of_tensors(
            &tensors,
            false,
            true,
            infr_core::Exl3Weights::DenseF16,
            |_| true,
        );
        dense.sort_unstable();
        assert_eq!(dense, vec![256 * 1000 * 2, 2 * 256 * 512 * 2]);
        // Only the kept tensors count, the scratch included.
        let only_head = super::upload_units_of_tensors(
            &tensors,
            false,
            false,
            infr_core::Exl3Weights::Native,
            |n| n == "output.weight",
        );
        assert_eq!(only_head, vec![256 * 1000 * 2]);
    }

    #[test]
    fn weight_arena_floor_is_a_lower_bound_on_first_fit() {
        let mib = 1u64 << 20;
        // The arena's block floor (`BDA_BLOCK_MIN`), and the device caps tried: none that binds,
        // and one below the floor.
        let block_floor = 64 * mib;
        for max_alloc in [4096 * mib, 48 * mib] {
            let cost = infr_vulkan::WeightLoadCost {
                align: 256,
                block_min: block_floor.min(max_alloc),
                staging: 0,
            };
            let round = |u: u64| u.max(1).next_multiple_of(cost.align);
            // First-fit over every open block; when none has room, a new block of
            // `max(unit, block floor)` bytes capped at `max_alloc` (a unit past the cap is an
            // error there, and none is generated here).
            let first_fit = |units: &[u64]| -> u64 {
                let mut blocks: Vec<(u64, u64)> = Vec::new(); // (size, cursor)
                for &u in units {
                    let want = round(u);
                    let size = want.max(block_floor).min(max_alloc);
                    assert!(want <= size, "a unit past the device's cap");
                    match blocks
                        .iter_mut()
                        .find(|(size, cursor)| *cursor + want <= *size)
                    {
                        Some((_, cursor)) => *cursor += want,
                        None => blocks.push((size, want)),
                    }
                }
                blocks.iter().map(|&(size, _)| size).sum()
            };
            let packed = [16 * mib, 16 * mib, 100 * mib, 16 * mib, 16 * mib];
            if max_alloc >= 100 * mib {
                // Packs whole: four 16 MiB units share one block, a 100 MiB unit has its own.
                assert_eq!(super::weight_arena_floor(&packed, cost), first_fit(&packed));
                assert_eq!(super::weight_arena_floor(&packed, cost), 164 * mib);
                // A unit of exactly one block is whole, one alignment step less is shared, and a
                // unit is rounded up before it is classed.
                assert_eq!(super::weight_arena_floor(&[64 * mib], cost), 64 * mib);
                assert_eq!(
                    super::weight_arena_floor(&[64 * mib - 256, 1], cost),
                    64 * mib
                );
                assert_eq!(
                    super::weight_arena_floor(&[64 * mib - 1, 1], cost),
                    128 * mib
                );
                assert_eq!(super::weight_arena_floor(&[3], cost), 64 * mib);
            } else {
                // Capped: three 16 MiB units fill one 48 MiB block, the fourth opens another.
                let capped = [16 * mib; 4];
                assert_eq!(super::weight_arena_floor(&capped, cost), first_fit(&capped));
                assert_eq!(super::weight_arena_floor(&capped, cost), 96 * mib);
                assert_eq!(super::weight_arena_floor(&[3], cost), 48 * mib);
            }
            let big = (max_alloc - block_floor.min(max_alloc)).min(200 * mib) + 1;
            for seed in 0..64u64 {
                let units: Vec<u64> = (0..40)
                    .map(|i| {
                        let r = infr_testkit::gguf::splitmix64(seed * 1000 + i);
                        match r % 4 {
                            0 => cost.block_min + r % big,
                            _ => 1 + r % (cost.block_min * 5 / 8),
                        }
                    })
                    .collect();
                let floor = super::weight_arena_floor(&units, cost);
                assert!(
                    floor <= first_fit(&units),
                    "cap {max_alloc}, seed {seed}: floor {floor} above first-fit {}",
                    first_fit(&units)
                );
                let rounded: u64 = units.iter().map(|&u| round(u)).sum();
                assert!(
                    floor >= rounded,
                    "cap {max_alloc}, seed {seed}: floor {floor} below the units' {rounded}"
                );
            }
        }
    }

    /// The KV refuse rung fires only when the buffers the guard checks provably cannot land: past
    /// the room it refuses with the numbers, at the room it lets the session through, and it stays
    /// out of the way wherever the guard is not the last word.
    #[test]
    fn kv_refuse_rung_fires_only_when_the_guard_must_refuse() {
        let (k, v) = (DType::F16, DType::F16);
        let mib = 1usize << 20;
        let sizes = vec![(64 * mib, 64 * mib); 4]; // 512 MiB in guarded buffers
        let need = 512 * mib as u64;
        let call = |sizes: &[(usize, usize)], room: Option<u64>, ec: &EngineConfig| {
            let spill = infr_vulkan::kv_spill_armed(ec.kv.overflow, false, true);
            super::refuse_unallocatable_kv(ec, spill, sizes, room, 32768, k, v, "here", || {
                Some(1024)
            })
        };
        // The spill is on by default and refuses nothing; the refusal is what is left once the
        // user turned it off (or the device cannot spill, below).
        let default = EngineConfig::default();
        call(&sizes, Some(1), &default).expect("the default spills, so it refuses nothing");
        let mut ec = EngineConfig::default();
        ec.kv.overflow = false;

        let err = call(&sizes, Some(need - 1), &ec).expect_err("one byte short must refuse");
        let msg = err.to_string();
        assert!(msg.contains("cannot be served on this device"), "{msg}");
        // Every way out the refusal can still name: a smaller window, an explicit q8_0 cache, the
        // CPU backend and the spill switch.
        for way_out in [
            "--ctx N / INFR_CTX=N",
            "INFR_KV_TYPE_K=q8_0",
            "INFR_DEV=cpu",
            "INFR_KV_OVERFLOW",
        ] {
            assert!(msg.contains(way_out), "{way_out} missing from: {msg}");
        }
        call(&sizes, Some(need), &ec).expect("an exact fit must be allowed");
        call(&sizes, None, &ec).expect("no budget to report: nothing to prove");

        // Sub-MiB buffers are never checked by the guard, so they cannot prove a refusal however
        // many there are.
        let tiny = vec![(mib - 1, mib - 1); 1024];
        call(&tiny, Some(1), &ec).expect("unguarded buffers must not count");

        // KV overflow spills what does not fit; a disabled guard refuses nothing.
        let mut overflow = EngineConfig::default();
        overflow.kv.overflow = true;
        call(&sizes, Some(1), &overflow).expect("INFR_KV_OVERFLOW must not refuse");
        // ...except on a unified-memory device, where the spill takes from the same budget.
        let unified = infr_vulkan::kv_spill_armed(overflow.kv.overflow, true, true);
        assert!(!unified, "a unified-memory device cannot spill");
        super::refuse_unallocatable_kv(
            &overflow,
            unified,
            &sizes,
            Some(1),
            32768,
            k,
            v,
            "",
            || None,
        )
        .expect_err("a unified-memory spill must refuse what the guard would");
        // Overflow off, or the spill would let the sizes through and the assertion could not fail.
        let mut unguarded = EngineConfig::default();
        unguarded.kv.overflow = false;
        unguarded.kernels.vulkan.no_vram_guard = true;
        call(&sizes, Some(1), &unguarded).expect("INFR_NO_VRAM_GUARD must not refuse");
    }

    /// A backend's KV row alignment pads every layer's capacity up to it — the global layers and
    /// the SWA rings alike — and an alignment of 1 (CPU, Vulkan) leaves every size as it was.
    #[test]
    fn kv_row_align_pads_capacity_and_one_changes_nothing() {
        let cfg = gemma3_12b();
        for want in [1usize, 17, 100, 4097] {
            for ring in [false, true] {
                for l in 0..cfg.n_layer {
                    let plain = super::kv_rows_at(&cfg, l, want, ring, 512, KvRowAlign::always(1));
                    let padded =
                        super::kv_rows_at(&cfg, l, want, ring, 512, KvRowAlign::always(16));
                    assert_eq!(padded, plain.next_multiple_of(16), "layer {l}, ctx {want}");
                    assert_eq!(
                        super::kv_layer_alloc_bytes(
                            &cfg,
                            l,
                            want,
                            ring,
                            512,
                            KvRowAlign::always(1),
                            DType::F16,
                            DType::F16
                        ),
                        (
                            super::kv_side_bytes(
                                DType::F16,
                                plain * super::kv_row_elems(&cfg, l).0
                            ),
                            super::kv_side_bytes(
                                DType::F16,
                                plain * super::kv_row_elems(&cfg, l).1
                            ),
                        ),
                        "align 1 must allocate exactly the unpadded rows"
                    );
                }
            }
        }
        // A one-shot context of prompt + reply + 1 that ends inside a block gets the block's rows.
        assert_eq!(
            super::kv_rows_at(&cfg, 0, 101, false, 512, KvRowAlign::always(16)),
            112
        );
    }

    /// A context-gated alignment pads a layer only from its context floor: the sliding-window
    /// ring of a session below the floor keeps its own length (the LFM3 ring case, where padding
    /// rounded the ring up to the context), the same layer in a session at the floor is padded,
    /// and a full-context layer follows the same gate.
    #[test]
    fn kv_rows_at_pads_a_ring_only_from_the_alignment_context_floor() {
        const FLOOR: usize = 8192;
        const TILE: usize = 256;
        const UBATCH: usize = 16;
        let cfg = gemma3_12b();
        let align = KvRowAlign::from_ctx(TILE, FLOOR);
        let ring_layer = (0..cfg.n_layer)
            .find(|&l| cfg.is_swa_layer(l))
            .expect("a window layer");
        let global_layer = (0..cfg.n_layer)
            .find(|&l| !cfg.is_swa_layer(l))
            .expect("a global layer");
        let own = (cfg.swa_window + UBATCH).next_multiple_of(64);
        assert_ne!(own % TILE, 0, "the ring must not already be a whole tile");
        let below = FLOOR - 1;
        assert_eq!(
            super::kv_rows_at(&cfg, ring_layer, below, true, UBATCH, align),
            own
        );
        assert_eq!(
            super::kv_rows_at(&cfg, ring_layer, FLOOR, true, UBATCH, align),
            own.next_multiple_of(TILE)
        );
        assert_eq!(
            super::kv_rows_at(&cfg, global_layer, below, true, UBATCH, align),
            below
        );
        assert_eq!(
            super::kv_rows_at(&cfg, global_layer, FLOOR + 1, true, UBATCH, align),
            (FLOOR + 1).next_multiple_of(TILE)
        );
        assert_eq!(
            super::window_ring_rows(&cfg, below, UBATCH, align),
            Some(own)
        );
    }

    /// A qwen35 model in miniature: DeltaNet layers with a full-attention layer after them.
    fn qwen35_small() -> Config {
        Config {
            n_layer: 4,
            n_embd: 64,
            n_head: 4,
            n_kv: 2,
            head_dim: 16,
            qwen35: true,
            full_attn_interval: 4,
            ssm_d_conv: 4,
            ssm_d_inner: 64,
            ssm_d_state: 16,
            ssm_n_group: 2,
            ssm_dt_rank: 4,
            ..Default::default()
        }
    }

    /// Every KV geometry family the sizing tests cover, by name: recurrent state beside attention
    /// (qwen35; LFM3's short convolutions around a sliding-window layer), sliding-window rings
    /// (gemma3), MLA with and without the lightning indexer's cache, DeepSeek V4's shared K/V row
    /// and compressed tiers, and plain attention.
    fn kv_families() -> Vec<(&'static str, Config)> {
        let lfm3 = Config {
            n_layer: 3,
            n_embd: 64,
            n_head: 4,
            n_kv: 2,
            head_dim: 16,
            lfm3: true,
            shortconv_layers: vec![true, false, true],
            shortconv_l_cache: 4,
            swa_window: 4,
            ..Default::default()
        };
        let deepseek32 = Config {
            deepseek32: true,
            indexer_head_size: 128,
            ..deepseek_v2_lite_kv()
        };
        let deepseek4 = Config {
            n_layer: 5,
            n_embd: 4096,
            n_head: 64,
            n_kv: 1,
            head_dim: 512,
            swa_window: 128,
            indexer_head_size: 128,
            compress_ratios: vec![0, 0, 4, 128, 4],
            deepseek4: true,
            ..Default::default()
        };
        vec![
            ("qwen35", qwen35_small()),
            ("lfm3", lfm3),
            ("gemma3 ring", gemma3_12b()),
            ("mla", deepseek_v2_lite_kv()),
            ("mla + indexer", deepseek32),
            ("deepseek4", deepseek4),
            ("plain", qwen3_14b()),
        ]
    }

    /// Bytes the runner's cold init allocates for one slot, summed from the allocation sites' own
    /// sizers: each layer's two buffers and a V4 layer's compressed buffers.
    fn cold_init_bytes(
        cfg: &Config,
        ctx: usize,
        ring: bool,
        ubatch: usize,
        row_align: KvRowAlign,
        k_fmt: DType,
        v_fmt: DType,
    ) -> usize {
        (0..cfg.n_layer)
            .map(|l| {
                let (k, v) =
                    super::kv_layer_alloc_bytes(cfg, l, ctx, ring, ubatch, row_align, k_fmt, v_fmt);
                let comp: usize = super::dsv4_comp_bufs(cfg, l, ctx, k_fmt)
                    .iter()
                    .map(super::Dsv4CompBuf::bytes)
                    .sum();
                k + v + comp
            })
            .sum()
    }

    /// Bytes of a slot's recurrent-state snapshot, from the config alone: a second f32 copy of
    /// every recurrent layer's two state buffers.
    fn snapshot_bytes(cfg: &Config) -> usize {
        (0..cfg.n_layer)
            .filter_map(|l| cfg.recurrent_state_elems(l))
            .map(|(k, v)| (k + v) * 4)
            .sum()
    }

    /// The estimate is the sum of what a slot allocates, for any geometry: each layer's two cache
    /// buffers as the runner and `SeamKv::fork` size them (`kv_layer_alloc_bytes`), a V4
    /// compressed layer's buffers as `alloc_dsv4_comp_bufs` sizes them, and a second copy of each
    /// recurrent layer's state for its snapshot, every buffer rounded up to the allocator's byte
    /// alignment. Seeded draws over [`kv_families`], contexts, chunk heights, row and byte
    /// alignments and per-side formats. An estimate that pads a row, drops the snapshot or rounds
    /// a sum instead of each buffer differs from the sum.
    #[test]
    fn kv_estimate_is_the_sum_of_the_slot_allocations() {
        let formats = [
            DType::F16,
            DType::Q8_0,
            DType::F32,
            DType::Q4_0,
            DType::Turbo3,
        ];
        // No rounding; a word; the integrated GPU's 4 KiB pages; 2 MiB pages from 2 MiB with 4
        // KiB below and a cost per allocation.
        let costs = [
            super::KvAllocCost::IDENTITY,
            super::KvAllocCost::new(16, 16, u64::MAX, 0),
            super::KvAllocCost::new(4096, 4096, 2 << 20, 0),
            super::KvAllocCost::new(4096, 2 << 20, 2 << 20, 512),
        ];
        let mut rng = infr_core::pager::shapes::XorShift64::new(0x5eed_4b56);
        let (mut recurrent, mut ringed, mut compressed, mut mixed, mut rounded) = (0, 0, 0, 0, 0);
        for (name, cfg) in &kv_families() {
            for _ in 0..200 {
                let ctx = match rng.below(4) {
                    0 => rng.below(3),
                    1 => 1 + rng.below(200),
                    _ => 1 + rng.below(1 << 18),
                };
                let ring = rng.below(2) == 1;
                let ubatch = [8, 128, 512, 1024][rng.below(4)];
                let align = super::KvAlign {
                    rows: KvRowAlign::always([1, 16, 64][rng.below(3)]),
                    commit: costs[rng.below(costs.len())],
                };
                let k_fmt = formats[rng.below(formats.len())];
                let v_fmt = formats[rng.below(formats.len())];
                let committed = |b: usize| align.commit.committed(b as u64) as usize;
                let mut want = 0usize;
                let mut pairs = Vec::new();
                for l in 0..cfg.n_layer {
                    let (k, v) = super::kv_layer_alloc_bytes(
                        cfg, l, ctx, ring, ubatch, align.rows, k_fmt, v_fmt,
                    );
                    pairs.push((k, v));
                    want += committed(k) + committed(v);
                    rounded += usize::from(committed(k) != k || committed(v) != v);
                    if cfg.is_recurrent_layer(l) {
                        want += committed(k) + committed(v);
                        recurrent += 1;
                    }
                    let comp = super::dsv4_comp_bufs(cfg, l, ctx, k_fmt);
                    compressed += comp.len();
                    want += comp.iter().map(|b| committed(b.bytes())).sum::<usize>();
                    ringed += usize::from(
                        super::kv_rows_at(cfg, l, ctx, ring, ubatch, align.rows)
                            < align.rows.capacity(ctx, ctx),
                    );
                }
                mixed += usize::from(k_fmt != v_fmt);
                // The runner's cold init allocates its K/V pairs from the head of this list.
                let init: Vec<(usize, usize)> =
                    super::kv_init_allocs(cfg, ctx, ring, ubatch, align.rows, k_fmt, v_fmt)
                        .collect();
                assert_eq!(
                    &init[..cfg.n_layer],
                    &pairs[..],
                    "{name}: the pairs lead the list"
                );
                assert_eq!(
                    super::kv_bytes_estimate_fmt(cfg, ctx, ring, ubatch, align, k_fmt, v_fmt),
                    want as u64,
                    "{name}: ctx {ctx}, ring {ring}, chunk {ubatch}, {align:?}, {k_fmt:?}/{v_fmt:?}"
                );
            }
        }
        assert!(
            recurrent > 0 && ringed > 0 && compressed > 0 && mixed > 0 && rounded > 0,
            "the draws missed a family: {recurrent} recurrent layers, {ringed} ringed, \
             {compressed} compressed buffers, {mixed} mixed-format draws, {rounded} rounded layers"
        );
    }

    /// Each side is sized in its own format, by hand. `INFR_KV_TYPE_K=q8_0` with V at f16 on a
    /// plain layer of 2 KV heads x 64: at 1000 rows, K is 128 000 elements in 34-byte blocks of
    /// 32 and V is 128 000 f16. At a row alignment of 16 the rows are 1008; on an MLA model with
    /// the indexer cache the two sides also differ in width (576 and 128 elements), so a swap of
    /// the formats changes the estimate too. A byte alignment rounds each buffer, not their sum.
    #[test]
    fn kv_sizes_price_each_side_in_its_own_format() {
        let plain = Config {
            n_layer: 1,
            n_embd: 256,
            n_head: 4,
            n_kv: 2,
            head_dim: 64,
            ..Default::default()
        };
        let (k8, v16) = (DType::Q8_0, DType::F16);
        assert_eq!(
            super::kv_layer_alloc_bytes(
                &plain,
                0,
                1000,
                false,
                512,
                KvRowAlign::always(1),
                k8,
                v16
            ),
            (136_000, 256_000)
        );
        assert_eq!(
            super::kv_bytes_estimate_fmt(&plain, 1000, false, 512, super::KvAlign::NONE, k8, v16),
            392_000
        );
        let page = super::KvAlign {
            rows: KvRowAlign::always(1),
            commit: super::KvAllocCost::new(4096, 4096, u64::MAX, 0),
        };
        assert_eq!(
            super::kv_bytes_estimate_fmt(&plain, 1000, false, 512, page, k8, v16),
            139_264 + 258_048
        );
        // Classes and a cost per allocation: K (136 000 B) is below a 200 000-byte boundary and
        // rounds to 4 KiB, V (256 000 B) is above it and rounds to 64 KiB (262 144), and each
        // buffer adds 100 bytes.
        let classes = super::KvAlign {
            rows: KvRowAlign::always(1),
            commit: super::KvAllocCost::new(4096, 65_536, 200_000, 100),
        };
        assert_eq!(
            super::kv_bytes_estimate_fmt(&plain, 1000, false, 512, classes, k8, v16),
            139_264 + 100 + 262_144 + 100
        );
        assert_eq!(
            super::kv_layer_alloc_bytes(
                &plain,
                0,
                1000,
                false,
                512,
                KvRowAlign::always(16),
                k8,
                v16
            ),
            (137_088, 258_048)
        );
        let mla = Config {
            deepseek32: true,
            indexer_head_size: 128,
            ..deepseek_v2_lite_kv()
        };
        let rows16 = super::KvAlign {
            rows: KvRowAlign::always(16),
            commit: super::KvAllocCost::IDENTITY,
        };
        // Per layer: 1008 x 576 q8_0 = 616 896 bytes of K, 1008 x 128 f16 = 258 048 of V.
        assert_eq!(
            super::kv_bytes_estimate_fmt(&mla, 1000, false, 512, rows16, k8, v16),
            27 * (616_896 + 258_048)
        );
    }

    /// The MoE expert-placement budget holds back the KV cache the runner will allocate, so it
    /// prices the (K, V) pair the runner resolved — not one format for both sides. Pricing a
    /// single format is wrong in both directions: an explicit `INFR_KV_TYPE_K/_V=f32` pair
    /// allocates 4 B/elem but reserved 2, so the expert arena is sized against a cache twice the
    /// real one and the over-commit lands on the alloc-time VRAM guard; an explicit q8_0 pair
    /// allocates ~1.06 B/elem but reserved 2, paging experts for room the cache never took.
    ///
    /// One plain layer of 2 KV heads x 64 is 128 elements a side, and at 1000 rows with no
    /// rounding: f16 256 000 B a side, f32 512 000, q8_0 4000 blocks x 34 = 136 000.
    ///
    /// An unset pair is the f16 pair a Vulkan session allocates; a named one is priced as named.
    #[test]
    fn moe_budget_prices_the_kv_pair_the_runner_allocates() {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let cfg = Config {
            n_layer: 1,
            n_embd: 256,
            n_head: 4,
            n_kv: 2,
            head_dim: 64,
            ..Default::default()
        };
        let (ctx, ub) = (1000usize, 512usize);
        let pair = |k: Option<DType>, v: Option<DType>| EngineConfig {
            kv: infr_core::config::KvCfg {
                type_k: k,
                type_k_specified: k.is_some(),
                type_v: v,
                type_v_specified: v.is_some(),
                ..Default::default()
            },
            ..Default::default()
        };
        // The MoE binder's own budget term, which the expert placement subtracts.
        let estimate = |ec: &EngineConfig| {
            super::moe_kv_estimate(&cfg, ec, ctx, false, ub, super::KvAlign::NONE)
        };
        assert_eq!(estimate(&pair(None, None)), 512_000, "f16, both sides");
        assert_eq!(
            estimate(&pair(Some(DType::F32), Some(DType::F32))),
            1_024_000,
            "f32 prices 4 B/elem on both sides"
        );
        assert_eq!(
            estimate(&pair(Some(DType::Q8_0), Some(DType::Q8_0))),
            272_000,
            "q8_0 prices 34 B per 32 elems, ~half of f16"
        );
        assert_eq!(
            estimate(&pair(Some(DType::Q8_0), None)),
            392_000,
            "an explicit K alone leaves V at f16"
        );
    }

    /// The refuse rung's floor is what the runner's cold init allocates and the fit's estimate
    /// adds the recurrent-state snapshot to it. At the floor's own choices (the cheapest format,
    /// the ring wherever one is possible, the shortest chunk), for every family: the floor is the
    /// init's bytes exactly, and the estimate is those plus the snapshot, which only the recurrent
    /// families have.
    #[test]
    fn kv_floor_is_the_cold_init_and_the_estimate_adds_the_snapshot() {
        let ec = EngineConfig::default();
        let want = 2048;
        let ub = super::ubatch_candidates(&ec)
            .into_iter()
            .min()
            .expect("a chunk height");
        for (name, cfg) in &kv_families() {
            let ring = super::kv_ring_wanted(cfg, &ec);
            // Asked for f16, the floor prices q8_0, the cheaper format the runner can fall to.
            let floor: usize = super::kv_floor_alloc_bytes(
                cfg,
                &ec,
                want,
                1,
                KvRowAlign::always(1),
                DType::F16,
                DType::F16,
            )
            .iter()
            .map(|&(k, v)| k + v)
            .sum();
            let init = cold_init_bytes(
                cfg,
                want,
                ring,
                ub,
                KvRowAlign::always(1),
                DType::Q8_0,
                DType::Q8_0,
            );
            assert_eq!(floor, init, "{name}: the floor is the cold init");
            let snapshot = snapshot_bytes(cfg);
            assert_eq!(
                snapshot > 0,
                matches!(*name, "qwen35" | "lfm3"),
                "{name}: a snapshot"
            );
            let estimate = super::kv_bytes_estimate_fmt(
                cfg,
                want,
                ring,
                ub,
                super::KvAlign::NONE,
                DType::Q8_0,
                DType::Q8_0,
            );
            assert_eq!(
                estimate,
                (init + snapshot) as u64,
                "{name}: the estimate adds the snapshot"
            );
        }
    }

    /// The pre-load floor must never price more than any cache the runner's cold init can still
    /// allocate — that is what lets the refuse rung read it before a weight is loaded without ever
    /// refusing a run that would have worked. Every family, both formats the runner falls back to,
    /// every chunk height placement may settle on, ring on and off, and three row alignments.
    #[test]
    fn kv_floor_never_exceeds_a_cache_the_runner_could_allocate() {
        let ec = EngineConfig::default();
        let want = 32768;
        let total =
            |sizes: Vec<(usize, usize)>| -> usize { sizes.iter().map(|&(k, v)| k + v).sum() };
        for (name, cfg) in &kv_families() {
            for row_align in [
                KvRowAlign::always(1),
                KvRowAlign::always(16),
                KvRowAlign::from_ctx(256, 8192),
            ] {
                let floor = |n: usize, dt: DType| {
                    total(super::kv_floor_alloc_bytes(
                        cfg, &ec, want, n, row_align, dt, dt,
                    ))
                };
                let f16 = floor(1, DType::F16);
                for ub in super::ubatch_candidates(&ec) {
                    for ring in [false, true] {
                        for dt in [DType::F16, DType::Q8_0] {
                            let exact = cold_init_bytes(cfg, want, ring, ub, row_align, dt, dt);
                            assert!(
                                f16 <= exact,
                                "{name}: floor {f16} > the {dt:?} cache at chunk {ub}, ring \
                                 {ring}, row align {row_align:?} ({exact})"
                            );
                        }
                    }
                }
                assert_eq!(
                    floor(2, DType::F16),
                    2 * f16,
                    "{name}: each slot owns a cache"
                );
            }
        }
        let gemma3 = gemma3_12b();
        let floor = |dt: DType| {
            total(super::kv_floor_alloc_bytes(
                &gemma3,
                &ec,
                want,
                1,
                KvRowAlign::always(1),
                dt,
                dt,
            ))
        };
        assert!(
            floor(DType::Turbo2) < floor(DType::F16),
            "a requested format cheaper than q8_0 is the floor"
        );
    }

    #[test]
    fn placement_pins_are_per_scope_not_process_global() {
        // The multi-model fix: two independent sessions' pins are isolated. Session A pins a chunk;
        // inside A's scope the readers see it, and OUTSIDE any scope (or in a fresh
        // session B's scope) they are unset — the old process-global `OnceLock` leaked A's decision
        // into B (a silent no-op `.set()`).
        let a = std::sync::Arc::new(PlacementPins::default());
        let b = std::sync::Arc::new(PlacementPins::default());
        {
            let _sa = PlacementScope::enter(a.clone());
            super::pin_ubatch(512);
            assert_eq!(a.ubatch.load(std::sync::atomic::Ordering::Relaxed), 512);
        }
        {
            let _sb = PlacementScope::enter(b.clone());
            assert_eq!(
                b.ubatch.load(std::sync::atomic::Ordering::Relaxed),
                0,
                "B must NOT inherit A's chunk"
            );
        }
    }

    /// [`super::repin_ubatch_lower`] lowers a chunk another decision pinned and cannot raise one:
    /// a taller repin is ignored, so the re-clamp can only buy context with a shorter chunk.
    #[test]
    fn repin_ubatch_lower_lowers_and_never_raises() {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let ec = EngineConfig::default();
        assert_eq!(super::ubatch_rows(&ec), 1024, "nothing pinned");
        super::pin_ubatch(512);
        assert_eq!(super::ubatch_rows(&ec), 512, "the sweep's pin");
        super::repin_ubatch_lower(256);
        assert_eq!(super::ubatch_rows(&ec), 256, "a lower repin wins");
        super::repin_ubatch_lower(1024);
        assert_eq!(
            super::ubatch_rows(&ec),
            256,
            "a taller repin must not raise the chunk"
        );
    }
}

// The integration tests' restatement of the residency arithmetic above, held equal to it here.
#[cfg(test)]
#[path = "../../tests/support/placement_room.rs"]
mod placement_room;

#[cfg(test)]
mod placement_room_tests {
    use super::placement_room as restated;
    use super::Config;

    /// The integration tests price a resident run with `tests/support/placement_room.rs`, which
    /// restates private items of this module; each must stay what it restates.
    #[test]
    fn the_tests_restated_residency_arithmetic_is_the_placements() {
        assert_eq!(restated::ACT_RESERVE_PAD, super::ACT_RESERVE_PAD);
        assert_eq!(
            restated::POST_KV_DEVICE_RESERVE,
            super::POST_KV_DEVICE_RESERVE
        );
        // …which is the generic default the tuning parameters and a bare snapshot carry
        // (`memory.post_kv_reserve_mib`), so a device with no row sizes it exactly as this seam
        // does when no snapshot is available.
        assert_eq!(
            super::POST_KV_DEVICE_RESERVE,
            infr_vulkan::VramInfo::default().post_kv_reserve
        );
        // The restated 2% is the generic `memory.weight_overhead_bp`.
        assert_eq!(
            super::PRELOAD_WEIGHT_OVERHEAD_DENOM / restated::PRELOAD_WEIGHT_OVERHEAD_DIV,
            u64::from(infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP)
        );
        assert_eq!(
            infr_vulkan::VramInfo::default().weight_overhead_bp,
            infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP
        );
        for bytes in [0u64, 1, 25, 26, 1 << 20, 17_340 * (1 << 20)] {
            assert_eq!(
                restated::with_preload_weight_overhead(bytes),
                super::with_preload_weight_overhead(bytes, infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP)
            );
        }
        // Each at the same vocabulary, which the reserve prices as the decode logits row.
        let vocab = 151_936;
        // (n_ff, n_embd, n_head, head_dim, head_dim_swa, swa_window, experts): a uniform
        // head-dim-128 model, a uniform head-dim-256 sliding-window one, one whose two head dims
        // differ, and two MoE shapes, `experts` being (n_used, n_ff_exp).
        let shapes = [
            (17408, 5120, 40, 128, 128, 0, None),
            (15360, 3840, 16, 256, 256, 1024, None),
            (21504, 5376, 32, 512, 256, 1024, None),
            (6144, 2048, 16, 128, 128, 512, None),
            (12288, 2560, 20, 128, 128, 0, Some((6, 1536))),
            (16384, 5120, 40, 128, 128, 0, Some((1, 8192))),
        ];
        for (n_ff, n_embd, n_head, head_dim, head_dim_swa, swa_window, experts) in shapes {
            let cfg = Config {
                vocab,
                n_ff,
                n_embd,
                n_head,
                head_dim,
                head_dim_swa,
                swa_window,
                moe: experts.map(|(n_used, n_ff_exp)| {
                    super::seam_helper_tests::test_moe(64, n_used, n_ff_exp)
                }),
                ..Default::default()
            };
            let shape = restated::PlainShape {
                vocab,
                n_ff,
                n_embd,
                n_head,
                head_dim,
                head_dim_swa,
                swa_window,
                experts,
            };
            for (ctx, ubatch) in [(1, 1), (39, 1024), (512, 1024), (4096, 256), (131072, 1024)] {
                assert_eq!(
                    restated::dense_act_reserve_at(&shape, ctx, ubatch),
                    super::dense_act_reserve_at(&cfg, ctx, ubatch),
                    "shape {n_ff}/{n_embd}/{n_head}/{head_dim}/{head_dim_swa}/{swa_window}/\
                     {experts:?} at ctx {ctx}, ubatch {ubatch}"
                );
            }
        }
    }
}
