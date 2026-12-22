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
mod job;
pub(crate) mod logits;
pub mod model;
mod routing;
mod runner;
mod sc;
mod weights;
pub(crate) mod wshape;

pub(crate) use job::ForwardJob;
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
            ForwardJob {
                prebound: res.bound.as_ref(),
                constraint,
                req,
                ..Default::default()
            },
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
/// KV reuse on the agnostic seam.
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
        vk,
        &*bind,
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
        ForwardJob {
            constraint,
            req,
            ..Default::default()
        },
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
    let native = exl3.rotates() && !g.exl3_weights().is_empty();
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
    // Paging rides the adapter's paged executor split (`execute_static`'s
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
        ForwardJob::default(),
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
        ForwardJob {
            constraint,
            req,
            ..Default::default()
        },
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
        ForwardJob {
            verify: Some(&mut logits),
            ..Default::default()
        },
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
        ForwardJob {
            logits_out: Some(&mut logits),
            ..Default::default()
        },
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
        ForwardJob {
            logits_out: Some(&mut logits),
            h_out: Some(&mut h),
            ..Default::default()
        },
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
        ForwardJob {
            verify: Some(&mut logits),
            h_out: Some(&mut h),
            ..Default::default()
        },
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
        ForwardJob {
            logits_out: Some(&mut logits),
            ..Default::default()
        },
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
        ForwardJob {
            verify: Some(&mut logits),
            ..Default::default()
        },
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
    /// The PCI device id (`DeviceFacts::device_id`), which tells cards of one architecture bucket
    /// apart; `None` on the CPU or backends without a tuning device table.
    pub device_id: Option<u32>,
    /// Whether the GPU is integrated (`DeviceFacts::integrated`); `None` on the CPU or backends
    /// without a tuning device table.
    pub device_integrated: Option<bool>,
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
    /// Whether the runner built an EXL3 model's linears between their rotations, gate and up
    /// unfused ([`infr_core::Exl3Weights::rotates`]); `false` for a model with no EXL3 weight.
    pub native_exl3: bool,
    /// The prefill chunk height; `None` leaves the backend's own.
    pub ubatch: Option<usize>,
}

/// Drive `prompt` and then `n_steps` forced tokens through `be`, capturing the logits at every
/// position, on the production paths: one ORDINARY batched prefill of `prompt[..len-1]` (chunked
/// at the engine's `device.ubatch`; the LM head is added over its rows through
/// `ForwardJob::prefill_logits`, nothing else changes), then one per-token decode step per
/// position from `len-1` on, each a warm call on the same session that feeds exactly the one new
/// token, so it reads KV written by the prefill and by every earlier decode step.
/// `next(step, row)` picks the token fed after each decode row: the reference's greedy argmax, or
/// the reference's recorded token when the backend under test is forced along it.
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
        ForwardJob {
            prefill_logits: (head != PrefillHead::Off).then_some(&mut tap),
            route: route_tap.as_mut(),
            ..Default::default()
        },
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
            ForwardJob {
                logits_out: Some(&mut row),
                route: route_tap.as_mut(),
                ..Default::default()
            },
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
        device_id: None,
        device_integrated: None,
        routing,
        chunk_starts,
        precision: None,
        shape: GraphShape {
            combined_gu: be.capabilities().combined_gu,
            gated_rmsnorm: be.capabilities().gated_rmsnorm && ec.kernels.gated_rmsnorm,
            native_exl3: be.capabilities().exl3.rotates() && !g.exl3_weights().is_empty(),
            ubatch: Some(ubatch_rows(ec)),
        },
    })
}

/// [`forced_run`] on a fresh CPU backend (`reference` picks `kernels.cpu.reference`). With
/// `emulated`, the backend is an emulated reference ([`CpuBackend::reference_emulating`]) that
/// reports the GPU run's `combined_gu`, `gated_rmsnorm` and `native_exl3` and runs at its prefill
/// chunk height ([`GraphShape`]), so the runner builds that run's graphs. What holds it to them is
/// the emulation itself: a graph whose id or ops the GPU run's report does not hold is refused
/// when it executes.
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
        shape.native_exl3,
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
    out.device_id = Some(vk.tuning_report().device.device_id);
    out.device_integrated = Some(vk.tuning_report().device.integrated);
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
        ForwardJob::default(),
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
        ForwardJob {
            logits_out: Some(&mut row),
            ..Default::default()
        },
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
#[path = "e2b_ipl_rows_tests.rs"]
mod e2b_ipl_rows_tests;

/// Longest shared prefix of the cached tokens and the new prompt (the KV rows that stay valid).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

#[cfg(test)]
#[path = "bda_cap_tests.rs"]
mod bda_cap_tests;

#[cfg(test)]
#[path = "seam_helper_tests.rs"]
mod seam_helper_tests;

// The integration tests' restatement of the residency arithmetic above, held equal to it here.
#[cfg(test)]
#[path = "../../tests/support/placement_room.rs"]
mod placement_room;

#[cfg(test)]
#[path = "placement_room_tests.rs"]
mod placement_room_tests;

#[cfg(test)]
#[path = "exl3_emulated_tests.rs"]
mod exl3_emulated_tests;
