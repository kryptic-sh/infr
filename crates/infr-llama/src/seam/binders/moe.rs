//! The Vulkan binder that places MoE experts.

use super::*;
use bind::{MoeBinder, PageReleaser};
#[cfg(test)]
pub use dense::DenseStreamParams;
#[cfg(test)]
pub use dense::decide_dense_residency;
#[cfg(test)]
pub use dense::decide_dense_stream_budget;
use dense::{DensePlacement, DensePlan, place_dense};
use expert::{MoeHost, install_moe_pager, moe_placement};

mod bind;
mod dense;
mod expert;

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
pub fn vulkan_moe_binder<'a>(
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
    //   1. `INFR_CACHE=<size>` EXPLICIT override — force every expert layer through the pager, the
    //      [`unpaged_expert_layers`] aside, with that byte budget, regardless of whether the banks
    //      would fit resident. Lets a caller (or a test) force the paged path deterministically
    //      instead of depending on this box's free VRAM — see the `gpu_seam_paged_moe_matches_*`
    //      tests. The value is the shared size grammar (`infr_core::parse_size`): plain bytes,
    //      `k/m/g/t` 1024-suffixes (`INFR_CACHE=19g`), or a percentage of the allocatable room at
    //      first load (`INFR_CACHE=80%`; [`paging_cache_budget`]: free VRAM less the guard's
    //      headroom).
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
        unpaged: unpaged_expert_layers(g, cfg),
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
