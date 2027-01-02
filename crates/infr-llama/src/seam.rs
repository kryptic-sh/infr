//! The model runner behind every backend: it builds and drives the agnostic decode
//! [`infr_core::graph::Graph`] through a [`Backend`], assembling the layer graph, uploading
//! weights and stepping the KV cache.
//!
//! `weights` holds the per-layer weight-handle structs and the uploaded weights; `session_state` a
//! conversation slot's KV cache and IO buffers; `recurrent_ckpt` its recurrent-state snapshot;
//! `sc` the DiffusionGemma self-conditioning pieces; `runner` the backend-generic
//! `generate_dense_backend` and its `DecodeHandles`. `host_tier` prices the host DRAM tier;
//! `placement` decides the prefill chunk and layer-major; `kv_size` sizes the KV cache and
//! `kv_spill` spills it; `stream_fit` fits a dense load; `moe_fit` budgets the expert banks and
//! `moe_promote` promotes them; `verify` and `forced` hold the `verify_*` entries and the forced
//! runs; `binders` holds the weight binders. This file keeps the thin per-backend entry wrappers
//! and the small shared helpers every submodule reaches into.

use crate::{Config, EngineConfig, GenStats, PerLayerEmbd, dequant_block};
use anyhow::{Result as AResult, anyhow};
use infr_core::WeightSource;
use infr_core::backend::{
    Backend, Buffer, BufferUsage, DeviceMemory, KvAllocCost, KvRowAlign, PagedMoeLayer,
};
use infr_core::tensor::DType;
use infr_cpu::CpuBackend;
use infr_gguf::{Gguf, TensorBytes};

mod bench_depth;
mod binders;
mod dsv41_emit;
mod dsv4_emit;
mod dsv4_plan;
mod exl3;
mod forced;
mod host_tier;
mod job;
mod kv_size;
mod kv_spill;
pub(crate) mod logits;
pub mod model;
mod moe_banks;
#[cfg(vulkan_backend)]
mod moe_fit;
mod moe_promote;
mod placement;
mod recurrent_ckpt;
mod routing;
mod runner;
mod sc;
mod session_state;
#[cfg(vulkan_backend)]
mod stream_fit;
#[cfg(vulkan_backend)]
mod stream_groups;
#[cfg(vulkan_backend)]
mod upload_order;
mod verify;
mod weights;
pub(crate) mod wshape;

pub use job::SharedKvLayerData;
pub(crate) use job::{EmbedTap, ForwardJob, LayerTaps, SharedKvTap};
pub use routing::Routing;
pub use runner::{
    DflashCpuSession, DflashDraftOutput, DflashSession, Eagle3CpuSession, Eagle3Session,
    Eagle3StepOutput, Gemma4AssistantCpuSession, Gemma4AssistantSession, Gemma4AssistantStepOutput,
    refuse_unimplemented_arch, refuse_unimplemented_arch_on,
};
pub(crate) use runner::{generate_dense_backend, is_norm_weight, widen_to_f32_bytes};
pub use sc::{DenoiseOutcome, EbReduced};
pub(crate) use sc::{DenoiseReq, DeviceStepReq, ScLogits};
pub(crate) use weights::{BoundWeights, SeamKv};

#[cfg(all(test, vulkan_backend))]
use binders::DenseStreamParams;
pub(crate) use binders::cpu_bind_with;
use binders::cpu_upload_bind;
#[cfg(all(test, vulkan_backend))]
use binders::decide_dense_residency;
#[cfg(all(test, vulkan_backend))]
use binders::decide_dense_stream_budget;
#[cfg(metal_backend)]
use binders::metal_upload_bind;
#[cfg(vulkan_backend)]
use binders::warm_binder;
#[cfg(all(test, vulkan_backend))]
use binders::{
    BDA_ELEMENT_UNIT_MAX, check_bda_dense_chunk_cap, check_bda_element_cap,
    chunk_covered_dense_tensor, dense_multi_gpu_guard, dense_shape_dims, run_dense_oneshot,
};
#[cfg(vulkan_backend)]
use binders::{
    expert_parallel_binder, open_ep_backend, open_pipeline_backend, open_tp_backend,
    pipeline_binder, tensor_parallel_binder,
};
#[cfg(vulkan_backend)]
pub use binders::{expert_parallel_devices, pipeline_devices, tensor_parallel_devices};
#[cfg(all(test, vulkan_backend))]
pub(crate) use binders::{expert_parallel_guard, tp_guard, tp_weight_role};
#[cfg(vulkan_backend)]
pub(crate) use binders::{
    generate_dense_vulkan_pipeline, generate_dense_vulkan_tp, generate_moe_vulkan_ep,
    vulkan_moe_binder, vulkan_upload_bind,
};
#[cfg(test)]
pub(crate) use forced::relabel_refusal;
#[cfg(test)]
use forced::resumed_at_boundary;
pub use forced::{
    DenoiseStep, EmulationRefused, ForcedLogits, ForcedOn, GraphShape, GreedyTail, PrefillHead,
    forced_want_ctx,
};
#[cfg(vulkan_backend)]
pub(crate) use forced::{
    forced_ctx_vulkan, forced_run_vulkan, forced_run_vulkan_on, greedy_tail_vulkan,
    greedy_tail_vulkan_on, settle_vram,
};
pub(crate) use forced::{forced_run_cpu, forced_run_cpu_on};
#[cfg(metal_backend)]
pub(crate) use forced::{forced_run_metal, forced_run_metal_on};
use host_tier::cpu_paged_store;
pub(crate) use host_tier::report_host_paging;
#[cfg(any(test, vulkan_backend))]
use host_tier::{StreamedSpill, price_host_tier};
#[cfg(test)]
use host_tier::{cpu_kv_bytes, cpu_repack_reserve};
#[cfg(vulkan_backend)]
use host_tier::{host_arena_bytes, vulkan_host_tier};
#[cfg(vulkan_backend)]
use kv_size::largest_fitting_ctx;
#[cfg(all(test, vulkan_backend))]
pub(crate) use kv_size::paged_fit_candidates;
pub use kv_size::window_ring_rows;
pub(crate) use kv_size::{
    DSV4_TIER_BUFS, Dsv4CompBuf, KvAlign, MIN_SESSION_CTX, dsv4_comp_bufs, kv_bytes_estimate_fmt,
    kv_fit_ctx_in_budget_for, kv_fit_fmts, kv_init_allocs, kv_init_bytes, kv_ladder_fmts,
    kv_layer_alloc_bytes, kv_recurrent_alloc_bytes, kv_ring_for, kv_row_elems, kv_rows_at,
    kv_session_fmts, kv_side_elems, kv_slot_allocs, kv_v_fmt, placement_ring, q4_ple_state_bytes,
    q4_ple_state_elems, refuse_unallocatable_kv,
};
#[cfg(test)]
pub(crate) use kv_size::{
    KV_PLACEHOLDER_ELEMS, kv_fit_ctx_in_budget, kv_row_align_ok, kv_side_bytes, kv_turbo_align_ok,
    mla_kv_fmt,
};
#[cfg(vulkan_backend)]
pub(crate) use kv_size::{kv_fit_ctx_for, paged_fit_ctx};
#[cfg(any(test, vulkan_backend))]
pub(crate) use kv_size::{kv_floor_alloc_bytes, kv_ring_wanted, moe_kv_estimate};
#[cfg(all(test, vulkan_backend))]
use kv_spill::reclamp_ctx_with_host;
#[cfg(vulkan_backend)]
pub(crate) use kv_spill::{
    CtxRung, adopt_retake, kv_spill_cap, kv_spill_reserve_terms, kv_spill_split, post_load_ctx,
    refuse_spill_short_of_reserve, refuse_unhostable_forks, retake_needed, spill_room_held,
    spill_ubatch,
};
#[cfg(all(test, vulkan_backend))]
use kv_spill::{ForkSource, refuse_unhostable_forks_with_host};
#[cfg(any(test, vulkan_backend))]
pub(crate) use kv_spill::{KvSplit, refuse_unhostable_kv, spill_split_held};
#[cfg(all(test, vulkan_backend))]
pub(crate) use kv_spill::{LiveCtx, refuse_unpriced_kv};
pub(crate) use kv_spill::{kv_spill_reserve, reclamp_ctx_to_live_room};
#[cfg(test)]
pub(crate) use moe_banks::MoeLayerBanks;
pub use moe_banks::{MoeExpertArm, moe_expert_arm, moe_experts_run_kq_fma};
pub(crate) use moe_banks::{moe_layer_banks, moe_layer_ungated};
#[cfg(all(test, vulkan_backend))]
use moe_fit::moe_resident_load_held_for;
#[cfg(all(test, vulkan_backend))]
pub(crate) use moe_fit::{moe_bank_pages, moe_max_slot, moe_page_floor, pager_ring_over};
#[cfg(vulkan_backend)]
pub(crate) use moe_fit::{
    moe_expert_budget, moe_expert_layers, moe_kv_and_act_at, moe_resident_rung, paged_load_held,
    pager_ring_bytes, pager_ring_vram_bytes, pager_ring_vram_over, paging_cache_budget,
};
#[cfg(vulkan_backend)]
use moe_fit::{
    moe_pool_blocks, moe_pool_slots, moe_resident_load_held, moe_role_of, paged_bank,
    staging_ring_vram_charge, unpaged_expert_bytes, unpaged_expert_layers,
};
#[cfg(test)]
pub(crate) use moe_promote::next_promotable;
#[cfg(test)]
use moe_promote::{MOE_PROMOTE_RETRY, confirm_promotion, plan_promotion};
pub(crate) use moe_promote::{MoePromotion, promote_moe_expert_layer};
#[cfg(any(test, vulkan_backend))]
use placement::pin_ubatch;
use placement::repin_ubatch_lower;
#[cfg(all(test, vulkan_backend))]
use placement::vram_settle_reads;
#[cfg(test)]
use placement::{ACT_RESERVE_PAD, default_ubatch_rows, head128_split_bound};
#[cfg(test)]
pub(crate) use placement::{
    DENSE_UBATCH_LADDER, HOST_LAYER_MAJOR_MIN_ROWS, NONFA_TILE_BIND_MAX_BYTES,
    POST_KV_DEVICE_RESERVE, dense_act_reserve_at, dense_act_reserve_for, dense_act_reserve_for_kv,
    moe_experts_run_int8, moe_small_m_chunk_cap,
};
#[cfg(any(test, vulkan_backend))]
pub(crate) use placement::{
    PlacementPins, enter_backend_scope, enter_model_scope, forced_layer_major_bytes,
    logits_row_bytes, staging_past_reserve,
};
pub(crate) use placement::{
    PlacementScope, claim_act_over_reserve_report, debug_assert_pins_for,
    dense_act_reserve_with_kv, extra_slot_logits_rows, host_layer_major, host_ple_pinned,
    host_tier_bytes, kv_spill_priced, layer_major_act_bytes, layer_major_prefill,
    layer_major_row_bytes, layer_major_segment_rows, layer_major_segments, layer_major_this_prompt,
    moe_chunk_cap, pin_model_chunk_cap, placement_room, room_with_reclaimable,
    session_layer_major_bytes, ubatch_candidates, ubatch_rows, ubatch_rows_parallel,
    user_pinned_ubatch,
};
#[cfg(vulkan_backend)]
use placement::{VRAM_SETTLE_STEP, backend_chunk_scope, pin_host_tier, settle_vram_reading};
#[cfg(vulkan_backend)]
pub(crate) use placement::{debug_assert_scope_for, stream_layer_major_bytes};
#[cfg(vulkan_backend)]
pub(crate) use placement::{dense_stream_fit_pinned, pin_dense_stream_fit, pin_host_ple};
pub(crate) use runner::{apply_weight_scales, read_scalar_weight_scale};
#[cfg(vulkan_backend)]
use stream_fit::dense_stream_resident_held;
#[cfg(vulkan_backend)]
pub(crate) use stream_fit::{
    DenseDefaultFail, DenseFitDevice, PreloadHeld, dense_resident_fits, dense_resident_rung,
    dense_stream_budget_at, dense_stream_fit_ctx, dense_stream_floor, dense_stream_groups,
    dense_stream_load_held, dense_stream_max_slot, dense_stream_plan, dense_stream_pool_slots,
    dense_stream_pools, dense_stream_spill_budget_at, fit_dense_default_with_ple,
    log_host_ple_fallback, net_of_preload_weight_overhead, pin_streamed_fit_rung,
    resident_load_held, should_fallback_host_ple_for_placement, weight_arena_price,
    weight_upload_units_for, with_preload_weight_overhead,
};
#[cfg(all(test, vulkan_backend))]
pub(crate) use stream_fit::{
    DenseStreamGroup, PRELOAD_WEIGHT_OVERHEAD_DENOM, dense_placement_fits, dense_resident_need,
    dense_stream_fit_rung, preload_weight_overhead, weight_arena_floor, weight_upload_units,
    weight_upload_units_of,
};
#[cfg(all(test, vulkan_backend))]
use stream_fit::{
    dense_stream_floor_slots, dense_stream_groups_of, dense_stream_resident_held_for,
    fit_dense_default_ctx, resident_load_held_for, upload_units_of_tensors,
};
pub use verify::{TargetTapSpec, TargetTaps, VerifyOutput};
pub(crate) use verify::{
    prefill_logits_cpu_session, verify_dense_cpu, verify_dense_cpu_session,
    verify_dense_cpu_session_with_taps, verify_dense_cpu_with_h, verify_rows_cpu_with_h,
};
#[cfg(metal_backend)]
pub(crate) use verify::{
    prefill_logits_metal_session, verify_dense_metal_session, verify_dense_metal_session_with_taps,
    verify_rows_metal,
};
#[cfg(vulkan_backend)]
pub(crate) use verify::{
    prefill_logits_vulkan_session, verify_dense_vulkan, verify_dense_vulkan_session,
    verify_dense_vulkan_session_with_taps, verify_rows_vulkan,
};
use weights::{exps_layer, is_expert_bank};

/// A LAZILY-dequantized host f32 token-embedding table, threaded through the seam runners in place
/// of a `&[f32]`.
///
/// `token_embd.weight` blown up to f32 is large in host RAM and slow to dequantize, so no model
/// load pays for it up front: the Vulkan and Metal dense paths upload `token_embd.weight` to the
/// device in its NATIVE dtype and gather embeddings ON DEVICE (`Op::EmbedGather` / the tied-lm_head
/// `Op::Linear`), so they never look at the host table. Only the host-gather consumers touch it:
/// the CPU runner's embed, the DiffusionGemma SC soft-embed, and the MTP heads.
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
        // Another thread may have filled the cache meanwhile; its table is then the one kept.
        Ok(self.cell.get_or_init(|| v))
    }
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
    pub(crate) be: CpuBackend,
    pub(crate) store: Option<std::sync::Arc<infr_cpu::paged::PagedWeights>>,
    /// Set by the first generation whose cold init got as far as binding every weight.
    pub(crate) bound: Option<weights::BoundWeights>,
}

impl CpuResident {
    /// A resident on `be` with nothing bound yet. The paged store is sized here, once, from the
    /// host memory available now.
    pub(crate) fn open(be: CpuBackend, ec: &EngineConfig, g: &Gguf, cfg: &Config) -> AResult<Self> {
        runner::refuse_unimplemented_arch(cfg)?;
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

/// The context a one-shot of this model runs in: what a session of the same configuration asks
/// for (`--ctx`, else the trained context), capped as a session's is.
pub(crate) fn one_shot_ctx(cfg: &Config, ec: &EngineConfig) -> usize {
    let asked = crate::chat::cfg_ctx(ec, cfg.n_ctx_train).unwrap_or(cfg.n_ctx_train);
    model::session_ctx(cfg, asked)
}

/// Run a one-shot generation by a session's rule: the reply budget is [`model::reply_budget`] in
/// [`one_shot_ctx`], a prompt that fills that context is the runner's [`crate::ContextOverflow`],
/// and whether the context cut the reply is judged against the KV cache the run allocated. `run`
/// gets the budget, the KV capacity to ask for and the state to allocate it in.
fn run_one_shot(
    cfg: &Config,
    ec: &EngineConfig,
    prompt_len: usize,
    max_new: usize,
    run: impl FnOnce(usize, usize, &mut Option<SeamKv>) -> AResult<(Vec<u32>, GenStats)>,
) -> AResult<(Vec<u32>, GenStats)> {
    let ctx = one_shot_ctx(cfg, ec);
    let budget = model::reply_budget(max_new, ctx, prompt_len);
    // No larger than this reply needs, and never past the context.
    let want_ctx = model::reply_rows(prompt_len, budget, ctx);
    let mut state = None;
    let (out, mut stats) = run(budget, want_ctx, &mut state)?;
    // A cold init may have allocated less than asked for.
    let max_ctx = state.as_ref().map_or(want_ctx, SeamKv::max_ctx);
    let effective = model::reply_budget(max_new, max_ctx, prompt_len);
    stats.ctx_full = crate::ran_out_of_context(max_new, effective, &stats);
    Ok((out, stats))
}

/// Greedy CPU generation for a decoder (Qwen3 / Llama / Gemma 3 / Gemma 4 dense+E2B / qwen3moe).
/// The attention block is shared; the FFN is either a dense gated FFN or a routed-expert MoE bank;
/// gemma4 E2B adds per-layer input embeddings + KV-layer sharing. `prompt` is the full token
/// prefix; returns the generated continuation. Stops at EOS or `max_new`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of the run, handed on to the runner"
)]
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
/// Each call allocates its own KV cache, sized to the prompt and the reply [`run_one_shot`] allows,
/// and starts it empty: the resident carries the backend and its weights between calls, never a
/// conversation.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of the run, handed on to the runner"
)]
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
    run_one_shot(
        cfg,
        ec,
        prompt.len(),
        max_new,
        |max_new, want_ctx, state| {
            generate_dense_cpu_session(
                res, g, cfg, ec, token_embd, ple, prompt, max_new, constraint, req, on_token,
                state, want_ctx,
            )
        },
    )
}

/// [`generate_dense_cpu_mode`] with a caller-held [`SeamKv`], the CPU twin of
/// [`generate_dense_vulkan_session`]: hold `state` (and a `want_ctx` capacity every call fits)
/// across calls and each one prefills only the suffix that differs from the tokens the KV holds.
/// `infr bench --ngl 0` warms a depth this way and times what follows it.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of the run, handed on to the runner"
)]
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

/// Sequence embedding on the CPU backend through a caller-held [`SeamKv`]: skips the LM head
/// matmul, pools per `cfg.effective_pooling_type()`, and L2-normalizes the `[n_embd]` vector.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of the run, handed on to the runner"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn embed_dense_cpu_session(
    res: &mut CpuResident,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
    req: Option<&crate::sampling::RequestCtx>,
    state: &mut Option<SeamKv>,
    want_ctx: usize,
) -> AResult<(Vec<f32>, usize)> {
    let mut vec_out = Vec::new();
    let pooling = cfg.effective_pooling_type();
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
            tokens,
            0,
            |_| {},
            state,
            want_ctx,
            ForwardJob {
                prebound: res.bound.as_ref(),
                req,
                embed: Some(EmbedTap {
                    pooling,
                    out: &mut vec_out,
                }),
                ..Default::default()
            },
        )
    };
    match (&res.bound, &*state) {
        (None, _) => res.bound = state.as_ref().map(SeamKv::bound),
        (Some(b), Some(kv)) => debug_assert!(
            kv.shares(b),
            "the embedding bound its own weights beside the resident's"
        ),
        (Some(_), None) => {}
    }
    res.be.release_pool();
    if let Some(store) = &res.store {
        if let Err(e) = store.flush_trace() {
            tracing::warn!("[host pager] {e}");
        }
        if ec.paging.stats {
            report_host_paging(store);
        }
    }
    let (_, stats) = out?;
    Ok((vec_out, stats.n_cached))
}

/// All-positions raw logits on the CPU backend through a caller-held [`SeamKv`] for non-causal
/// text diffusion (`dream`, `llada`, `llada-moe`): keeps the resident's bound weights and session
/// buffers warm across diffusion steps. Returns `[tokens.len() * vocab]` floats.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of the run, handed on to the runner"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn text_diffusion_logits_cpu_session(
    res: &mut CpuResident,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
    req: Option<&crate::sampling::RequestCtx>,
    state: &mut Option<SeamKv>,
    want_ctx: usize,
) -> AResult<Vec<f32>> {
    let mut logits = Vec::new();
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
            tokens,
            0,
            |_| {},
            state,
            want_ctx,
            ForwardJob {
                prebound: res.bound.as_ref(),
                req,
                verify: Some(&mut logits),
                ..Default::default()
            },
        )
    };
    match (&res.bound, &*state) {
        (None, _) => res.bound = state.as_ref().map(SeamKv::bound),
        (Some(b), Some(kv)) => debug_assert!(
            kv.shares(b),
            "text diffusion bound its own weights beside the resident's"
        ),
        (Some(_), None) => {}
    }
    res.be.release_pool();
    if let Some(store) = &res.store {
        if let Err(e) = store.flush_trace() {
            tracing::warn!("[host pager] {e}");
        }
        if ec.paging.stats {
            report_host_paging(store);
        }
    }
    out?;
    Ok(logits)
}

/// GPU seam runner: the SAME dense forward as [`generate_dense_cpu`], but on the Vulkan backend
/// through the agnostic [`Graph`] adapter (weights padded + uploaded to VRAM instead of
/// mmap-mapped). This is the end-to-end GPU parity/perf path — running it and diffing the CPU
/// oracle proves the adapter, and its decode tok/s (still recompiling the graph per token) is the
/// baseline record-once replay must close. Prefill's batched attention is decode-only on the seam,
/// so the caller may pass short prompts to force the per-token path.
#[cfg(vulkan_backend)]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of the run, handed on to the runner"
)]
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
    let _scope = enter_model_scope(vk, cfg, g);
    run_one_shot(
        cfg,
        ec,
        prompt.len(),
        max_new,
        |max_new, want_ctx, state| {
            generate_dense_vulkan_session(
                vk, g, cfg, ec, token_embd, ple, prompt, max_new, on_token, state, want_ctx,
                None, // constraint
                None, // req: the one-shot runner is a sole sequence — config sampling, no gate
            )
        },
    )
}

/// [`generate_dense_vulkan`] with a caller-held [`SeamKv`]: hold `state` (+ a `want_ctx` capacity)
/// across calls and each turn prefills only the suffix that differs from the cached tokens —
/// KV reuse on the agnostic seam.
#[cfg(vulkan_backend)]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of the run, handed on to the runner"
)]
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
    generate_dense_vulkan_session_bound(
        vk, &mut None, g, cfg, ec, token_embd, ple, prompt, max_new, on_token, state, want_ctx,
        constraint, req,
    )
}

/// [`generate_dense_vulkan_session`] with optional pre-bound weights (`bound`): when `bound` is
/// `Some`, skips placement/upload and reuses its weights; when `None`, binds via
/// `vulkan_moe_binder` and captures the resulting [`weights::BoundWeights`] into `bound`.
#[cfg(vulkan_backend)]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of the run, handed on to the runner"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn generate_dense_vulkan_session_bound(
    vk: &infr_vulkan::VulkanBackend,
    bound: &mut Option<weights::BoundWeights>,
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
    pin_model_chunk_cap(cfg, g, vk);
    // Placement can allocate + upload (the pager arenas, a weight re-bind), i.e. it RECORDS on the
    // Vulkan command pool — so it takes a turn on the baton like any other GPU region. Scoped: the
    // baton is released before the runner starts stepping. See `StepGate`.
    //
    // A WARM call (`state.is_some()` or `bound.is_some()`) has every weight already resident, and
    // the runner never calls `bind_weight` again (see the `state.is_none()` init block in
    // `generate_dense_backend`), so building the full `vulkan_moe_binder` — which re-resolves the
    // placement tiers and allocs a Box — is pure per-turn waste. Skip it: a no-op binder that
    // errors loudly if the invariant ever breaks.
    let bind = if state.is_some() || bound.is_some() {
        warm_binder()
    } else {
        let _gp = req.and_then(|r| r.gate_pass());
        vulkan_moe_binder(vk, g, cfg, ec, true, want_ctx)?
    };
    let out = runner::generate_dense_backend_bound(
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
            prebound: bound.as_ref(),
            constraint,
            req,
            ..Default::default()
        },
    )?;
    if bound.is_none() {
        *bound = state.as_ref().map(SeamKv::bound);
    }
    // INFR_PAGER_STATS=1: cumulative hit/miss/eviction counters since this pager was installed
    // (persists across calls on the same session — see `MoePagerSession`). A no-op when no paged
    // model is loaded. Printed every call rather than gated to "last call only" since neither the
    // CLI's run/serve loop nor this function know which call is the process's last one.
    vk.print_moe_pager_stats();
    vk.print_dense_pager_stats();
    Ok(out)
}

/// Sequence embedding on the Vulkan seam through a caller-held [`SeamKv`]: skips the LM head
/// matmul, pools per `cfg.effective_pooling_type()`, and L2-normalizes the `[n_embd]` vector.
#[cfg(vulkan_backend)]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of the run, handed on to the runner"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn embed_dense_vulkan_session(
    vk: &infr_vulkan::VulkanBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
    state: &mut Option<SeamKv>,
    want_ctx: usize,
    req: Option<&crate::sampling::RequestCtx>,
) -> AResult<(Vec<f32>, usize)> {
    debug_assert_scope_for(vk);
    pin_model_chunk_cap(cfg, g, vk);
    let bind = if state.is_some() {
        warm_binder()
    } else {
        let _gp = req.and_then(|r| r.gate_pass());
        vulkan_moe_binder(vk, g, cfg, ec, true, want_ctx)?
    };
    let mut vec_out = Vec::new();
    let pooling = cfg.effective_pooling_type();
    let (_, stats) = generate_dense_backend(
        vk,
        &*bind,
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
            req,
            embed: Some(EmbedTap {
                pooling,
                out: &mut vec_out,
            }),
            ..Default::default()
        },
    )?;
    vk.print_moe_pager_stats();
    vk.print_dense_pager_stats();
    Ok((vec_out, stats.n_cached))
}

/// All-positions raw logits on the Vulkan seam through a caller-held [`SeamKv`] for non-causal
/// text diffusion (`dream`, `llada`, `llada-moe`): keeps bound weights and session buffers warm
/// across diffusion steps. Returns `[tokens.len() * vocab]` floats.
#[cfg(vulkan_backend)]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of the run, handed on to the runner"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn text_diffusion_logits_vulkan_session(
    vk: &infr_vulkan::VulkanBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
    state: &mut Option<SeamKv>,
    want_ctx: usize,
    req: Option<&crate::sampling::RequestCtx>,
) -> AResult<Vec<f32>> {
    debug_assert_scope_for(vk);
    pin_model_chunk_cap(cfg, g, vk);
    let bind = if state.is_some() {
        warm_binder()
    } else {
        let _gp = req.and_then(|r| r.gate_pass());
        vulkan_moe_binder(vk, g, cfg, ec, true, want_ctx)?
    };
    let mut logits = Vec::new();
    generate_dense_backend(
        vk,
        &*bind,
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
            req,
            verify: Some(&mut logits),
            ..Default::default()
        },
    )?;
    vk.print_moe_pager_stats();
    vk.print_dense_pager_stats();
    Ok(logits)
}

/// Metal seam runner: the SAME dense forward as [`generate_dense_cpu`], on the reference Metal
/// backend through the agnostic [`Graph`](infr_core::graph::Graph). Weights are uploaded to Metal
/// buffers in their NATIVE GGUF dtype (the backend dequantizes lazily in its own `bytes_to_f32`,
/// exactly like the CPU interpreter — so a quant weight occupies ~quant size, not 8× f32).
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of the run, handed on to the runner"
)]
#[cfg(metal_backend)]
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
    run_one_shot(
        cfg,
        ec,
        prompt.len(),
        max_new,
        |max_new, want_ctx, state| {
            generate_dense_metal_session(
                mtl, g, cfg, ec, token_embd, ple, prompt, max_new, on_token, state, want_ctx, None,
                req,
            )
        },
    )
}

/// Persistent-session Metal seam runner — the Metal twin of `generate_dense_vulkan_session`:
/// weights upload once into `state`, the KV cache is sized to `want_ctx`, and each call prefills
/// only the suffix that differs from the tokens already materialized in the cache.
#[cfg(metal_backend)]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of the run, handed on to the runner"
)]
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

/// One non-causal text diffusion forward over `tokens` through a caller-held [`SeamKv`] on Metal.
#[cfg(metal_backend)]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of the run, handed on to the runner"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn text_diffusion_logits_metal_session(
    mtl: &infr_metal::MetalBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
    state: &mut Option<SeamKv>,
    want_ctx: usize,
    req: Option<&crate::sampling::RequestCtx>,
) -> AResult<Vec<f32>> {
    let mut logits = Vec::new();
    generate_dense_backend(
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
            req,
            verify: Some(&mut logits),
            ..Default::default()
        },
    )?;
    Ok(logits)
}

/// Sequence embedding on the Metal seam through a caller-held [`SeamKv`].
#[cfg(metal_backend)]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of the run, handed on to the runner"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn embed_dense_metal_session(
    mtl: &infr_metal::MetalBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
    state: &mut Option<SeamKv>,
    want_ctx: usize,
    req: Option<&crate::sampling::RequestCtx>,
) -> AResult<(Vec<f32>, usize)> {
    let mut vec_out = Vec::new();
    let pooling = cfg.effective_pooling_type();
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
            req,
            embed: Some(EmbedTap {
                pooling,
                out: &mut vec_out,
            }),
            ..Default::default()
        },
    )?;
    Ok((vec_out, stats.n_cached))
}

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
            Self::Mmap(tb) => tb.len(),
            Self::Owned(v) => v.len(),
            Self::Concat(parts) => parts.iter().map(|p| p.len()).sum(),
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
            Self::Mmap(tb) => Some(vec![tb.file_range()?]),
            Self::Concat(parts) => parts.iter().map(|p| p.file_range()).collect(),
            Self::Owned(_) => None,
        }
    }

    /// The bytes themselves. Borrowed for a single mapped tensor or an owned buffer; a `Concat` is
    /// joined HERE, so the cost lands on the binders that genuinely need the bytes and on no one
    /// else.
    pub(crate) fn materialize(&self) -> std::borrow::Cow<'_, [u8]> {
        match self {
            Self::Mmap(tb) => std::borrow::Cow::Borrowed(tb),
            Self::Owned(v) => std::borrow::Cow::Borrowed(v),
            Self::Concat(parts) => {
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
/// per-element rate the placement estimates use. Re-exported here because every call site is a
/// `Backend::alloc` argument.
pub(crate) use infr_core::budget::kv_fmt_bytes;

/// gemma4 E2B: gather + dequant this chunk's per-layer TOKEN embedding rows on the host — the ONLY
/// part llama.cpp keeps host-side ("very little benefit to offloading the input layer"); the
/// model_proj GEMV + RMSNorm + combine are GPU graph ops (see the E2B prologue in `emit_prologue`).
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

struct PleTable<'a> {
    bytes: &'a [u8],
    dtype: DType,
    row_bytes: usize,
    hd: usize,
    scale: Option<f32>,
}

/// Dequantize one row from `per_layer_token_embd.weight` and copy into `dst_h`, optionally
/// scaling by `table.scale`.
fn gather_ple_bucket_row(
    table: &PleTable<'_>,
    row_idx: usize,
    h_i: usize,
    dst_h: &mut [f32],
) -> AResult<()> {
    let r0 = row_idx * table.row_bytes;
    let raw = table.bytes.get(r0..r0 + table.row_bytes).ok_or_else(|| {
        anyhow!("PLE row {row_idx} (head {h_i}) is past per_layer_token_embd.weight's rows")
    })?;
    let vals = dequant_block(table.dtype, raw).map_err(|e| anyhow!("{e}"))?;
    match table.scale {
        Some(s) => {
            for (d, &v) in dst_h.iter_mut().zip(&vals[..table.hd]) {
                *d = v * s;
            }
        }
        None => dst_h.copy_from_slice(&vals[..table.hd]),
    }
    Ok(())
}

/// `qwen4exp`: hash the n-gram token windows for `tokens[range]` on the host and lazily gather +
/// dequantize the selected rows from the mmap'd `per_layer_token_embd.weight` (applying optional
/// `per_layer_token_embd.scale`). `tokens` must cover `0..range.end` so each position sees up to
/// `ngram_size - 1` predecessors; any `eos_token_id` predecessor (or sequence start) resets the
/// window at and before it, while an EOS at the token itself leaves its predecessors intact.
/// Returns `[range.len(), head_count * head_dim]` f32 row-major.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn qwen4_ple_rows(
    g: &Gguf,
    ple: &crate::config::Qwen4PleConfig,
    meta: crate::Qwen4PleMeta,
    tokens: &[u32],
    range: std::ops::Range<usize>,
) -> AResult<Vec<f32>> {
    use rayon::prelude::*;
    if range.end > tokens.len() {
        return Err(anyhow!(
            "qwen4_ple_rows: range {:?} exceeds token buffer length {}",
            range,
            tokens.len()
        ));
    }
    let n_tokens = range.len();
    let n_gram = ple.ngram_size;
    let n_heads = ple.head_count;
    let per_gram = ple.heads_per_ngram;
    let hd = ple.head_dim;
    let eos = ple.eos_token_id as u64;
    let row_elems = n_heads * hd;
    let te_bytes = g
        .tensor_bytes("per_layer_token_embd.weight")
        .map_err(|e| anyhow!("{e}"))?;
    let table = PleTable {
        bytes: te_bytes,
        dtype: meta.dtype,
        row_bytes: meta.row_bytes,
        hd,
        scale: meta.scale,
    };
    let mut out = vec![0f32; n_tokens * row_elems];
    let gather_one = |pos: usize, dst: &mut [f32]| -> AResult<()> {
        let mut ctx = [0u64; crate::config::MAX_PLE_NGRAM];
        ctx[0] = tokens[pos] as u64;
        let mut cut = false;
        for (s, slot) in ctx.iter_mut().enumerate().take(n_gram).skip(1) {
            if cut || pos < s {
                cut = true;
                *slot = eos;
            } else {
                let t = tokens[pos - s] as u64;
                if t == eos {
                    cut = true;
                }
                *slot = if cut { eos } else { t };
            }
        }
        for n in 2..=n_gram {
            let mut mixed = ctx[0].wrapping_mul(ple.layer_multipliers[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(ple.layer_multipliers[j]);
            }
            let base = (n - 2) * per_gram;
            for g_i in 0..per_gram {
                let h_i = base + g_i;
                let row_idx = (mixed % ple.head_vocab_sizes[h_i] as u64
                    + ple.head_offsets[h_i] as u64) as usize;
                gather_ple_bucket_row(&table, row_idx, h_i, &mut dst[h_i * hd..(h_i + 1) * hd])?;
            }
        }
        Ok(())
    };
    if n_tokens <= 1 {
        if let Some(pos) = range.into_iter().next() {
            gather_one(pos, &mut out)?;
        }
    } else {
        out.par_chunks_mut(row_elems)
            .zip((range.start..range.end).into_par_iter())
            .try_for_each(|(dst, pos)| gather_one(pos, dst))?;
    }
    Ok(out)
}

/// Shared Engram bucket gather over `tokens[range]` across `engram.layers`.
///
/// With `cascade_dead` (`deepseek41`), any dead token (`token_map[tok] == -1`) or short-history
/// predecessor blocks longer shifts onto `pad_token_id`. Without `cascade_dead` (`hy_v4_flash`),
/// only that missing shift falls back to `pad_token_id`, while `dead` on the current token zeroes
/// its returned `valid[t]` (`0.0` vs `1.0`) and (when `zero_dead_rows`) zeroes its gathered rows.
fn gather_engram_rows(
    g: &Gguf,
    engram: &crate::config::Dsv41EngramConfig,
    meta: crate::Dsv41EngramMeta,
    tokens: &[u32],
    range: std::ops::Range<usize>,
    cascade_dead: bool,
    zero_dead_rows: bool,
) -> AResult<(Vec<f32>, Vec<f32>)> {
    use rayon::prelude::*;
    if range.end > tokens.len() {
        return Err(anyhow!(
            "engram_rows: range {:?} exceeds token buffer length {}",
            range,
            tokens.len()
        ));
    }
    let n_e = engram.layers.len();
    let n_tokens = range.len();
    let n_gram = engram.ngram_size;
    let n_head = engram.heads_per_ngram;
    let n_cols = engram.head_count;
    let hd = engram.head_dim;
    let row_elems = n_cols * hd;
    let mod_elems = n_tokens * row_elems;
    let te_bytes = g
        .tensor_bytes("per_layer_token_embd.weight")
        .map_err(|e| anyhow!("{e}"))?;
    let table = PleTable {
        bytes: te_bytes,
        dtype: meta.dtype,
        row_bytes: meta.row_bytes,
        hd,
        scale: None,
    };
    let pad = engram.token_map[engram.pad_token_id as usize] as i64 as u64;
    let cid = |t: u32| -> i64 {
        engram
            .token_map
            .get(t as usize)
            .copied()
            .map_or(-1, i64::from)
    };
    let valid: Vec<f32> = (range.start..range.end)
        .map(|pos| if cid(tokens[pos]) == -1 { 0.0 } else { 1.0 })
        .collect();
    let mut out = vec![0f32; n_e * mod_elems];
    for e in 0..n_e {
        let mult = &engram.layer_multipliers[e * n_gram..(e + 1) * n_gram];
        let offs = &engram.head_offsets[e * n_cols..(e + 1) * n_cols];
        let primes = &engram.head_vocab_sizes[e * n_cols..(e + 1) * n_cols];
        let mod_out = &mut out[e * mod_elems..(e + 1) * mod_elems];
        let gather_one = |pos: usize, dst: &mut [f32]| -> AResult<()> {
            let mut toks = vec![0u64; n_gram];
            let c0 = cid(tokens[pos]);
            let dead = c0 == -1;
            if dead && zero_dead_rows {
                dst.fill(0.0);
                return Ok(());
            }
            let mut blocked = dead;
            toks[0] = if dead { pad } else { c0 as u64 };
            for (s, slot) in toks.iter_mut().enumerate().take(n_gram).skip(1) {
                let cs = if pos < s { -1 } else { cid(tokens[pos - s]) };
                let use_pad = if cascade_dead {
                    blocked = blocked || cs == -1;
                    blocked
                } else {
                    cs == -1
                };
                *slot = if use_pad { pad } else { cs as u64 };
            }
            let mut rolling = toks[0].wrapping_mul(mult[0]);
            for o in 1..n_gram {
                rolling ^= toks[o].wrapping_mul(mult[o]);
                for h in 0..n_head {
                    let col = (o - 1) * n_head + h;
                    let row_idx = (rolling % primes[col] as u64 + offs[col] as u64) as usize;
                    gather_ple_bucket_row(
                        &table,
                        row_idx,
                        col,
                        &mut dst[col * hd..(col + 1) * hd],
                    )?;
                }
            }
            Ok(())
        };
        if n_tokens <= 1 {
            if let Some(pos) = range.clone().next() {
                gather_one(pos, mod_out)?;
            }
        } else {
            mod_out
                .par_chunks_mut(row_elems)
                .zip((range.start..range.end).into_par_iter())
                .try_for_each(|(dst, pos)| gather_one(pos, dst))?;
        }
    }
    Ok((out, valid))
}

/// `deepseek41`: hash the n-gram token windows for `tokens[range]` across every Engram module in
/// `engram.layers` and lazily gather + dequantize the selected rows from the mmap'd
/// `per_layer_token_embd.weight`.
///
/// Any dead token (`engram.token_map[tok] == -1`, or out-of-range token id) or sequence-start
/// predecessor blocks its shift and all longer shifts (`blocked`), filling them with the mapped
/// `pad_token_id` entry (`engram_token_map[pad_token_id]`).
/// Returns `[engram.layers.len(), range.len(), engram.head_count * engram.head_dim]` f32
/// module-major so each Engram module reads one contiguous `[range.len(), row_width]` slice.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn dsv41_engram_rows(
    g: &Gguf,
    engram: &crate::config::Dsv41EngramConfig,
    meta: crate::Dsv41EngramMeta,
    tokens: &[u32],
    range: std::ops::Range<usize>,
) -> AResult<Vec<f32>> {
    let (rows, _) = gather_engram_rows(g, engram, meta, tokens, range, true, false)?;
    Ok(rows)
}

/// `hy_v4_flash`: hash the n-gram token windows for `tokens[range]` across every Engram module
/// without cascading dead predecessors onto older shifts, returning `(rows, valid)` where `valid`
/// holds one `0.0` / `1.0` mask float per token in `range`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn hy_v4_flash_engram_rows(
    g: &Gguf,
    engram: &crate::config::Dsv41EngramConfig,
    meta: crate::Dsv41EngramMeta,
    tokens: &[u32],
    range: std::ops::Range<usize>,
) -> AResult<(Vec<f32>, Vec<f32>)> {
    gather_engram_rows(g, engram, meta, tokens, range, false, true)
}

#[cfg(test)]
#[path = "seam/e2b_ipl_rows_tests.rs"]
mod e2b_ipl_rows_tests;

/// Longest shared prefix of the cached tokens and the new prompt (the KV rows that stay valid).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

#[cfg(all(test, vulkan_backend))]
#[path = "seam/bda_cap_tests.rs"]
mod bda_cap_tests;

#[cfg(test)]
#[path = "seam/seam_helper_tests.rs"]
mod seam_helper_tests;

// The integration tests' restatement of the residency arithmetic in `stream_fit` and `placement`,
// held equal to it here.
#[cfg(all(test, vulkan_backend))]
#[path = "../tests/support/placement_room.rs"]
mod placement_room;

#[cfg(all(test, vulkan_backend))]
#[path = "seam/placement_room_tests.rs"]
mod placement_room_tests;
