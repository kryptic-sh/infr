//! Per-backend MTP spec-decode drivers (Vulkan/Metal/CPU) — thin wrappers over the shared
//! [`super::generate_mtp_spec_core`] loop that differ only in which [`infr_core::backend::Backend`]
//! + weight-bind closure they construct, and which [`super::MtpHeadSession`] constructor they use.

use anyhow::{Result, anyhow};
use infr_core::backend::{Backend, BufferUsage};

use super::{
    BindWeightFn, MtpBudget, MtpDraftState, MtpHeadCache, MtpHeadSession, MtpHeadWeights,
    MtpTiming, generate_mtp_spec_core, generate_mtp_spec_core_with,
};

/// Persistent Vulkan MTP state: caches uploaded head weights/KV and trunk `SeamKv` across turns
/// on the same [`infr_vulkan::VulkanBackend`] so `BdaWeightArena` memory stays flat instead of
/// re-binding all weights on every call.
#[cfg(not(target_os = "macos"))]
#[derive(Default)]
pub struct MtpVulkanCache {
    head: Option<MtpHeadCache>,
    trunk: Option<crate::seam::SeamKv>,
}

/// Ensure `head_cache` is populated on `vk` with at least `max_ctx` head KV slots, uploading
/// head weights only on the first call.
#[cfg(not(target_os = "macos"))]
pub fn ensure_mtp_head_cache(
    vk: &infr_vulkan::VulkanBackend,
    head_cache: &mut Option<MtpHeadCache>,
    model: &crate::SeamModel,
    head: &MtpHeadWeights,
    max_ctx: usize,
) -> Result<()> {
    let cfg = model.config();
    match head_cache {
        Some(cache) => cache.ensure_ctx(vk, cfg, max_ctx, 0),
        None => {
            *head_cache = Some(MtpHeadCache::new_vulkan(
                vk,
                model.gguf(),
                cfg,
                head,
                max_ctx,
            )?);
            Ok(())
        }
    }
}

/// The MTP self-speculative generation loop (issue #33 — see `docs/models/mtp.md`'s "The driver"
/// section and `crate::seam::model::SeamModel::generate_metal_spec`, whose two-model draft/verify/
/// commit shape this mirrors for a SINGLE self-speculating trunk on the Vulkan production
/// backend). **Greedy only** (temp 0) — the commit/accept invariant below only holds at temp 0;
/// sampling-temperature support is a follow-up phase.
///
/// No cross-turn KV reuse: every call builds a FRESH trunk session + [`MtpHeadSession`] and
/// re-prefills the WHOLE (rendered, multi-turn-inclusive) prompt from scratch. `DenseSeamChat`'s
/// non-MTP path keeps a persistent per-conversation `DenseVulkanSession`; MTP's
/// win is DECODE throughput (the thing `docs/models/mtp.md`'s 2.0x oracle number measures), not prefill
/// reuse, so trading a little prefill cost for a MUCH simpler (and correct) session lifetime is
/// the pragmatic call — a real persistent MTP session hits a self-referential-
/// struct problem ([`MtpHeadSession`] borrows the backend + embedding table it's built from) that
/// isn't worth solving until multi-turn MTP throughput is actually the bottleneck being chased.
///
/// ## Round structure (ported from `speculative.cpp`'s `common_speculative_impl_draft_mtp` driver
/// loop around the target decode, adapted to infr's own VERIFY primitive)
/// 1. **Prime** (once): a single batched VERIFY forward over the WHOLE prompt captures `h` for
///    EVERY prompt row in one shot (no chunked-prefill h gap for the prompt sizes validated —
///    a genuinely huge prompt would need the lazy-priming fallback `docs/models/mtp.md` sanctions
///    instead: MTP attention over a partial-history KV degrades gracefully). `catch_up`
///    primes the head over the whole prompt — mirrors `mtp_head_forward_finite`'s `prime_head` test
///    helper exactly (`shifted_h[0]` zero, `pending_h` = the last row).
/// 2. **Cycle**: `draft` up to `n_max` tokens off `(id_last, pending_h)`; one batched VERIFY over
///    `[committed | drafted]`; `crate::seam::model::spec_accept` picks the longest accepted prefix +
///    the target's correction/bonus token — EXACTLY the macOS spec driver's rule, so the same
///    "committed stream == target's own greedy argmax stream" invariant holds here.
///
/// ## The `+1` leading row, and why cycle 1 is special
/// Every cycle's VERIFY feed is `committed ++ drafted`, and `committed` always includes ONE token
/// the trunk session hasn't been fed yet (the previous cycle's correction/bonus token) — so every
/// VERIFY call after the first returns `drafted.len() + 1` rows: a leading row that re-confirms/
/// predicts `drafted[0]`, found at `base = m - (drafted.len() + 1)`. Cycle 1 has NO such leading
/// row (the prime step already verified — and cached — the WHOLE prompt, so `committed` exactly
/// equals what's cached when cycle 1's draft is proposed): its leading prediction is instead the
/// prime step's own LAST logits/h row (the prompt's last token predicting whatever comes right
/// after it), spliced in as a virtual row so the SAME accept/catch-up code handles cycle 1
/// identically to every later cycle.
///
/// ## KV-overwrite / no-rewind semantics this relies on (see `seam/runner/verify.rs`)
/// The trunk session's VERIFY branch always extends `cached` by the WHOLE fed suffix, accepted or
/// not (`cached.extend_from_slice(&prompt[start..])`) — a rejected draft's rows simply get
/// OVERWRITTEN by the next cycle's differing suffix, exactly like the macOS dense/attention spec
/// driver (`SeamModel::generate_metal_spec`'s own doc: "Rollback is the session prefix-diff:
/// rejected rows just get overwritten by the next round's suffix prefill"). qwen35's gated-
/// DeltaNet layers can't rewind that way (an append-only recurrent summary, not a per-position
/// cache — `docs/models/qwen35.md`), so the loop checkpoints the recurrent state instead
/// (`spec.mtp_ckpt`, on by default; `INFR_MTP_CKPT=0` turns it off). `mtp_snapshot_delta` copies
/// the DeltaNet state at each clean committed boundary (after the prime and after every
/// fully-accepted cycle), and `mtp_restore_delta` rolls back to it after a partial-accept cycle, so
/// the next verify re-prefills only the committed suffix since that boundary. The boundary only
/// advances on a full accept, so that suffix could grow without limit at a low accept rate;
/// the re-prime pass (`spec.mtp_reprime`, off with `INFR_MTP_REPRIME=0`) bounds it by
/// re-prefilling the suffix
/// as its own pass once the next verify would exceed `MTP_REPRIME_MAX_M` rows. Only with the
/// checkpoint off does the `c.has_unrewindable_state()` branch of
/// `generate_dense_backend_bound`'s prefix-diff
/// (`start` computation) fall back to a FULL reprefill from position 0 whenever a cycle's committed
/// stream doesn't EXACTLY extend the trunk's cached tokens. Either way the committed tokens are
/// identical. See `INFR_PROF_STAGES=1`'s per-cycle report for the measured cost. The head's OWN
/// KV has no such issue: `MtpHeadSession`'s attention layer is an ordinary per-position cache
/// (`docs/models/mtp.md`), so `catch_up` only ever (re)writes the newly-committed rows, never the
/// whole history.
///
/// ## Perf instrumentation (`INFR_PROF_STAGES=1`)
/// Prints one line per cycle (`drafted`/`accepted` counts, `draft`/`verify`/`catchup` wall time,
/// and the `build`/`exec` split `MtpHeadSession` accumulates internally — `MtpHeadSession::forward`'s doc
/// flags the head graph as rebuilding + recompiling from scratch every `forward` call, since
/// `Op::Attention::kv_len`/`Op::WriteKv::pos` are baked into the graph rather than bound inputs;
/// this is the number that quantifies that cost) plus a final aggregate-`alpha` summary. The SAME
/// per-cycle sums also come out programmatically (issue #33, perf-bottleneck visibility) as
/// [`MtpTiming`] — see [`generate_mtp_spec_vulkan_timed`] — rather than adding a second stderr
/// scraper: this function is now a thin wrapper that drops the timing half of that return, so
/// `run`/`serve` (which only want [`crate::GenStats`]) and `bench`/`compare` (which want both)
/// share one implementation.
///
/// `req` (on every driver here) carries the request's abort/cancel latch (polled before prime,
/// between speculative phases/cycles, and after each emitted token so a client disconnect or
/// stop-sequence hit stops promptly instead of running to `max_new`) and its tail-flush preference
/// ([`RequestCtx::with_tail_flush`](crate::sampling::RequestCtx::with_tail_flush)).
#[cfg(not(target_os = "macos"))]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn generate_mtp_spec_vulkan(
    model: &crate::SeamModel,
    head: &MtpHeadWeights,
    prompt: &str,
    max_new: usize,
    req: Option<&crate::sampling::RequestCtx>,
    on_piece: impl FnMut(&str),
) -> Result<crate::GenStats> {
    generate_mtp_spec_vulkan_timed(model, head, prompt, max_new, req, on_piece)
        .map(|(stats, _)| stats)
}

/// [`generate_mtp_spec_vulkan`] plus the [`MtpTiming`] breakdown `INFR_PROF_STAGES=1`'s per-cycle
/// `tracing` lines already compute — this is that same accounting, returned instead of only printed,
/// so `infr bench`'s `mtp` segment and `infr compare`'s MTP DECODE section can report the
/// draft/verify/catchup phase split and alpha without scraping stderr.
///
/// Constructs its OWN [`infr_vulkan::VulkanBackend`] (a fresh device every call) — this is what
/// `infr bench`'s MTP arm wants (each rep measures a cold run, `bench_mtp_tg`'s doc). A caller
/// that invokes the MTP driver repeatedly on the SAME device (e.g. `DenseSeamChat`'s `warmup()`
/// plus every later chat turn) should call [`generate_mtp_spec_vulkan_timed_on`] instead and hold
/// the backend itself — otherwise every call re-pays a full VkDevice + allocator + pipeline-cache
/// init (issue: an `INFR_MTP=1` chat run used to construct TWO full Vulkan backends — one for
/// `warmup()`, one for the first real turn — for exactly this reason).
#[cfg(not(target_os = "macos"))]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn generate_mtp_spec_vulkan_timed(
    model: &crate::SeamModel,
    head: &MtpHeadWeights,
    prompt: &str,
    max_new: usize,
    req: Option<&crate::sampling::RequestCtx>,
    on_piece: impl FnMut(&str),
) -> Result<(crate::GenStats, MtpTiming)> {
    if crate::sampling::abort_requested(req) {
        return Ok((crate::GenStats::default(), MtpTiming::default()));
    }
    let vk = infr_vulkan::VulkanBackend::new_with(model.cfg().clone())
        .map_err(|e| anyhow!("vulkan init: {e}"))?;
    generate_mtp_spec_vulkan_timed_on(&vk, model, head, prompt, max_new, req, on_piece)
}

/// [`generate_mtp_spec_vulkan_timed`] over a CALLER-supplied Vulkan backend, so a persistent
/// caller can share ONE device (+ allocator + pipeline cache) across every MTP `generate()` call
/// instead of constructing a fresh one per call. Each call still rebuilds a fresh trunk+head
/// SESSION (KV cache state) by design — see this module's doc on "no cross-turn KV reuse" — that
/// is an ordinary-sized allocation, not a VkDevice re-init, so sharing the backend loses nothing
/// while dropping the redundant device construction.
#[cfg(not(target_os = "macos"))]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn generate_mtp_spec_vulkan_timed_on(
    vk: &infr_vulkan::VulkanBackend,
    model: &crate::SeamModel,
    head: &MtpHeadWeights,
    prompt: &str,
    max_new: usize,
    req: Option<&crate::sampling::RequestCtx>,
    on_piece: impl FnMut(&str),
) -> Result<(crate::GenStats, MtpTiming)> {
    let prompt_tokens = model.encode(prompt)?;
    generate_mtp_spec_vulkan_timed_on_tokens(
        vk,
        model,
        head,
        &prompt_tokens,
        max_new,
        req,
        on_piece,
    )
}

/// Token-id twin of [`generate_mtp_spec_vulkan_timed_on`]: prefill `prompt_tokens` directly without
/// re-tokenizing text.
#[cfg(not(target_os = "macos"))]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn generate_mtp_spec_vulkan_timed_on_tokens(
    vk: &infr_vulkan::VulkanBackend,
    model: &crate::SeamModel,
    head: &MtpHeadWeights,
    prompt_tokens: &[u32],
    max_new: usize,
    req: Option<&crate::sampling::RequestCtx>,
    on_piece: impl FnMut(&str),
) -> Result<(crate::GenStats, MtpTiming)> {
    if crate::sampling::abort_requested(req) {
        return Ok((crate::GenStats::default(), MtpTiming::default()));
    }
    // One placement scope over the trunk's whole draft-verify-catchup loop: every verify call
    // reuses the session the first one sized against these pins.
    let _scope = crate::seam::enter_backend_scope(vk);
    let cfg = model.config();
    let budget = MtpBudget::of(model, prompt_tokens.len(), max_new);
    let bind = crate::seam::vulkan_upload_bind(vk, model.gguf(), cfg);
    let mut head_sess = MtpHeadSession::new_vulkan(
        vk,
        model.gguf(),
        cfg,
        model.engine_cfg(),
        head,
        model.token_embd()?,
        budget.max_ctx,
    )?;
    let mut trunk_state = None;
    generate_mtp_spec_core(
        vk,
        &*bind,
        model,
        &mut head_sess,
        &mut trunk_state,
        budget,
        prompt_tokens,
        req,
        on_piece,
    )
}

/// Cached twin of [`generate_mtp_spec_vulkan_timed_on_tokens`]: reuses uploaded head and trunk
/// weights in `cache` across repeated turns on `vk` so device memory stays flat.
#[cfg(not(target_os = "macos"))]
#[expect(
    clippy::too_many_arguments,
    reason = "backend, cache, model, head, tokens, budget, request context, and callback"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn generate_mtp_spec_vulkan_timed_on_cached(
    vk: &infr_vulkan::VulkanBackend,
    cache: &mut MtpVulkanCache,
    model: &crate::SeamModel,
    head: &MtpHeadWeights,
    prompt_tokens: &[u32],
    max_new: usize,
    req: Option<&crate::sampling::RequestCtx>,
    on_piece: impl FnMut(&str),
) -> Result<(crate::GenStats, MtpTiming)> {
    if crate::sampling::abort_requested(req) {
        return Ok((crate::GenStats::default(), MtpTiming::default()));
    }
    let _scope = crate::seam::enter_backend_scope(vk);
    let cfg = model.config();
    let budget = MtpBudget::of(model, prompt_tokens.len(), max_new);
    ensure_mtp_head_cache(vk, &mut cache.head, model, head, budget.max_ctx)?;
    let bind = crate::seam::vulkan_upload_bind(vk, model.gguf(), cfg);
    let mut head_sess = MtpHeadSession::from_cache(
        vk,
        cfg,
        model.engine_cfg(),
        cache
            .head
            .as_mut()
            .expect("ensure_mtp_head_cache populated it"),
        model.token_embd()?,
    );
    generate_mtp_spec_core(
        vk,
        &*bind,
        model,
        &mut head_sess,
        &mut cache.trunk,
        budget,
        prompt_tokens,
        req,
        on_piece,
    )
}

/// Run MTP self-speculative decode directly on a persistent [`crate::seam::model::DenseVulkanSession`]
/// using a cached [`MtpHeadCache`] bound on the same `VulkanBackend`. Shares the session's
/// uploaded trunk weights, KV cache, and placement pins — no second `VulkanBackend`, no
/// cross-turn `BdaWeightArena` retention leak, and no conflict with `generate_constrained`.
#[cfg(not(target_os = "macos"))]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn generate_mtp_spec_vulkan_session_tokens(
    session: &mut crate::seam::model::DenseVulkanSession,
    head_cache: &mut MtpHeadCache,
    model: &crate::SeamModel,
    prompt_tokens: &[u32],
    max_new: usize,
    req: Option<&crate::sampling::RequestCtx>,
    on_piece: impl FnMut(&str),
) -> Result<(crate::GenStats, MtpTiming)> {
    if crate::sampling::abort_requested(req) {
        return Ok((crate::GenStats::default(), MtpTiming::default()));
    }
    let slot = session.pool.pick(
        &session.be,
        model.config(),
        &session.cfg,
        prompt_tokens,
        req.and_then(|r| r.tenant()),
    )?;
    let max_ctx = session.max_ctx;
    let _scope = crate::seam::PlacementScope::enter(session.pins().clone());
    let cfg = model.config();
    let reply = crate::seam::model::reply_budget(max_new, max_ctx, prompt_tokens.len());
    let budget = MtpBudget::with_ctx(max_new, reply, max_ctx);
    let res = {
        let bind = crate::seam::vulkan_upload_bind(&session.be, model.gguf(), cfg);
        let mut head_sess = MtpHeadSession::from_cache(
            &session.be,
            cfg,
            &session.cfg,
            head_cache,
            model.token_embd()?,
        );
        generate_mtp_spec_core(
            &session.be,
            &*bind,
            model,
            &mut head_sess,
            &mut session.pool.slots[slot],
            budget,
            prompt_tokens,
            req,
            on_piece,
        )
    };
    session.refresh_max_ctx(slot);
    res
}

/// Metal twin of `generate_mtp_spec_vulkan_timed` — the SAME draft-verify-catchup driver over
/// the Apple-GPU trunk + head (raw native-dtype weight upload, `MtpHeadSession::new_metal`).
#[cfg(target_os = "macos")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn generate_mtp_spec_metal_timed(
    model: &crate::SeamModel,
    head: &MtpHeadWeights,
    prompt: &str,
    max_new: usize,
    req: Option<&crate::sampling::RequestCtx>,
    on_piece: impl FnMut(&str),
) -> Result<(crate::GenStats, MtpTiming)> {
    let prompt_tokens = model.encode(prompt)?;
    generate_mtp_spec_metal_timed_tokens(model, head, &prompt_tokens, max_new, req, on_piece)
}

/// Token-id twin of [`generate_mtp_spec_metal_timed`].
#[cfg(target_os = "macos")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn generate_mtp_spec_metal_timed_tokens(
    model: &crate::SeamModel,
    head: &MtpHeadWeights,
    prompt_tokens: &[u32],
    max_new: usize,
    req: Option<&crate::sampling::RequestCtx>,
    on_piece: impl FnMut(&str),
) -> Result<(crate::GenStats, MtpTiming)> {
    if crate::sampling::abort_requested(req) {
        return Ok((crate::GenStats::default(), MtpTiming::default()));
    }
    let cfg = model.config();
    let budget = MtpBudget::of(model, prompt_tokens.len(), max_new);
    let mtl = infr_metal::MetalBackend::new_with(model.cfg().clone())
        .map_err(|e| anyhow!("metal init: {e}"))?;
    let bind: &BindWeightFn = &|_name, tb, dt, _n| {
        let buf = mtl
            .alloc(tb.len().max(1), BufferUsage::Weights)
            .map_err(|e| anyhow!("{e}"))?;
        mtl.upload(buf.as_ref(), &tb.materialize())
            .map_err(|e| anyhow!("{e}"))?;
        Ok((buf, dt))
    };
    let mut head_sess = MtpHeadSession::new_metal(
        &mtl,
        model.gguf(),
        cfg,
        model.engine_cfg(),
        head,
        model.token_embd()?,
        budget.max_ctx,
    )?;
    let mut trunk_state = None;
    generate_mtp_spec_core(
        &mtl,
        bind,
        model,
        &mut head_sess,
        &mut trunk_state,
        budget,
        prompt_tokens,
        req,
        on_piece,
    )
}

/// CPU MTP driver — the exact-f32 reference (no GPU). Same draft-verify-catchup loop; used to
/// establish the acceptance-rate oracle (a backend whose head numerics differ from the trunk's
/// shows up as a lower alpha here vs on a GPU backend).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn generate_mtp_spec_cpu_timed(
    model: &crate::SeamModel,
    head: &MtpHeadWeights,
    prompt: &str,
    max_new: usize,
    req: Option<&crate::sampling::RequestCtx>,
    on_piece: impl FnMut(&str),
) -> Result<(crate::GenStats, MtpTiming)> {
    let prompt_tokens = model.encode(prompt)?;
    generate_mtp_spec_cpu_timed_tokens(model, head, &prompt_tokens, max_new, req, on_piece)
}

/// Token-id twin of [`generate_mtp_spec_cpu_timed`].
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn generate_mtp_spec_cpu_timed_tokens(
    model: &crate::SeamModel,
    head: &MtpHeadWeights,
    prompt_tokens: &[u32],
    max_new: usize,
    req: Option<&crate::sampling::RequestCtx>,
    on_piece: impl FnMut(&str),
) -> Result<(crate::GenStats, MtpTiming)> {
    if crate::sampling::abort_requested(req) {
        return Ok((crate::GenStats::default(), MtpTiming::default()));
    }
    let cfg = model.config();
    let budget = MtpBudget::of(model, prompt_tokens.len(), max_new);
    let cpu = infr_cpu::CpuBackend::new_with(model.engine_cfg().clone());
    let bind: &BindWeightFn = &|_name, tb, dt, _n| match tb {
        crate::seam::WBytes::Mmap(tb) => Ok((cpu.map_weight(tb), dt)),
        other => {
            let v = other.materialize();
            let buf = cpu
                .alloc(v.len().max(1), BufferUsage::Weights)
                .map_err(|e| anyhow!("{e}"))?;
            cpu.upload(buf.as_ref(), &v).map_err(|e| anyhow!("{e}"))?;
            Ok((buf, dt))
        }
    };
    let mut head_sess = MtpHeadSession::new_cpu(
        &cpu,
        model.gguf(),
        cfg,
        model.engine_cfg(),
        head,
        model.token_embd()?,
        budget.max_ctx,
    )?;
    let mut trunk_state = None;
    generate_mtp_spec_core(
        &cpu,
        bind,
        model,
        &mut head_sess,
        &mut trunk_state,
        budget,
        prompt_tokens,
        req,
        on_piece,
    )
}

/// CPU MTP driver on a persistent [`crate::seam::CpuResident`], reusing the slot's
/// `trunk_state`, `head_cache`, and `head_draft` across turns.
#[expect(
    clippy::too_many_arguments,
    reason = "resident, model, trunk slot, cached head, draft state, budget, tokens, request, and callback"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn generate_mtp_spec_cpu_session_tokens(
    res: &mut crate::seam::CpuResident,
    model: &crate::SeamModel,
    trunk_state: &mut Option<crate::seam::SeamKv>,
    head_cache: &mut MtpHeadCache,
    head_draft: &mut MtpDraftState,
    prompt_tokens: &[u32],
    max_new: usize,
    budget_reply: usize,
    max_ctx: usize,
    req: Option<&crate::sampling::RequestCtx>,
    on_piece: impl FnMut(&str),
) -> Result<(crate::GenStats, MtpTiming)> {
    if crate::sampling::abort_requested(req) {
        return Ok((crate::GenStats::default(), MtpTiming::default()));
    }
    let cfg = model.config();
    let budget = MtpBudget::with_ctx(max_new, budget_reply, max_ctx);
    let bind = crate::seam::cpu_bind_with(
        &res.be,
        res.store.clone(),
        cfg.moe.as_ref().map(|m| m.n_expert),
    );
    let mut head_sess = MtpHeadSession::from_cache(
        &res.be,
        cfg,
        model.engine_cfg(),
        head_cache,
        model.token_embd()?,
    );
    generate_mtp_spec_core_with(
        &res.be,
        &*bind,
        res.bound.as_ref(),
        model,
        &mut head_sess,
        head_draft,
        trunk_state,
        budget,
        prompt_tokens,
        req,
        on_piece,
    )
}

/// Non-timed Metal MTP driver (drops the [`MtpTiming`]) — the `ChatModel::generate` entry.
#[cfg(target_os = "macos")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn generate_mtp_spec_metal(
    model: &crate::SeamModel,
    head: &MtpHeadWeights,
    prompt: &str,
    max_new: usize,
    req: Option<&crate::sampling::RequestCtx>,
    on_piece: impl FnMut(&str),
) -> Result<crate::GenStats> {
    generate_mtp_spec_metal_timed(model, head, prompt, max_new, req, on_piece)
        .map(|(stats, _)| stats)
}

/// Token-id twin of [`generate_mtp_spec_metal`].
#[cfg(target_os = "macos")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn generate_mtp_spec_metal_tokens(
    model: &crate::SeamModel,
    head: &MtpHeadWeights,
    prompt_tokens: &[u32],
    max_new: usize,
    req: Option<&crate::sampling::RequestCtx>,
    on_piece: impl FnMut(&str),
) -> Result<crate::GenStats> {
    generate_mtp_spec_metal_timed_tokens(model, head, prompt_tokens, max_new, req, on_piece)
        .map(|(stats, _)| stats)
}
