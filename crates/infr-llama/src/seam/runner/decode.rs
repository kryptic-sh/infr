//! The ordinary prefill and decode of one call: the batched prefill, the decode loop around it,
//! and what the slot records afterwards. `replay` builds the record-once plan, `chain` runs
//! chunks of it, and `step` feeds one token.
use super::build::BuildCx;
use super::prefill::{batched_prefill, PrefillCtx};
use super::{resident_after_gen, GatedPlan, PrefillTap, SessionBufs};
use crate::seam::routing::{RouteAsk, RouteBufs};
use crate::seam::TokenEmbd;
use crate::{Config, EngineConfig, GenStats, PerLayerEmbd};
use anyhow::{anyhow, Result as AResult};
use chain::{chain_step, Chain};
use infr_core::backend::{Backend, Buffer, BufferUsage, Capabilities};
use infr_core::tensor::DType;
use infr_gguf::Gguf;
use replay::{record_plan, replays};
use step::{run_step, take_token};

mod chain;
mod replay;
mod step;

/// The ordinary prefill and decode of one call (`drive`): the model and the request, what the
/// session start and the graph builder settled, and the slot it runs in.
pub(super) struct Drive<'a, 'r, F> {
    pub(super) be: &'a dyn Backend,
    pub(super) c: &'a Config,
    pub(super) ec: &'a EngineConfig,
    pub(super) caps: Capabilities,
    pub(super) g: &'a Gguf,
    pub(super) token_embd: TokenEmbd<'a>,
    pub(super) ple: Option<&'a PerLayerEmbd>,
    pub(super) prompt: &'a [u32],
    pub(super) max_new: usize,
    pub(super) on_token: F,
    pub(super) start: usize,
    pub(super) req: Option<&'a crate::sampling::RequestCtx>,
    pub(super) constraint: Option<&'a mut crate::grammar::Constraint>,
    pub(super) logits_out: Option<&'a mut Vec<f32>>,
    pub(super) h_out: Option<&'a mut Vec<f32>>,
    pub(super) prefill_logits: Option<&'a mut PrefillTap>,
    pub(super) route: Option<&'a mut crate::seam::routing::RouteTap<'r>>,
    pub(super) route_ask: Option<RouteAsk>,
    pub(super) moe_batched_ok: bool,
    pub(super) gpu_embed: bool,
    pub(super) gpu_ple: bool,
    pub(super) hash_ids: bool,
    pub(super) gemma: bool,
    pub(super) e2b: bool,
    pub(super) ne: usize,
    pub(super) max_ctx: usize,
    pub(super) kv_ring: bool,
    pub(super) ring_ubatch: usize,
    pub(super) k_fmt: DType,
    pub(super) v_fmt: DType,
    pub(super) bufs: SessionBufs<'a>,
    pub(super) cached: &'a mut Vec<u32>,
    pub(super) written_end: &'a mut usize,
    pub(super) delta_snapshot_refused: &'a mut bool,
    pub(super) mtp_delta_ckpt: &'a mut Option<crate::seam::weights::MtpDeltaCkpt>,
    pub(super) moe_promotion: &'a mut Option<crate::seam::MoePromotion>,
    pub(super) sampler: crate::sampling::Sampler,
    pub(super) rng: u64,
    pub(super) penalties: Option<crate::sampling::Penalties>,
    pub(super) decode_feed: Option<&'a [u32]>,
    pub(super) logprobs: Option<usize>,
    pub(super) gpu_argmax: bool,
    pub(super) gpu_sample: bool,
    pub(super) build: &'a BuildCx<'a>,
}

/// What the decode steps of one call share and none of them changes.
#[derive(Clone, Copy)]
struct DecodeCx<'a, 'b> {
    be: &'a dyn Backend,
    c: &'a Config,
    ec: &'a EngineConfig,
    req: Option<&'a crate::sampling::RequestCtx>,
    g: &'a Gguf,
    token_embd: TokenEmbd<'a>,
    ple: Option<&'a PerLayerEmbd>,
    prompt: &'a [u32],
    max_new: usize,
    build: &'a BuildCx<'b>,
    bufs: SessionBufs<'a>,
    /// The id a step is fed.
    dec_ids_buf: &'a dyn Buffer,
    u_buf: &'a dyn Buffer,
    /// The id a step samples on the device.
    id_out: &'a dyn Buffer,
    dec_route: &'a Option<RouteBufs>,
    gpu_embed: bool,
    gpu_argmax: bool,
    gpu_sample: bool,
    hash_ids: bool,
    ne: usize,
    embed_scale: f32,
    /// The first position this loop feeds.
    #[cfg(feature = "mutations")]
    decode_start: usize,
    ro_copy_logits_to_host: bool,
    ignore_eos: bool,
    chain_n: usize,
    decode_feed: Option<&'a [u32]>,
    logprobs: Option<usize>,
    sampler: crate::sampling::Sampler,
    prof_dec: bool,
}

/// What the decode steps change.
struct DecodeState<'a> {
    out: Vec<u32>,
    cur: Vec<u32>,
    logits: Vec<f32>,
    rng: u64,
    penalties: Option<crate::sampling::Penalties>,
    constraint: Option<&'a mut crate::grammar::Constraint>,
    logits_out: Option<&'a mut Vec<f32>>,
    h_out: Option<&'a mut Vec<f32>>,
    /// Host-side mirror of `u_buf`'s 64 slots. `Backend::upload` has no partial-buffer/offset
    /// form, so setting one slot re-uploads the whole 256 bytes from this mirror — negligible cost.
    /// Positions monotonically increase and are consumed before their slot wraps (mod 64), so no
    /// read ever observes a stale draw from 64 tokens ago within the active window.
    u_ring_host: [f32; 64],
    written_end: &'a mut usize,
    /// Highest absolute position whose KV row was actually WRITTEN by a kept token this call —
    /// the single source of truth for the teardown's `cached` (see `resident_after_gen`). Seeded
    /// to the last already-resident position: rows `0..decode_start` are live from the
    /// session-cache reuse (`start`) plus the batched prefill (which fills through `plen-2`), so
    /// the highest is `decode_start - 1` (`None` when nothing is resident yet). Bumped after every
    /// executed step.
    last_written: Option<usize>,
    prompt_t: std::time::Duration,
    decode_t: std::time::Duration,
    decode_n: usize,
    /// Of `decode_n`, the tokens that came back from chained submits (`GenStats::n_chained`).
    chained_n: usize,
    /// The smallest chain the backend allowed at the clamp (`GenStats::decode_chain_allowed`).
    chain_allowed: Option<usize>,
    /// Set where the decode loop ends because the model finished (EOS, or a constrained span
    /// completing) rather than on the budget or an abort — see `GenStats::natural_stop`.
    natural_stop: bool,
    /// Set by a constrained step that found the grammar stuck — see `GenStats::grammar_stuck`.
    grammar_stuck: bool,
    dec_setup: std::time::Duration,
    dec_exec: std::time::Duration,
}

/// Prefill what the slot does not hold yet, then decode.
pub(super) fn drive<F: FnMut(u32)>(cx: Drive<'_, '_, F>) -> AResult<(Vec<u32>, GenStats)> {
    let Drive {
        be,
        c,
        ec,
        caps,
        g,
        token_embd,
        ple,
        prompt,
        max_new,
        mut on_token,
        start,
        req,
        constraint,
        logits_out,
        h_out,
        prefill_logits,
        mut route,
        route_ask,
        moe_batched_ok,
        gpu_embed,
        gpu_ple,
        hash_ids,
        gemma,
        e2b,
        ne,
        max_ctx,
        kv_ring,
        ring_ubatch,
        k_fmt,
        v_fmt,
        bufs,
        cached,
        written_end,
        delta_snapshot_refused,
        mtp_delta_ckpt,
        moe_promotion,
        sampler,
        rng,
        penalties,
        decode_feed,
        logprobs,
        gpu_argmax,
        gpu_sample,
        build,
    } = cx;
    let SessionBufs {
        kbufs,
        vbufs,
        host_logits,
        ..
    } = bufs;
    // ── drive ───────────────────────────────────────────────────────────────────────
    // The per-call decode IO buffers. These are `be.alloc`s, and on Vulkan an `alloc` zero-fills
    // through a one-shot command buffer — i.e. it RECORDS, so it needs the baton exactly like a
    // step does (see `StepGate`: the command pool is externally synchronised, and the backend hands
    // its handle out from under the mutex). Scoped so the baton is released before the prefill loop
    // below, which takes its own per-chunk turn.
    let (tok_id_buf, dec_ids_buf, u_buf) = {
        let _gp = req.and_then(|r| r.gate_pass());
        let tok_id_buf = be
            .alloc(4, BufferUsage::Readback)
            .map_err(|e| anyhow!("{e}"))?;
        // GPU embed gather: the decode loop's 4-byte token-id input (replaces the n_embd*4 host
        // embed + hidden upload when `gpu_embed`).
        let dec_ids_buf = be
            .alloc(4, BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?;
        // GPU stochastic sampling: the host-drawn uniform(s) for `Op::Sample`'s `u` Input — a 64-slot
        // ring (mirrors the chained id-log ring), indexed by `pos & 63` in BOTH the per-token and
        // chained paths so a record-once recording can be replayed either way (see adapter.rs
        // `Recorder::sample_topk_chain`). Sized 64*4 unconditionally: the same buffer is bound whether
        // or not this decode ever actually chains.
        let u_buf = be
            .alloc(64 * 4, BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?;
        (tok_id_buf, dec_ids_buf, u_buf)
    };
    // Chained decode: when the graph both GATHERS from an id input and SAMPLES an id output,
    // bind them to the SAME buffer — within one iteration the gather reads before the sampler
    // writes, and across chained iterations the sampler's id feeds the next gather directly
    // on-device. Per-token mode is unaffected (the host re-uploads the fed id every step and
    // reads the sampled one back from the same slot).
    let id_out: &dyn Buffer = if gpu_embed {
        dec_ids_buf.as_ref()
    } else {
        tok_id_buf.as_ref()
    };
    let embed_scale = if gemma { (ne as f32).sqrt() } else { 1.0 };
    // INFR_PROF_STAGES=1: report prompt-ingest + decode tok/s to stderr (CPU perf iteration).
    let prof = ec.prof.stages;
    let mut prompt_t = std::time::Duration::ZERO;
    // `prof.stages` (INFR_PROF_STAGES): split decode per-token wall time into host setup (build
    // graph + compile + bind) vs execute (record + submit + GPU + wait) to guide the
    // record-once-replay decision. Hoisted here, ABOVE the loop — the old read was a `getenv` on
    // EVERY decode step (R6).
    let prof_dec = ec.prof.stages;

    let decode_start = batched_prefill(PrefillCtx {
        be,
        c,
        ec,
        caps: &caps,
        g,
        token_embd,
        ple,
        prompt,
        start,
        req,
        prefill_logits,
        route: route.as_deref_mut(),
        moe_batched_ok,
        gpu_embed,
        gpu_ple,
        hash_ids,
        e2b,
        ne,
        embed_scale,
        kv_ring,
        ring_ubatch,
        bufs,
        written_end: &mut *written_end,
        prompt_t: &mut prompt_t,
        build,
    })?;

    // Record-once decode: on a backend that replays (the Vulkan and Metal seams), build, compile
    // and bind ONE decode plan here and reuse it across the whole decode loop. The backend records
    // the graph once and replays it per token, reading `pos` from the bound positions buffer (and,
    // on Vulkan, a params SSBO), so the baked pos=0 is irrelevant and the per-token host cost
    // drops to the emb/pos (+ E2B ipl) uploads. Backends without `decode_replay` (the CPU
    // interpreter, which reads the baked `pos`) and every model whose plan will not replay keep
    // rebuilding and recompiling per token (`run_step`).
    //
    // Correctness does NOT rest on `replays`. The plan bakes pos=0/kv_len=1, which is right
    // only when the backend replays it, so after compiling it the runner asks the backend
    // (`Backend::decode_replay_ready`) and drops it for the per-token path on a "no"; the graph
    // also carries `Graph::replay_only`, so a backend that is asked to run it without replaying
    // returns an error instead of decoding every token at row 0. The terms of `replays` copy
    // Vulkan's refusals (`decode_eligible` and its pagers) only to skip building a replay plan
    // that would be refused, and its scratch with it: a missing term costs that build, nothing
    // more. They are not Metal's rules (Metal answers for itself, and also accepts plans its
    // static walk decodes with live positions). INFR_SEAM_NO_REPLAY=1 forces the per-token path (INFR_PROF_OPS
    // per-op GPU timestamps work there; the replay path can't report them).
    let dyn_replay = replays(be, c, ec, &caps, k_fmt, v_fmt, &h_out);
    // The routing tap's buffers for the per-token graphs (`RouteTap`), one row each: the
    // record-once plan and every per-token rebuild bind these, and each step uploads the
    // reference's selection into them and reads the router's own back.
    let dec_route = match (route.as_deref(), &c.moe) {
        (Some(tap), Some(mc)) => {
            let _gp = req.and_then(|r| r.gate_pass());
            Some(RouteBufs::alloc(
                be,
                crate::seam::routing::router_selected_layers(c),
                1,
                mc,
                tap,
            )?)
        }
        _ => None,
    };
    let ro_copy_logits_to_host =
        host_logits.host_copy_target().is_some() && !(gpu_argmax || gpu_sample);
    // INFR_IGNORE_EOS=1 (benchmarks): decode the full requested count — a model that emits EOS
    // instantly on a dummy context (gemma at depth) otherwise "finishes" 64 tokens in one step
    // and the reported tok/s is fiction. llama-bench ignores EOS the same way.
    let ignore_eos = ec.sampling.ignore_eos;
    let cx = DecodeCx {
        be,
        c,
        ec,
        req,
        g,
        token_embd,
        ple,
        prompt,
        max_new,
        build,
        bufs,
        dec_ids_buf: dec_ids_buf.as_ref(),
        u_buf: u_buf.as_ref(),
        id_out,
        dec_route: &dec_route,
        gpu_embed,
        gpu_argmax,
        gpu_sample,
        hash_ids,
        ne,
        embed_scale,
        #[cfg(feature = "mutations")]
        decode_start,
        ro_copy_logits_to_host,
        ignore_eos,
        chain_n: ec.spec.decode_chain,
        decode_feed,
        logprobs,
        sampler,
        prof_dec,
    };
    // Wrap the record-once plan in an RAII drop guard declared OUTSIDE every per-step `GatePass`
    // scope so teardown (`RecordedCmd::drop` -> `vkQueueWaitIdle` + `vkFreeCommandBuffers`) ALWAYS
    // acquires the `StepGate` baton — on normal exit, on `?`, and on panic unwind — without ever
    // re-entering the non-reentrant ticket lock (any inner `_gp` in the decode loop or mutations
    // block drops before `ro` does).
    let ro = GatedPlan::new(req, if dyn_replay { record_plan(&cx)? } else { None });
    // Chained decode (Vulkan): run N decode iterations in ONE submission — the sampled id feeds
    // the next iteration's embed gather on-device (shared `id_out` slot), params self-advance,
    // and the N ids come back from the replay's id ring in one readback. Falls back to the
    // per-token path whenever any step needs host work (grammar, logits_out, temp sampling's
    // per-step uniform) or the backend declines. INFR_DECODE_CHAIN sets N (default 8, 0/1 off).
    // gemma4-E2B can't chain: its per-layer token-embedding rows (`ipl_buf`) are host-gathered
    // per FED token — chained iterations 2..n would read the first token's stale rows. Lifting
    // this needs the per-layer table resident + gathered on-device (task #28 follow-up).
    // Temperature sampling chains too (`gpu_sample`): `Op::Sample`'s `u` ring lets the SAME
    // recording replay chained — see adapter.rs `Recorder::sample_topk_chain`. The gate reads
    // `kernels.vulkan.gpu_pos` (`INFR_NO_GPU_POS`) on every backend: without it a Vulkan recording
    // cannot advance its own positions and declines every chunk (`Backend::execute_chain`), so
    // not attempting one saves its uploads. Metal never reads the key, so turning it off there
    // gives up chains Metal could have run.
    let can_chain = gpu_embed
        && (gpu_argmax || gpu_sample)
        // A chain feeds each step's sampled id on the device, with no host step between them to
        // upload a selection or read one back.
        && route_ask.is_none()
        && ro.is_some()
        && cx.chain_n >= 2
        && cx.bufs.ipl_buf.is_none()
        // A chain feeds each step the id the device sampled; a decode feed replaces that id.
        && decode_feed.is_none()
        && ec.kernels.vulkan.gpu_pos;
    // A recurrent model (qwen35, LFM3): a chain runs every one of its steps on the device, so a turn
    // that stops partway leaves the recurrent state past what `cached` will record. Snapshot it
    // here, at the prefill boundary, where it has consumed exactly `decode_start` tokens, so the
    // next turn can resume from this point instead of re-prefilling from zero (`Start::Resume`,
    // from `session_start`). One copy per generation, and only when a chain can run: the per-token
    // path never runs past its stop. Best effort: the context fit prices this second copy of the
    // state (`kv_bytes_estimate_fmt`), but the device can still refuse it (another process, a
    // context the caller pinned). That must not fail a request whose prefill is already paid for;
    // without the snapshot a turn after a mid-chain stop just re-prefills from zero. A refusal is
    // remembered so it is neither retried nor logged per turn.
    if c.has_recurrent_state()
        && !*delta_snapshot_refused
        && can_chain
        && decode_start > 0
        && max_new >= 2
        && be.max_decode_chain() >= 2
    {
        let _gp = req.and_then(|r| r.gate_pass());
        if let Err(e) =
            crate::seam::weights::snapshot_delta(be, c, kbufs, vbufs, mtp_delta_ckpt, decode_start)
        {
            crate::seam::weights::invalidate_delta(mtp_delta_ckpt);
            *delta_snapshot_refused = true;
            tracing::warn!(
                "[infr] no snapshot of the recurrent state at the prefill boundary ({e}); \
                 on this slot, a turn after a stop mid-chain re-prefills from zero"
            );
        }
    }
    // Every forward from here on feeds one position: the decode phase of the precision report, a
    // prompt this call did not batch-prefill included.
    be.op_phase(infr_core::precision::Phase::Decode);
    let end = prompt.len() + max_new;
    let mut pos = decode_start;
    let mut st = DecodeState {
        out: Vec::new(),
        cur: prompt.to_vec(),
        logits: vec![0f32; c.vocab],
        rng,
        penalties,
        constraint,
        logits_out,
        h_out,
        u_ring_host: [0f32; 64],
        written_end,
        last_written: decode_start.checked_sub(1),
        prompt_t,
        decode_t: std::time::Duration::ZERO,
        decode_n: 0,
        chained_n: 0,
        chain_allowed: None,
        natural_stop: false,
        grammar_stuck: false,
        dec_setup: std::time::Duration::ZERO,
        dec_exec: std::time::Duration::ZERO,
    };
    while pos < end {
        // `max_new == 0` (prefill-only: bench pp, session cache warming) must still FEED the
        // prompt: models without a batched-prefill path (MoE with non-Q4_K expert banks, E2B
        // short suffixes) do their entire prefill in this loop — breaking before the prompt is
        // consumed skips their KV fill and reports a zero prompt time (bench pp printed 512e9
        // t/s for qwen35moe UD quants). Only break once every prompt position but the frontier
        // has been processed (the frontier token stays un-fed at max_new == 0, matching the
        // batched-prefill path's plen-1 contract).
        if st.out.len() >= max_new && pos + 1 >= prompt.len() {
            break;
        }
        // Shutdown (SIGINT/SIGTERM), polled at the TOP of the loop as well as at the existing
        // bottom-of-loop stop checks. The bottom checks only run on a step that SAMPLED, so the
        // per-token PROMPT-feed steps this loop also does (MoE / gemma-E2B / short suffixes, which
        // have no batched-prefill path) had no stop check at all — a Ctrl-C during one of those
        // prefills would have fed the whole prompt, one submit at a time, before anything noticed.
        // Whatever partial output was already streamed stands; the caller reports it.
        if crate::sampling::abort_requested(req) {
            break;
        }
        // ONE turn on the GPU per loop iteration — a single decode step, or one chained chunk of
        // `chain_n` steps (the `can_chain` branch below submits them as one recording). Dropped at
        // the end of the iteration (including on `continue`, `break`, and `?`), handing the baton
        // to the longest-waiting sequence. THIS is the token-granularity round-robin: no request
        // can be head-of-line blocked behind another's whole generation, only behind one step of it.
        // `req` None (run/bench/tests) constructs nothing.
        let _gp = req.and_then(|r| r.gate_pass());
        if can_chain
            && pos + 1 >= prompt.len()
            && pos + 1 == st.cur.len()
            && st.logits_out.is_none()
        {
            match chain_step(&cx, &mut st, &ro, &mut on_token, pos)? {
                Chain::Declined => {}
                Chain::Stopped => break,
                Chain::Advanced(fed) => {
                    pos += fed;
                    continue;
                }
            }
        }
        let ran = run_step(&cx, &mut st, &ro, route.as_deref_mut(), pos)?;
        if take_token(&cx, &mut st, &ran, &mut on_token)? {
            break;
        }
        pos += 1;
    }
    // TEARDOWN IS GPU WORK TOO. The record-once replay plan owns a Vulkan command buffer, and
    // dropping it runs `RecordedCmd::drop` -> `vkQueueWaitIdle` + `vkFreeCommandBuffers`. Left to
    // fall out of scope at the end of this function it would do that OUTSIDE the baton — and N
    // sequences finishing at once would then hit the queue and the command pool concurrently, which
    // is exactly the "externally synchronised" rule Vulkan states for both. The validation layer
    // caught this (UNASSIGNED-Threading-MultipleThreads-Write on VkQueue) even though every
    // *stepping* call site was already gated: the leak was in the destructor, not the hot loop.
    //
    // So take one last turn and drop it deliberately. (The prefill chunk plans are declared INSIDE
    // their gated scope, so they already drop before that scope's baton is released — drop order is
    // reverse-declaration and `_gp` is declared first.)
    #[cfg(feature = "mutations")]
    if let (Some(_), Some(last)) = (ro.as_ref(), st.last_written) {
        if crate::mutation::negates_last_row(c, last > decode_start) {
            if v_fmt != DType::F16 {
                return Err(anyhow!(
                    "the planted row negation is written for an f16 V cache, not {v_fmt:?}"
                ));
            }
            let _gp = req.and_then(|r| r.gate_pass());
            let row = infr_core::budget::kv_fmt_bytes(v_fmt, crate::seam::kv_row_elems(c, 0).1);
            let mut rows = vec![0u8; (last + 1) * row];
            be.download(vbufs[0].as_ref(), &mut rows)
                .map_err(|e| anyhow!("{e}"))?;
            crate::mutation::negate_f16(&mut rows[last * row..]);
            be.upload(vbufs[0].as_ref(), &rows)
                .map_err(|e| anyhow!("{e}"))?;
        }
    }
    // `GatedPlan::drop` acquires the `StepGate` baton before releasing the inner plan, so this
    // explicit drop (as well as any `?` or unwind above) tears down the command buffer under the
    // baton without double-acquiring it.
    drop(ro);
    if prof {
        let ts = |d: std::time::Duration, n: usize| {
            if d.as_secs_f64() > 0.0 {
                n as f64 / d.as_secs_f64()
            } else {
                0.0
            }
        };
        tracing::info!(
            "[cpu prof] prompt {} tok in {:.2}s ({:.1} tok/s) | decode {} tok in {:.2}s ({:.2} tok/s)",
            prompt.len(),
            st.prompt_t.as_secs_f64(),
            ts(st.prompt_t, prompt.len()),
            st.decode_n,
            st.decode_t.as_secs_f64(),
            ts(st.decode_t, st.decode_n),
        );
    }
    if prof_dec && st.decode_n > 0 {
        tracing::info!(
            "[dec prof] {} decode tok | setup(build+compile+bind) {:.3}ms/tok | exec(record+submit+gpu) {:.3}ms/tok",
            st.decode_n,
            st.dec_setup.as_secs_f64() * 1e3 / st.decode_n as f64,
            st.dec_exec.as_secs_f64() * 1e3 / st.decode_n as f64,
        );
    }
    // Record what the KV cache now holds for the next turn's prefix diff, straight from the
    // per-step `last_written` bookkeeping (`resident_after_gen`): exactly the tokens whose KV rows
    // were actually written by a kept token. This excludes the final sampled token (pushed to
    // `out` but never fed back), the `max_new == 0` un-fed frontier (the loop breaks before
    // feeding it — recording it corrupted the next "session cache warming" turn), and any
    // grammar-forced tokens queued past the frontier that a break left un-fed. On every run where
    // the old `prompt ++ out[..out.len()-1]` was already correct this is byte-identical to it.
    *cached = resident_after_gen(&st.cur, st.last_written);
    check_act_reserve(&cx, &caps, max_ctx, e2b);
    // Plan 14 Q's safe point: every forward of this call has drained (the replay tape was dropped
    // under a gate above), so a paged MoE expert layer may be promoted into VRAM before the next
    // call. The policy itself decides — room freed since load, confirmed by a second reading,
    // never during a forward — and takes the request's step gate around the promotion.
    crate::seam::promote_moe_expert_layer(be, moe_promotion, req);
    let stats = GenStats {
        // The tokens actually PREFILLED this call (the un-cached suffix) — the TTFT-honest count.
        n_prompt: prompt.len() - start,
        prompt_secs: st.prompt_t.as_secs_f64(),
        n_gen: st.decode_n,
        decode_secs: st.decode_t.as_secs_f64(),
        n_cached: start,
        // Only the callers that lower `max_new` to the context left know it was lowered.
        ctx_full: false,
        natural_stop: st.natural_stop,
        grammar_stuck: st.grammar_stuck,
        n_chained: st.chained_n,
        decode_chain_allowed: st.chain_allowed,
    };
    Ok((st.out, stats))
}

/// Compare the activation reserve the context was sized with against the peak the backend saw.
fn check_act_reserve(cx: &DecodeCx<'_, '_>, caps: &Capabilities, max_ctx: usize, e2b: bool) {
    let DecodeCx {
        be, c, ec, bufs, ..
    } = *cx;
    let SessionBufs { host_logits, .. } = bufs;
    // The activation reserve is a PREDICTION, and this is the one place the predicted quantity can
    // be compared with what happened: the backend's high-water mark of concurrently-live
    // activation bytes. Nothing else in the tree observes it, so without this a reserve wrong by a
    // factor stays invisible until it fails an allocation on some other model. Reported at WARN
    // because an over-run means every context this model advertises was sized against a number
    // that does not hold.
    if let Some(peak) = be.memory().map(|memory| memory.activation_peak()) {
        let rows = crate::seam::ubatch_rows(ec);
        // Both halves of what a prefill holds live, so the comparison stays honest in either
        // order: the per-chunk scratch, plus — for a session that may prefill layer-major — the
        // whole prompt's residual stream, which is exactly what the placement budgets were told
        // to leave room for. A prompt that ran chunk-major anyway (one chunk, or a cache holding
        // every block: `layer_major_this_prompt`) peaks below that, which is not an over-run.
        // The backend's live activations also hold every forked slot's decode logits row, and the
        // reserve prices one.
        let reserved = crate::seam::dense_act_reserve_at(c, max_ctx, rows)
            .saturating_add(
                if crate::seam::layer_major_prefill(ec, caps, be.dense_paged(), !e2b) {
                    crate::seam::layer_major_act_bytes(c, max_ctx, rows)
                } else {
                    0
                },
            )
            .saturating_add(crate::seam::extra_slot_logits_rows(
                c,
                host_logits.live_rows(),
            ));
        // RUST_LOG=debug turns this into the measurement the reserve is re-fit against; the WARN
        // below is what a user sees when the prediction was wrong in the direction that hurts.
        tracing::debug!(
            activation_peak = peak,
            reserved,
            prefill_chunk = rows,
            ctx = max_ctx,
            "activations peaked at {:.0} MiB against a {:.0} MiB reserve",
            peak as f64 / (1u64 << 20) as f64,
            reserved as f64 / (1u64 << 20) as f64,
        );
        if peak > reserved && crate::seam::claim_act_over_reserve_report() {
            tracing::warn!(
                activation_peak = peak,
                reserved,
                prefill_chunk = rows,
                ctx = max_ctx,
                "activation reserve too low: {:.0} MiB of activations were live at once against a \
                 {:.0} MiB reserve — every context sized with this reserve is optimistic by the \
                 difference (see `dense_act_reserve_at`)",
                peak as f64 / (1u64 << 20) as f64,
                reserved as f64 / (1u64 << 20) as f64,
            );
        }
    }
}
