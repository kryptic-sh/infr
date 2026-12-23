//! The ordinary prefill and decode of one call: the batched prefill, the record-once decode plan,
//! the chained and per-token decode loop, and what the slot records afterwards.
use super::prefill::{batched_prefill, PrefillCtx};
use super::{
    bind_layer_io, empty_step_outcome, replay_mirror_bypassed, replay_plan_covers_every_step,
    resident_after_gen, seed_step_uniform, upload_step_i32, DecodeHandles, GatedPlan, PrefillTap,
};
use crate::seam::routing::{RouteAsk, RouteBufs};
use crate::seam::{e2b_ipl_rows, kv_forces_static, TokenEmbd};
use crate::{Config, EngineConfig, GenStats, PerLayerEmbd};
use anyhow::{anyhow, Result as AResult};
use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage, Capabilities};
use infr_core::graph::Graph;
use infr_core::tensor::DType;
use infr_gguf::Gguf;

/// The graph builder `generate_dense_backend_bound` makes for one call: `batch`, `start_pos`,
/// `logits_rows`, `denoise`, `gpu_sc`, `dyn_sc_scale`, `h_tap`, `gpu_argmax`, `gpu_sample`,
/// `copy_logits_to_host`, `use_ids`, `mtp_verify` and the layer `span`.
pub(super) type BuildGraph<'a> = dyn Fn(
        usize,
        usize,
        usize,
        bool,
        Option<bool>,
        bool,
        bool,
        bool,
        bool,
        bool,
        bool,
        bool,
        Option<std::ops::Range<usize>>,
    ) -> (Graph, DecodeHandles)
    + 'a;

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
    pub(super) kbufs: &'a [Box<dyn Buffer>],
    pub(super) vbufs: &'a [Box<dyn Buffer>],
    pub(super) cbufs: &'a [Vec<Box<dyn Buffer>>],
    pub(super) wbufs: &'a [Box<dyn Buffer>],
    pub(super) rf_buf: &'a Option<(Box<dyn Buffer>, usize)>,
    pub(super) yff_buf: &'a Option<(Box<dyn Buffer>, usize)>,
    pub(super) hidden_buf: &'a dyn Buffer,
    pub(super) pos_buf: &'a dyn Buffer,
    pub(super) ipl_buf: &'a Option<Box<dyn Buffer>>,
    pub(super) host_logits: &'a crate::seam::logits::HostLogits,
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
    pub(super) build: &'a BuildGraph<'a>,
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
        mut constraint,
        mut logits_out,
        mut h_out,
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
        kbufs,
        vbufs,
        cbufs,
        wbufs,
        rf_buf,
        yff_buf,
        hidden_buf,
        pos_buf,
        ipl_buf,
        host_logits,
        cached,
        written_end,
        delta_snapshot_refused,
        mtp_delta_ckpt,
        moe_promotion,
        sampler,
        mut rng,
        mut penalties,
        decode_feed,
        logprobs,
        gpu_argmax,
        gpu_sample,
        build,
    } = cx;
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
    // Host-side mirror of `u_buf`'s 64 slots. `Backend::upload` has no partial-buffer/offset
    // form, so setting one slot re-uploads the whole 256 bytes from this mirror — negligible cost.
    // Positions monotonically increase and are consumed before their slot wraps (mod 64), so no
    // read ever observes a stale draw from 64 tokens ago within the active window.
    let mut u_ring_host = [0f32; 64];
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
    // A decode step's two possible per-step inputs, which are INDEPENDENT rather than either/or.
    // The token-id Input exists whenever `build` declared it — for the on-device embed gather, and
    // (deepseek4) for a hash-routed layer's `ffn_gate_tid2eid` selection gather, which needs the
    // ids even when the embedding stayed on the host because `token_embd`'s dtype has no gather
    // kernel. `hidden` is an Input exactly when the embedding did NOT come from the device gather.
    // Both binds live here so the record-once and per-token paths cannot drift apart.
    fn bind_step_input<'b>(
        b: &mut Bindings<'b>,
        h: &DecodeHandles,
        gpu_embed: bool,
        ids_buf: &'b dyn Buffer,
        hidden_buf: &'b dyn Buffer,
    ) {
        if let Some(ids) = h.tok_ids {
            b.bind(ids, ids_buf);
        }
        if !gpu_embed {
            b.bind(h.hidden, hidden_buf);
        }
    }
    let embed_scale = if gemma { (ne as f32).sqrt() } else { 1.0 };
    let mut out = Vec::new();
    let mut cur = prompt.to_vec();
    let mut logits = vec![0f32; c.vocab];
    // INFR_PROF_STAGES=1: report prompt-ingest + decode tok/s to stderr (CPU perf iteration).
    let prof = ec.prof.stages;
    let mut prompt_t = std::time::Duration::ZERO;
    let mut decode_t = std::time::Duration::ZERO;
    let mut decode_n = 0usize;
    // Of `decode_n`, the tokens that came back from chained submits (`GenStats::n_chained`).
    let mut chained_n = 0usize;
    // The smallest chain the backend allowed at the clamp (`GenStats::decode_chain_allowed`).
    let mut chain_allowed: Option<usize> = None;
    // Set where the decode loop ends because the model finished (EOS, or a constrained span
    // completing) rather than on the budget or an abort — see `GenStats::natural_stop`.
    let mut natural_stop = false;
    // Set by a constrained step that found the grammar stuck — see `GenStats::grammar_stuck`.
    let mut grammar_stuck = false;
    // `prof.stages` (INFR_PROF_STAGES): split decode per-token wall time into host setup (build
    // graph + compile + bind) vs execute (record + submit + GPU + wait) to guide the
    // record-once-replay decision. Hoisted here, ABOVE the loop — the old read was a `getenv` on
    // EVERY decode step (R6).
    let prof_dec = ec.prof.stages;
    let mut dec_setup = std::time::Duration::ZERO;
    let mut dec_exec = std::time::Duration::ZERO;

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
        kbufs,
        vbufs,
        cbufs,
        wbufs,
        rf_buf,
        yff_buf,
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
    // rebuilding and recompiling per token below.
    //
    // Correctness does NOT rest on the gate below. The plan bakes pos=0/kv_len=1, which is right
    // only when the backend replays it, so after compiling it the runner asks the backend
    // (`Backend::decode_replay_ready`) and drops it for the per-token path on a "no"; the graph
    // also carries `Graph::replay_only`, so a backend that is asked to run it without replaying
    // returns an error instead of decoding every token at row 0. The gate's terms below copy
    // Vulkan's refusals (`decode_eligible` and its pagers) only to skip building a replay plan
    // that would be refused, and its scratch with it: a missing term costs that build, nothing
    // more. They are not Metal's rules (Metal answers for itself, and also accepts plans its
    // static walk decodes with live positions). INFR_SEAM_NO_REPLAY=1 forces the per-token path (INFR_PROF_OPS
    // per-op GPU timestamps work there; the replay path can't report them).
    let mirror_admits = !be.moe_paged()
        // A dense streaming cache replays only while it holds every block: one that evicts
        // re-stages blocks into recycled slots every token, which a recording cannot follow.
        && (!be.dense_paged() || be.dense_holds_every_block())
        && !ec.kernels.vulkan.no_replay
        // DiffusionGemma graphs opt out of the replay tape entirely (`Graph::no_decode_replay`,
        // set in `build` above).
        && !c.diffusion_gemma
        // DeepSeek2 MLA: `Op::Mla` has no record-once dyn twin. Before the backend was asked,
        // missing this term ran the pos-0 tape statically: every token wrote its K to row 0 and
        // attention saw a one-row cache.
        && !c.deepseek2
        // DeepSeek V4: `Op::Attention { sinks }`, `Op::HyperConnectMix`/`Pre`/`Post`,
        // `Op::Rope { backward }` and `Op::QkNorm { weight: None }` have no dyn twin. The same
        // trap as deepseek2 once hid behind a `sliding_window = 1` test model, where attending
        // only your own row IS the right answer.
        && !c.deepseek4
        // A standalone f16 `WriteKv` has no dyn kernel: Vulkan replays an f16 K write only as
        // the rope→WriteKv pair its peephole fuses into the cache. Two K writes here are not that
        // pair: llama4's rope layers L2-norm the roped K before it is written —
        && !c.llama4
        // — and a NoPE layer (llama4's or smollm3's, `Config::is_nope_layer`) writes the raw K
        // through an `Op::Copy` cast with no rope at all.
        && c.no_rope_step == 0
        // Quantized/dense-alt KV caches ride a dequant→f16 prepass with a standalone WriteKv that
        // has no dyn kernel — EXCEPT coupled Q8_0 (K==V==Q8), which replays natively
        // (store_q8_dyn write + the planar-Q8 dyn attention read). A DECOUPLED Q8 side does not
        // (the dyn q8 kernels dequant both sides).
        && ((k_fmt == DType::Q8_0 && v_fmt == DType::Q8_0)
            || (!kv_forces_static(k_fmt) && !kv_forces_static(v_fmt)))
        // Vulkan's replayable attention head widths.
        && (0..c.n_layer)
            .all(|l| c.layer_head_dim(l).is_multiple_of(4) && c.layer_head_dim(l) <= 512);
    let dyn_replay = caps.decode_replay
        && (mirror_admits || replay_mirror_bypassed())
        // Not a mirror of a backend refusal, so the test bypass above does not lift it.
        && replay_plan_covers_every_step(c)
        // MTP h-tap (issue #33): the replay tape binds a FIXED set of tensors once: an
        // h-tap request changes the graph shape (an extra Output + Copy) per-call based on
        // whether THIS position is the one being sampled, which the static replay tape can't
        // express. Force the ordinary per-token rebuild path below when a caller wants the tap —
        // slower, but this is a validation-only hook (see `h_out`'s doc), never a hot path.
        && h_out.is_none();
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
    // Wrap the record-once plan in an RAII drop guard declared OUTSIDE every per-step `GatePass`
    // scope so teardown (`RecordedCmd::drop` -> `vkQueueWaitIdle` + `vkFreeCommandBuffers`) ALWAYS
    // acquires the `StepGate` baton — on normal exit, on `?`, and on panic unwind — without ever
    // re-entering the non-reentrant ticket lock (any inner `_gp` in the decode loop or mutations
    // block drops before `ro` does).
    let ro_copy_logits_to_host =
        host_logits.host_copy_target().is_some() && !(gpu_argmax || gpu_sample);
    let ro = GatedPlan::new(
        req,
        if dyn_replay {
            // Held across the build and compile like any step's turn. No tape is recorded here:
            // Vulkan records on the plan's first execute, and Metal's `compile` drops any tape it
            // holds and records on execute too.
            let _gp = req.and_then(|r| r.gate_pass());
            let (mut g, h) = build(
                1,
                0,
                1,
                false,
                None,
                false,
                false,
                gpu_argmax,
                gpu_sample,
                ro_copy_logits_to_host,
                gpu_embed,
                false, // mtp_verify: ordinary per-token decode, not MTP verify
                None,  // span: the whole model in one graph
            );
            // Baked at position 0 and valid for no other unless replayed: the backend refuses to run
            // it any other way (see `Graph::replay_only`).
            g.replay_only = true;
            let plan = be.compile(&g).map_err(|e| anyhow!("{e}"))?;
            let mut b = Bindings::new();
            bind_step_input(&mut b, &h, gpu_embed, dec_ids_buf.as_ref(), hidden_buf);
            b.bind(h.positions, pos_buf);
            if let (Some(pid), Some(ib)) = (h.pl_tok_in, &ipl_buf) {
                b.bind(pid, ib.as_ref());
            }
            if let Some(bufs) = &dec_route {
                bufs.bind(&mut b, &h.route);
            }
            bind_layer_io(
                &mut b,
                &h,
                c.n_layer,
                rf_buf,
                yff_buf,
                kbufs,
                vbufs,
                cbufs,
                &[],
                wbufs,
            );
            b.bind(
                h.logits.expect("decode build has logits"),
                host_logits.target(),
            );
            if let Some(lh) = h.logits_host {
                b.bind(
                    lh,
                    host_logits
                        .host_copy_target()
                        .expect("logits_host implies staged HostLogits"),
                );
            }
            if let Some(tid) = h.tok_id {
                b.bind(tid, id_out);
            }
            if let Some(uin) = h.u_in {
                b.bind(uin, u_buf.as_ref());
            }
            // The backend's own answer, not the gate's guess: a plan it will not replay is dropped
            // here and every token takes the per-token path below, built at its true position. So is
            // a graph with per-step inputs (V4's compressor plan, which the mirror above already
            // excludes): a replay keeps one position's values for every step, and they are not bound
            // here at all.
            (h.step_i32.is_empty() && be.decode_replay_ready(plan.as_ref(), &b))
                .then_some((plan, b))
        } else {
            None
        },
    );

    // INFR_IGNORE_EOS=1 (benchmarks): decode the full requested count — a model that emits EOS
    // instantly on a dummy context (gemma at depth) otherwise "finishes" 64 tokens in one step
    // and the reported tok/s is fiction. llama-bench ignores EOS the same way.
    let ignore_eos = ec.sampling.ignore_eos;
    // Chained decode (Vulkan): run N decode iterations in ONE submission — the sampled id feeds
    // the next iteration's embed gather on-device (shared `id_out` slot), params self-advance,
    // and the N ids come back from the replay's id ring in one readback. Falls back to the
    // per-token path whenever any step needs host work (grammar, logits_out, temp sampling's
    // per-step uniform) or the backend declines. INFR_DECODE_CHAIN sets N (default 8, 0/1 off).
    let chain_n: usize = ec.spec.decode_chain;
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
        && chain_n >= 2
        && ipl_buf.is_none()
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
    // Highest absolute position whose KV row was actually WRITTEN by a kept token this call — the
    // single source of truth for the teardown's `cached` (see `resident_after_gen`). Seeded to the
    // last already-resident position: rows `0..decode_start` are live from the session-cache reuse
    // (`start`) plus the batched prefill (which fills through `plen-2`), so the highest is
    // `decode_start - 1` (`None` when nothing is resident yet). Bumped after every executed step.
    let mut last_written: Option<usize> = decode_start.checked_sub(1);
    while pos < end {
        // `max_new == 0` (prefill-only: bench pp, session cache warming) must still FEED the
        // prompt: models without a batched-prefill path (MoE with non-Q4_K expert banks, E2B
        // short suffixes) do their entire prefill in this loop — breaking before the prompt is
        // consumed skips their KV fill and reports a zero prompt time (bench pp printed 512e9
        // t/s for qwen35moe UD quants). Only break once every prompt position but the frontier
        // has been processed (the frontier token stays un-fed at max_new == 0, matching the
        // batched-prefill path's plen-1 contract).
        if out.len() >= max_new && pos + 1 >= prompt.len() {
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
        if can_chain && pos + 1 >= prompt.len() && pos + 1 == cur.len() && logits_out.is_none() {
            // Clamped by the backend's watchdog budget too: a chain is one submit of `n` decode
            // steps, and on a slow device that submit has to stay short (see
            // `Backend::max_decode_chain`). A backend may still decline the chain or return fewer
            // ids than asked (see `Backend::execute_chain`); the sampling stream advances only by
            // the steps that ran, so either leaves it where a per-token run would be.
            let allowed = be.max_decode_chain();
            chain_allowed = Some(chain_allowed.map_or(allowed, |a| a.min(allowed)));
            let n = chain_n.min(max_new - out.len()).min(64).min(allowed);
            if n >= 2 {
                let step_t0 = std::time::Instant::now();
                // Seed the shared id slot with the token to feed (the previous chunk's last
                // sampled id is already there device-side, but forced/first tokens aren't) and
                // the position (read ONCE, at replay-record time — the chain may be the very
                // first decode step, before the per-token path ever wrote pos_buf).
                #[cfg(feature = "mutations")]
                let seed = crate::mutation::fed_token(c, &cur, pos, pos > decode_start);
                #[cfg(not(feature = "mutations"))]
                let seed = cur[pos];
                be.upload(dec_ids_buf.as_ref(), bytemuck::cast_slice(&[seed as i32]))
                    .map_err(|e| anyhow!("{e}"))?;
                be.upload(pos_buf, bytemuck::cast_slice(&[pos as i32]))
                    .map_err(|e| anyhow!("{e}"))?;
                // GPU stochastic sampling: draw this chunk's `n` uniforms from a copy of the SAME
                // xorshift stream the per-token path consumes (one per frontier token, in order;
                // `rng` itself advances below, by the steps that ran) and seed the ring slots the
                // chained replay will read. Replay `j` (1-indexed within this
                // chunk) feeds the token at sequence position `pos+j-1` (replay 1 feeds THIS
                // iteration's frontier token, `cur[pos]`, just uploaded above) and its
                // `params_advance` lands on the adapter's `p0+j` where `p0 = pos-1` (the runner's
                // `pos` tracks one AHEAD of the device's pre-call `params[0]`, matching
                // `execute_chain`'s own `p0+1..=p0+n` accounting) — so replay `j`'s ring slot is
                // `(p0+j)&63 = (pos+j-1)&63`, i.e. slots `pos .. pos+n-1` for `i in 0..n`.
                if gpu_sample {
                    let mut ahead = rng;
                    for i in 0..n {
                        u_ring_host[(pos + i) & 63] = crate::sampling::next_uniform(&mut ahead);
                    }
                    be.upload(u_buf.as_ref(), bytemuck::cast_slice(&u_ring_host))
                        .map_err(|e| anyhow!("{e}"))?;
                }
                let (plan, b) = ro.as_ref().expect("can_chain implies record-once");
                // Every one of the `n` steps runs on the device, whatever the host keeps.
                let written_before = *written_end;
                *written_end = (*written_end).max(pos + n);
                if let Some(ids) = be
                    .execute_chain(plan.as_ref(), b, n)
                    .map_err(|e| anyhow!("{e}"))?
                {
                    // Each step that ran used one draw, in order, so the stream moves past those
                    // alone: a chain cut short leaves it where a per-token run would be.
                    if gpu_sample {
                        for _ in &ids {
                            crate::sampling::next_uniform(&mut rng);
                        }
                    }
                    let mut stop = false;
                    let mut fed = 0usize;
                    for &id in &ids {
                        out.push(id);
                        decode_n += 1;
                        chained_n += 1;
                        fed += 1;
                        let is_eos = !ignore_eos && (c.eos_ids.contains(&id) || id == c.eos);
                        if is_eos {
                            stop = true;
                            natural_stop = true;
                            break;
                        }
                        on_token(id);
                        cur.push(id);
                        // `abort_requested` was NOT polled here before (pre-existing bug, reported):
                        // the chained path is the DEFAULT decode fast path (greedy + gpu_embed), so
                        // an `infr serve` request with a `stop` sequence kept generating all the way
                        // to `max_tokens` after its stop had already fired. The client's TEXT was
                        // right (StopMatcher suppresses emission after a hit) but the server burned
                        // the whole budget on tokens nobody would ever see — and, now, held a slot
                        // other requests were queued behind. Same shape as the EOS/max_new checks.
                        if out.len() >= max_new || crate::sampling::abort_requested(req) {
                            stop = true;
                            break;
                        }
                    }
                    decode_t += step_t0.elapsed();
                    // The chain fed positions `pos..pos+fed-1` with kept tokens (`cur[pos]` then
                    // each accepted sampled id); the final sampled id was pushed but never fed, so
                    // its row isn't written — `pos + fed - 1` is the last materialized position.
                    // Matches the old `prompt ++ out[..out.len()-1]` teardown on every chain case.
                    if fed > 0 {
                        last_written = Some(pos + fed - 1);
                    }
                    if stop {
                        break;
                    }
                    pos += fed;
                    continue;
                }
                // Backend declined (e.g. adapter fell back to static) — per-token path below.
                // A decline means no step ran (`Backend::execute_chain`), so the mark goes back
                // to where it was; the per-token path raises it for `pos` itself. `rng` has not
                // moved, and that path writes its own draw into every ring slot it reads.
                *written_end = written_before;
            }
        }
        let step_t0 = std::time::Instant::now();
        // The loop's first step is the first execution of the record-once plan in this call.
        #[cfg(feature = "mutations")]
        let tok =
            crate::mutation::fed_token(c, &cur, pos, ro.is_some() && pos > decode_start) as usize;
        #[cfg(not(feature = "mutations"))]
        let tok = cur[pos] as usize;
        // The 4-byte token id, uploaded whenever the graph declared the ids Input: for the embed
        // gather (`gpu_embed`), and for a deepseek4 hash-routed layer's `ffn_gate_tid2eid`
        // selection gather (`hash_ids`), which needs it independently of how the embedding was
        // produced. Not a round trip — this is the id the host already fed this step.
        if gpu_embed || hash_ids {
            be.upload(dec_ids_buf.as_ref(), bytemuck::cast_slice(&[tok as i32]))
                .map_err(|e| anyhow!("{e}"))?;
        }
        if !gpu_embed {
            // Host embed (gemma scales by √n_embd; qwen3/llama identity). At the identity scale the
            // table slice is already the row to upload — hand it straight to the backend rather
            // than allocating a throwaway `Vec<f32>` per token to copy it.
            let row = &token_embd.get()?[tok * ne..tok * ne + ne];
            if embed_scale == 1.0 {
                be.upload(hidden_buf, bytemuck::cast_slice(row))
                    .map_err(|e| anyhow!("{e}"))?;
            } else {
                let emb: Vec<f32> = row.iter().map(|&x| x * embed_scale).collect();
                be.upload(hidden_buf, bytemuck::cast_slice(&emb))
                    .map_err(|e| anyhow!("{e}"))?;
            }
        }
        be.upload(pos_buf, bytemuck::cast_slice(&[pos as i32]))
            .map_err(|e| anyhow!("{e}"))?;

        // gemma4 E2B host ipl path: this token's per-layer TOKEN embedding row (gather+dequant
        // only). `ipl_buf` is None under `gpu_ple` — the graph gathers on-device.
        if let (Some(ple), Some(ipl_buf)) = (ple, &ipl_buf) {
            let ipl = e2b_ipl_rows(g, ple, &[tok as u32])?;
            be.upload(ipl_buf.as_ref(), bytemuck::cast_slice(&ipl))
                .map_err(|e| anyhow!("{e}"))?;
        }

        // Only sample once we're past the prompt (decode position = last prompt token onward).
        let is_decode = pos + 1 >= prompt.len();
        // GPU stochastic sampling: draw this step's uniform from the SAME xorshift stream the
        // host sampler would consume, into both slots a sampler may read (`seed_step_uniform`).
        // Only frontier rows sample, matching the host path's rng consumption exactly.
        if gpu_sample && is_decode && pos + 1 == cur.len() {
            seed_step_uniform(
                &mut u_ring_host,
                pos,
                crate::sampling::next_uniform(&mut rng),
            );
            be.upload(u_buf.as_ref(), bytemuck::cast_slice(&u_ring_host))
                .map_err(|e| anyhow!("{e}"))?;
        }
        // Sample only at the FRONTIER (this position's token is the newest one fed). A constrained
        // step can emit several deterministically-forced tokens at once — they're queued onto
        // `cur` and the following iterations just feed them (no sampling) until the frontier.
        let at_frontier = pos + 1 == cur.len();
        // MTP h-tap (issue #33): only the frontier row is ever sampled/downloaded as
        // logits — same row `h_out` (when requested) captures. `dyn_replay` already excludes
        // `h_out.is_some()` (see its doc), so this is always the rebuild (`else`) branch below.
        let want_h = h_out.is_some() && is_decode && at_frontier;
        let h_tap_buf = if want_h {
            Some(
                be.alloc(ne * 4, BufferUsage::Readback)
                    .map_err(|e| anyhow!("{e}"))?,
            )
        } else {
            None
        };
        if let (Some(bufs), Some(tap)) = (&dec_route, route.as_deref()) {
            bufs.upload(be, tap, pos)?;
        }
        let t_setup = std::time::Instant::now();
        let (setup_el, exec_el);
        *written_end = (*written_end).max(pos + 1);
        let step_copied_logits = if let Some((plan, b)) = ro.as_ref() {
            // Record-once path: reuse the single compiled plan + bindings (no per-token rebuild).
            setup_el = t_setup.elapsed();
            let t_exec = std::time::Instant::now();
            be.execute(plan.as_ref(), b).map_err(|e| anyhow!("{e}"))?;
            exec_el = t_exec.elapsed();
            ro_copy_logits_to_host
        } else {
            let copy_logits_to_host = host_logits.host_copy_target().is_some()
                && is_decode
                && at_frontier
                && !(gpu_argmax || gpu_sample);
            let (g, h) = build(
                1,
                pos,
                1,
                false,
                None,
                false,
                want_h,
                gpu_argmax,
                gpu_sample,
                copy_logits_to_host,
                gpu_embed,
                false, // mtp_verify: ordinary per-token decode, not MTP verify
                None,  // span: the whole model in one graph
            );
            let plan = be.compile(&g).map_err(|e| anyhow!("{e}"))?;
            let step_bufs = upload_step_i32(be, &h)?;
            let mut b = Bindings::new();
            bind_step_input(&mut b, &h, gpu_embed, dec_ids_buf.as_ref(), hidden_buf);
            b.bind(h.positions, pos_buf);
            if let (Some(pid), Some(ib)) = (h.pl_tok_in, &ipl_buf) {
                b.bind(pid, ib.as_ref());
            }
            if let Some(bufs) = &dec_route {
                bufs.bind(&mut b, &h.route);
            }
            bind_layer_io(
                &mut b,
                &h,
                c.n_layer,
                rf_buf,
                yff_buf,
                kbufs,
                vbufs,
                cbufs,
                &step_bufs[..],
                wbufs,
            );
            b.bind(
                h.logits.expect("decode build has logits"),
                host_logits.target(),
            );
            if let Some(lh) = h.logits_host {
                b.bind(
                    lh,
                    host_logits
                        .host_copy_target()
                        .expect("logits_host implies staged HostLogits"),
                );
            }
            if let Some(tid) = h.tok_id {
                b.bind(tid, id_out);
            }
            if let Some(uin) = h.u_in {
                b.bind(uin, u_buf.as_ref());
            }
            if let (Some(ho), Some(hb)) = (h.h_out, &h_tap_buf) {
                b.bind(ho, hb.as_ref());
            }
            setup_el = t_setup.elapsed();
            let t_exec = std::time::Instant::now();
            be.execute(plan.as_ref(), &b).map_err(|e| anyhow!("{e}"))?;
            exec_el = t_exec.elapsed();
            copy_logits_to_host
        };
        // This step wrote `cur[pos]`'s KV row (a prompt token, a fed generated token, or a fed
        // grammar-forced token — all kept). The final sampled token and any forced tokens queued
        // past the frontier are pushed AFTER this and never re-enter the loop, so they stay
        // excluded from `last_written` — the fix for the `max_new==0` frontier and the
        // constrained-break unfed-forced-token cache-corruption cases.
        last_written = Some(pos);
        if let (Some(bufs), Some(tap)) = (&dec_route, route.as_deref_mut()) {
            bufs.download(be, tap, pos)?;
        }
        if prof_dec && pos + 1 >= prompt.len() {
            dec_setup += setup_el;
            dec_exec += exec_el;
        }

        if is_decode && at_frontier {
            // GPU-sampled paths (argmax or stochastic): skip the [vocab] logits download
            // entirely — the sampled id is read below (4 bytes). The one-time `logits_out` hook
            // still wants the full row.
            if !(gpu_argmax || gpu_sample) || logits_out.is_some() {
                if step_copied_logits {
                    host_logits.read_copied(be, &mut logits)?;
                } else {
                    host_logits.read(be, &mut logits)?;
                }
            }
            // Phase-1 DiffusionGemma validation hook (see the param doc): this is the FIRST
            // is_decode row — the causal prefill's last-token logits — captured before sampling
            // touches `logits` (grammar-constrained steps overwrite it in place below).
            if let Some(out) = logits_out.take() {
                *out = logits.clone();
            }
            // MTP h-tap (see `want_h` above): same row, one op earlier than `logits`.
            if let (Some(out), Some(hb)) = (h_out.take(), &h_tap_buf) {
                let mut hrow = vec![0f32; ne];
                be.download(hb.as_ref(), bytemuck::cast_slice_mut(&mut hrow))
                    .map_err(|e| anyhow!("{e}"))?;
                *out = hrow;
            }
            if let Some(cst) = constraint.as_deref_mut() {
                // Grammar-forced span (serve's tool_choice "required"/named): the shared
                // llguidance step, which also applies and records the request's penalties.
                // Empty step ⇒ the constrained span ended.
                let crate::grammar::ConstrainedStep {
                    tokens: step,
                    forced,
                    end: done,
                } = crate::grammar::constrained_step(
                    cst,
                    &mut logits,
                    &c.eos_ids,
                    sampler,
                    &mut rng,
                    max_new.saturating_sub(out.len()),
                    penalties.as_mut(),
                )
                .map_err(|e| anyhow!("{e}"))?;
                decode_t += step_t0.elapsed();
                if step.is_empty() {
                    (natural_stop, grammar_stuck) = empty_step_outcome(done);
                    break;
                }
                for &t in &step {
                    out.push(t);
                    if let (Some(top_n), Some(req)) = (logprobs, req) {
                        let lp = if forced {
                            crate::sampling::forced_token_logprob(t, top_n)
                        } else {
                            crate::sampling::token_logprob(&logits, t, top_n)
                        };
                        req.push_logprob(lp);
                    }
                    on_token(t);
                    cur.push(t);
                    decode_n += 1;
                }
                if done == crate::grammar::StepEnd::Complete {
                    natural_stop = true;
                    break;
                }
                if out.len() >= max_new || crate::sampling::abort_requested(req) {
                    break;
                }
            } else {
                let next = if gpu_argmax || gpu_sample {
                    // Device-side sampling (Op::Argmax / Op::Sample): read back the 4-byte id.
                    let mut idb = [0u8; 4];
                    be.download(id_out, &mut idb).map_err(|e| anyhow!("{e}"))?;
                    u32::from_le_bytes(idb)
                } else {
                    // Serve-only: logit_bias and repetition penalties patch the row in place (no-op
                    // allocation-wise — `penalties` is `None` on every other path, so this is one
                    // branch per token).
                    if let Some(p) = penalties.as_ref() {
                        p.apply(&mut logits);
                    }
                    crate::sampling::sample_logits(&logits, sampler, &mut rng)
                };
                if let Some(p) = penalties.as_mut() {
                    p.observe(next);
                }
                // A fed decode's length is the feed's, not the model's: its sampled ids are only
                // read, never fed, so an EOS among them ends nothing.
                let is_eos = !ignore_eos
                    && decode_feed.is_none()
                    && (c.eos_ids.contains(&next) || next == c.eos);
                out.push(next);
                decode_t += step_t0.elapsed();
                decode_n += 1;
                if !is_eos {
                    if let (Some(top_n), Some(req)) = (logprobs, req) {
                        req.push_logprob(crate::sampling::token_logprob(&logits, next, top_n));
                    }
                    on_token(next); // stream the token (EOS is not emitted)
                }
                // `on_token` -> the server's stop-sequence matcher may have latched an abort (a stop
                // string completed inside this token's text). One relaxed atomic load per token,
                // and not even that when `req` is None.
                if is_eos {
                    natural_stop = true;
                    break;
                }
                if out.len() >= max_new || crate::sampling::abort_requested(req) {
                    break;
                }
                cur.push(match decode_feed {
                    // In range: `check_decode_feed` refused a feed shorter than `max_new - 1`,
                    // and this step is not the decode's last.
                    Some(feed) => feed[out.len() - 1],
                    None => next,
                });
            }
        } else if is_decode {
            // feeding a queued forced token — its KV write is the whole point of this step
            decode_t += step_t0.elapsed();
        } else {
            prompt_t += step_t0.elapsed();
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
    if let (Some(_), Some(last)) = (ro.as_ref(), last_written) {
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
            prompt_t.as_secs_f64(),
            ts(prompt_t, prompt.len()),
            decode_n,
            decode_t.as_secs_f64(),
            ts(decode_t, decode_n),
        );
    }
    if prof_dec && decode_n > 0 {
        tracing::info!(
            "[dec prof] {} decode tok | setup(build+compile+bind) {:.3}ms/tok | exec(record+submit+gpu) {:.3}ms/tok",
            decode_n,
            dec_setup.as_secs_f64() * 1e3 / decode_n as f64,
            dec_exec.as_secs_f64() * 1e3 / decode_n as f64,
        );
    }
    // Record what the KV cache now holds for the next turn's prefix diff, straight from the
    // per-step `last_written` bookkeeping (`resident_after_gen`): exactly the tokens whose KV rows
    // were actually written by a kept token. This excludes the final sampled token (pushed to
    // `out` but never fed back), the `max_new == 0` un-fed frontier (the loop breaks before
    // feeding it — recording it corrupted the next "session cache warming" turn), and any
    // grammar-forced tokens queued past the frontier that a break left un-fed. On every run where
    // the old `prompt ++ out[..out.len()-1]` was already correct this is byte-identical to it.
    *cached = resident_after_gen(&cur, last_written);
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
                if crate::seam::layer_major_prefill(ec, &caps, be.dense_paged(), !e2b) {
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
    // Plan 14 Q's safe point: every forward of this call has drained (the replay tape was dropped
    // under a gate above), so a paged MoE expert layer may be promoted into VRAM before the next
    // call. The policy itself decides — room freed since load, confirmed by a second reading,
    // never during a forward — and takes the request's step gate around the promotion.
    crate::seam::promote_moe_expert_layer(be, moe_promotion, req);
    let stats = GenStats {
        // The tokens actually PREFILLED this call (the un-cached suffix) — the TTFT-honest count.
        n_prompt: prompt.len() - start,
        prompt_secs: prompt_t.as_secs_f64(),
        n_gen: decode_n,
        decode_secs: decode_t.as_secs_f64(),
        n_cached: start,
        // Only the callers that lower `max_new` to the context left know it was lowered.
        ctx_full: false,
        natural_stop,
        grammar_stuck,
        n_chained: chained_n,
        decode_chain_allowed: chain_allowed,
    };
    Ok((out, stats))
}
