//! The ordinary prefill and decode of one call: the batched prefill, the record-once decode plan,
//! the chained and per-token decode loop, and what the slot records afterwards.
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
    if let Some(peak) = be.activation_peak() {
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

/// What the batched prefill of one call reads of `drive`'s state, and what it writes:
/// the slot's high-water mark, the prompt's time and the two harness taps.
struct PrefillCtx<'a, 'r> {
    be: &'a dyn Backend,
    c: &'a Config,
    ec: &'a EngineConfig,
    caps: &'a Capabilities,
    g: &'a Gguf,
    token_embd: TokenEmbd<'a>,
    ple: Option<&'a PerLayerEmbd>,
    prompt: &'a [u32],
    start: usize,
    req: Option<&'a crate::sampling::RequestCtx>,
    prefill_logits: Option<&'a mut PrefillTap>,
    route: Option<&'a mut crate::seam::routing::RouteTap<'r>>,
    moe_batched_ok: bool,
    gpu_embed: bool,
    gpu_ple: bool,
    hash_ids: bool,
    e2b: bool,
    ne: usize,
    embed_scale: f32,
    kv_ring: bool,
    ring_ubatch: usize,
    kbufs: &'a [Box<dyn Buffer>],
    vbufs: &'a [Box<dyn Buffer>],
    cbufs: &'a [Vec<Box<dyn Buffer>>],
    wbufs: &'a [Box<dyn Buffer>],
    rf_buf: &'a Option<(Box<dyn Buffer>, usize)>,
    yff_buf: &'a Option<(Box<dyn Buffer>, usize)>,
    written_end: &'a mut usize,
    prompt_t: &'a mut std::time::Duration,
    build: &'a BuildGraph<'a>,
}

/// Prefill the un-cached suffix, all but its last token, in chunks, and return the position the
/// per-token loop starts at: `start` itself where this call takes no batched prefill.
fn batched_prefill(cx: PrefillCtx<'_, '_>) -> AResult<usize> {
    let PrefillCtx {
        be,
        c,
        ec,
        caps,
        g,
        token_embd,
        ple,
        prompt,
        start,
        req,
        mut prefill_logits,
        mut route,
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
        written_end,
        prompt_t,
        build,
    } = cx;
    // ── batched prefill (dense + adapter-covered MoE; non-E2B models only) ────────────────────
    // Process all-but-the-last prompt tokens in a single graph execution: each Op::Linear runs
    // m=(N-1) activations against every weight row in parallel (O(out_f) rayon tasks, N-1 dots
    // each), reading each weight row ONCE and reusing it across all tokens. This fills the KV
    // cache for positions 0..N-2. The last prompt token is left for the normal decode loop so
    // that the "decode" stats (tok/s) remain meaningful and the first generated token is sampled
    // in the canonical way.
    //
    // Guard: E2B/gemma4 requires a per-(token,layer) host-side input vector that is computed in
    // the per-step loop, so it falls through to the original token-by-token loop below unchanged.
    // Batched MoE prefill needs the adapter's GPU-routed expert path: gate/up AND down each
    // independently in `infr_core::tensor::MOE_MMQ_DTYPES` (split gate/up, what
    // qwen3moe/qwen35moe/llama4 ship, or fused gate_up, diffusion-gemma's/gemma-4-MoE's
    // `ffn_gate_up_exps`) — Q5_0 is what the shipped diffusiongemma-26B-A4B-it-GGUF's down banks
    // use; Q5_1 is what the shipped gemma-4-26B-A4B-it-GGUF's down banks use (29/30 layers);
    // unsloth-dynamic Qwen3.6-MoE (UD) quants mix Q5_K/Q6_K/IQ4_XS into gate/up/down banks across
    // layers; Q2_K/Q3_K is Llama-4-Scout's shipped gate/up (Q2_K) and down (Q3_K); IQ2_S/IQ3_S is
    // the UD-IQ3_S file's expert pair (grid-codebook mmq via shared-LUT staging). The remaining
    // codebook quants (IQ1_*/IQ2_XXS/IQ2_XS/IQ3_XXS/TQ*) have no dp4a-mmq kernel (no shipped MoE
    // GGUF uses them for expert banks — see MOE_MMQ_DTYPES's EXCLUSIONS) and keep the per-token
    // loop.
    // `MOE_MMQ_DTYPES` is the SINGLE SOURCE OF TRUTH this closure and the Vulkan adapter's batched
    // `Op::MoeFfn` gate (its `mmq_ok`) both derive from — a mismatch either silently falls back to
    // per-token prefill or compiles a graph the adapter rejects; `moe_mmq_drift_test` (in
    // infr-vulkan, since only that crate links both dtype sets at test time) guards it. NOTE:
    // accepting Q2_K/Q3_K here also flips paged models (Scout: 37GB Q2_K/Q3_K experts on a 24GB
    // card) onto the batched-chunk `Op::MoeFfn` construction — the Vulkan adapter's paged-buffer
    // interception (`execute_static`, ahead of `lower_op`'s batched/small-m split) routes every
    // paged MoeFfn through `execute_paged_moe`, whose own batched arm runs the same
    // bucket-scatter → dp4a mmq expert-GEMM pipeline against the pager arena
    // (`matmul_mmq_experts_paged`): one residency readback per layer per ubatch chunk instead of
    // one per token, with the mmq GEMM's cross-token expert-bank reuse. (Routing the batched
    // chunk through the paged id-GEMV instead was measured SLOWER than per-token — 14.7 vs
    // 27.6 t/s pp512 — the giant uncoalesced multi-row GEMV loses more to cache-hostile weight
    // re-reads than it saves in readbacks.)
    // `moe_batched_ok` (this `MOE_MMQ_DTYPES` eligibility scan) is a session-stable derivation —
    // computed once in `session_stable` and read here off `stable`.
    // DeepSeek V4 takes its own gate (`dsv4_emit::batched_prefill_ok`).
    let batched_prefill_ok = if c.deepseek4 {
        crate::seam::dsv4_emit::batched_prefill_ok(be.name())
    } else {
        c.moe.is_none() || moe_batched_ok
    };
    let decode_start = if prompt.len() - start > 2 && batched_prefill_ok {
        be.op_phase(infr_core::precision::Phase::Prefill);
        // Batch-prefill the un-cached suffix, all but the last prompt token (positions
        // start..plen-1; rows 0..start are reused from the session cache) — in UBATCH CHUNKS.
        // One giant graph would scale the internal activation/attention scratch with the whole
        // prompt (an 8B p8000 prefill built a multi-second single submission whose tail work
        // tripped the amdgpu ring watchdog → device lost) and bakes a multi-second unpreemptible
        // submit; fixed-size chunks bound both.
        // Shared reader (`crate::seam::ubatch_rows`): the SWA ring sizing must cover exactly
        // this chunk height — see `kv_rows_at`' correctness bound.
        // Prefill vs in-flight decodes (`infr serve --parallel N`): the chunk is the unit of GPU
        // ownership, so a chunk is exactly how long a newly-admitted request's prefill can stall
        // everyone else's decode. The default ubatch (INFR_UBATCH, 1024 rows) is ~100ms+ of
        // unpreemptible GPU on a 14B — enough to visibly hitch 3 other streams. Under a gate we
        // therefore cap the chunk (INFR_UBATCH_PARALLEL, default 256 rows), yield the baton between
        // chunks, and let the round-robin interleave prefill chunks with the other sequences' decode
        // steps. This is llama.cpp's "chunked prefill interleaved with decode" without the shared
        // batch: same starvation bound, no batching win. A sole request (`req` None, or `-np 1`)
        // keeps the full 1024-row chunk — prefill throughput is UNCHANGED there.
        let ubatch: usize = if req.is_some_and(crate::sampling::RequestCtx::shares_gpu) {
            crate::seam::ubatch_rows(ec).min(crate::seam::ubatch_rows_parallel(ec))
        } else {
            crate::seam::ubatch_rows(ec)
        };
        // A sliding-window layer's ring holds `window + ring_ubatch` rows (`kv_rows_at`), so a
        // chunk taller than the height the session was sized with would overwrite rows its own
        // earlier rows still attend. `ubatch_rows` answers for the placement scope current NOW,
        // which need not be the one the slot was made in.
        let ubatch = if kv_ring && (0..c.n_layer).any(|l| c.is_swa_layer(l)) {
            ubatch.min(ring_ubatch)
        } else {
            ubatch
        };
        let pf_end = prompt.len() - 1;
        // ── prefill work list: (layer span, chunk), in EXECUTION order ───────────────────────
        // Chunk-major is one whole-model span per chunk, so every chunk drags the entire weight
        // set past the pager again — free when the weights are resident, and the whole prefill
        // bill when they stream. Layer-major inverts the nesting: every chunk passes through
        // layer L before any chunk reaches L+1, so the model is swept ONCE per prompt at the same
        // chunk-sized dispatches (a taller chunk reaches the same I/O and bakes a submit long
        // enough to trip the GPU watchdog — see the chunk comment above). See
        // `crate::seam::layer_major_prefill` for the gate and the measurement behind it, and
        // `crate::seam::layer_major_this_prompt` for why one chunk, or a cache that holds every
        // block, keeps chunk-major.
        //
        // Correctness is the same causal argument either way: a chunk's attention reads its own
        // layer's KV rows for positions below its own, and chunks run in ASCENDING order inside
        // each layer, so every earlier position is already written when a chunk reaches it. The
        // SWA ring is untouched by the reorder — its bound is per layer and per dispatch
        // ("window + one chunk", see `kv_rows_at`), and each layer's ring still sees exactly the same
        // ascending sequence of writes it saw chunk-major.
        let chunks: Vec<(usize, usize)> = {
            let mut v = Vec::new();
            let mut cs = start;
            while cs < pf_end {
                // DeepSeek V4 shortens its chunks as the context grows, to bound the CSA layers'
                // `rows × blocks` buffers (`dsv4_emit::prefill_chunk_rows`).
                let rows = if c.deepseek4 {
                    crate::seam::dsv4_emit::prefill_chunk_rows(c, cs, ubatch)
                } else {
                    ubatch
                };
                let ce = (cs + rows).min(pf_end);
                v.push((cs, ce));
                cs = ce;
            }
            v
        };
        // The weights stream either through a device pager (`dense_paged`) or, on the CPU, through
        // a host arena that cannot hold them (`host_streams`, asked about this model's own
        // weights). Layer-major over the host arena is DeepSeek V4's alone, for a sole request,
        // at the chunk heights where it was measured to pay (`crate::seam::host_layer_major`).
        let first_rows = chunks.first().map_or(0, |&(s, e)| e - s);
        let shared = req.is_some_and(crate::sampling::RequestCtx::shares_gpu);
        let host_stream = crate::seam::host_layer_major(c, first_rows, shared)
            && be.host_streams(&mut wbufs.iter().map(|b| b.as_ref()));
        let layer_major = crate::seam::layer_major_this_prompt(
            ec,
            crate::seam::layer_major_prefill(ec, caps, be.dense_paged() || host_stream, !e2b),
            chunks.len(),
            // A streaming host arena cannot hold every block by `host_streams`' own definition.
            !host_stream && be.dense_holds_every_block(),
        );
        let spans: Vec<std::ops::Range<usize>> = if layer_major {
            (0..c.n_layer).map(|l| l..l + 1).collect()
        } else {
            std::iter::once(0..c.n_layer).collect()
        };
        // Layer-major holds every chunk's residual stream between layers, so a prompt longer than
        // the rows `crate::seam::layer_major_segment_rows` allows runs as consecutive SEGMENTS of
        // whole chunks, each layer-major in itself: each segment sweeps the weights once.
        // Chunk-major is one segment, whose order is the plain chunk order.
        let segments: Vec<std::ops::Range<usize>> = if layer_major {
            crate::seam::layer_major_segments(&chunks, crate::seam::layer_major_segment_rows(ec, c))
        } else {
            std::iter::once(0..chunks.len()).collect()
        };
        // A chunk's uploaded inputs and its residual stream, materialized on first use and
        // dropped after the chunk's LAST span. Chunk-major (one span) therefore holds exactly one
        // chunk's buffers at a time, as it always did; layer-major holds every chunk's of the
        // segment, which is the activation cost `crate::seam::layer_major_act_bytes` prices.
        struct PfChunk {
            m: usize,
            /// Token ids (gpu_embed) or the host-embedded f32 rows.
            input: Box<dyn Buffer>,
            /// The token ids when `input` holds the f32 rows and the graph still reads ids: a
            /// DeepSeek V4 hash-routed layer selects its experts by token id (`hash_ids`).
            ids: Option<Box<dyn Buffer>>,
            /// The residual stream, when `input` holds ids and cannot serve as one.
            resid: Option<Box<dyn Buffer>>,
            pos: Box<dyn Buffer>,
            /// gemma4-E2B per-layer token rows.
            ipl: Option<Box<dyn Buffer>>,
            /// DeepSeek V4 split into layer spans: the `[m, hc_mult * n_embd]` widened residual
            /// stream the spans hand each other (`DecodeHandles::hc_resid`).
            wide: Option<Box<dyn Buffer>>,
        }
        let mut live: Vec<Option<PfChunk>> = (0..chunks.len()).map(|_| None).collect();
        for seg in &segments {
            for (si, span) in spans.iter().enumerate() {
                for ci in seg.clone() {
                    let (cstart, cend) = chunks[ci];
                    // Shutdown (SIGINT/SIGTERM) or a per-request abort: do not START another chunk.
                    // The chunk that was already in flight is not cut off — the backend drains it and
                    // returns `Error::Aborted` from `be.execute` below, which lands here as the same
                    // bail. Nothing useful was produced (a half-filled KV cache is not a generation),
                    // so this is an error and not a partial success; the CLI turns the latched signal
                    // into the conventional 130/143 exit status regardless of what this call returns.
                    if crate::sampling::abort_requested(req) {
                        if infr_core::shutdown::shutdown_requested() {
                            anyhow::bail!("aborted: shutdown requested");
                        }
                        anyhow::bail!("aborted: request cancelled during prompt prefill");
                    }
                    // One dispatch = one turn on the GPU. Dropped at the end of the iteration, handing
                    // the baton to whichever sequence has been waiting longest.
                    let _gp = req.and_then(|r| r.gate_pass());
                    let pf_m = cend - cstart;
                    if live[ci].is_none() {
                        // GPU embed gather: upload the chunk's token IDS (4*pf_m bytes) — the graph's
                        // Op::EmbedGather dequantizes the rows on-device. Host-embed fallback keeps
                        // the old f32 rows upload (4*n_embd*pf_m bytes).
                        let upload_ids = || -> AResult<Box<dyn Buffer>> {
                            let ids: Vec<i32> =
                                prompt[cstart..cend].iter().map(|&t| t as i32).collect();
                            let b = be
                                .alloc(pf_m * 4, BufferUsage::Staging)
                                .map_err(|e| anyhow!("{e}"))?;
                            be.upload(b.as_ref(), bytemuck::cast_slice(&ids))
                                .map_err(|e| anyhow!("{e}"))?;
                            Ok(b)
                        };
                        let ids = if hash_ids && !gpu_embed {
                            Some(upload_ids()?)
                        } else {
                            None
                        };
                        let input = if gpu_embed {
                            upload_ids()?
                        } else {
                            let mut pf_hidden: Vec<f32> = Vec::with_capacity(pf_m * ne);
                            let token_embd = token_embd.get()?; // host embed gather → materialize
                            for &tok in &prompt[cstart..cend] {
                                let base = tok as usize * ne;
                                pf_hidden.extend(
                                    token_embd[base..base + ne].iter().map(|&x| x * embed_scale),
                                );
                            }
                            let b = be
                                .alloc(pf_m * ne * 4, BufferUsage::Staging)
                                .map_err(|e| anyhow!("{e}"))?;
                            be.upload(b.as_ref(), bytemuck::cast_slice(&pf_hidden))
                                .map_err(|e| anyhow!("{e}"))?;
                            b
                        };
                        // The residual stream. A layer-span build carries `hidden` in a CALLER-owned
                        // buffer rather than graph scratch, so the chunk owns one: on the host-embed
                        // path the uploaded rows already ARE the layer stack's input and `input`
                        // serves, while the gpu_embed path uploads ids there and the in-graph gather
                        // needs somewhere to write. Sized EXACTLY like the `[batch, n_embd]` handle it
                        // binds — the interpreters' write-back is a length-checked `copy_from_slice`
                        // against the declared numel, and the host-embed path has always bound this
                        // shape, so nothing writes past it.
                        let resid = if gpu_embed {
                            Some(
                                be.alloc(pf_m * ne * 4, BufferUsage::Activations)
                                    .map_err(|e| anyhow!("{e}"))?,
                            )
                        } else {
                            None
                        };
                        // Absolute positions [cstart, ..., cend-1].
                        let pf_positions: Vec<i32> = (cstart as i32..cend as i32).collect();
                        let pos = be
                            .alloc(pf_m * 4, BufferUsage::Staging)
                            .map_err(|e| anyhow!("{e}"))?;
                        be.upload(pos.as_ref(), bytemuck::cast_slice(&pf_positions))
                            .map_err(|e| anyhow!("{e}"))?;
                        // gemma4 E2B: the chunk's per-layer TOKEN embedding rows (gather+dequant only
                        // — the model_proj GEMV/RMSNorm/combine run as GPU graph ops in the `build`
                        // prologue).
                        let ipl = if let (Some(ple), false) = (ple, gpu_ple) {
                            let rows = e2b_ipl_rows(g, ple, &prompt[cstart..cend])?;
                            let b = be
                                .alloc(rows.len() * 4, BufferUsage::Staging)
                                .map_err(|e| anyhow!("{e}"))?;
                            be.upload(b.as_ref(), bytemuck::cast_slice(&rows))
                                .map_err(|e| anyhow!("{e}"))?;
                            Some(b)
                        } else {
                            None
                        };
                        // Every span of a split V4 stack reads and advances it; the first fills it.
                        let wide = if c.deepseek4 && layer_major {
                            Some(
                                be.alloc(pf_m * c.hc_mult * ne * 4, BufferUsage::Activations)
                                    .map_err(|e| anyhow!("{e}"))?,
                            )
                        } else {
                            None
                        };
                        live[ci] = Some(PfChunk {
                            m: pf_m,
                            input,
                            ids,
                            resid,
                            pos,
                            ipl,
                            wide,
                        });
                    }
                    let ch = live[ci]
                        .as_ref()
                        .expect("the chunk's buffers were just materialized");
                    let pf_t0 = std::time::Instant::now();
                    // HEADLESS build (`logits_rows == 0`, task #27): nothing ever consumes a prefill
                    // chunk's logits — the decode loop below feeds the LAST prompt token itself and
                    // samples from its own fresh logits — so the LM-head tail (whole-chunk
                    // output_norm, last-row Copy, vocab-wide Linear, Softcap) is skipped per chunk. On
                    // a 262k-vocab model that drops a vocab×n_embd GEMV + a [chunk, n_embd] RmsNorm
                    // per chunk.
                    // MTP h-tap gap (docs/models/mtp.md, "Not built"): the chunked BATCHED-PREFILL path
                    // never taps `h`. The MTP catch-up driver needs `h` for EVERY prefill row; wiring
                    // that requires this path to carry `logits_rows == pf_m` on demand. The MTP
                    // loop primes through one batched VERIFY instead, which does tap `h`.
                    // The teacher-forced harness's head (see `prefill_logits`), on the span that
                    // ends the stack: a partial span has no finished residual to run it on.
                    let head_rows = match &prefill_logits {
                        Some(tap) if span.end == c.n_layer => tap.rows.head_rows(cstart, ch.m),
                        _ => 0,
                    };
                    if let Some(tap) = prefill_logits
                        .as_deref_mut()
                        .filter(|_| span.end == c.n_layer)
                    {
                        tap.chunk_starts.push(cstart);
                    }
                    let (mut pf_g, pf_h) = build(
                        ch.m,
                        cstart,
                        head_rows,
                        false,
                        None,
                        false,
                        false,
                        false,
                        false,
                        false, // copy_logits_to_host: prefill tap uses HostLogits::direct
                        // The token-id input + in-graph gather belong to the span that STARTS the
                        // stack; a later span reads the residual stream that one left behind.
                        gpu_embed && span.start == 0,
                        false, // mtp_verify: ordinary chunked prefill, not MTP verify
                        Some(span.clone()),
                    );
                    // Layer-major: the next chunk of this segment reads this span's weights again, and
                    // after the segment's last chunk nothing in this prefill does. A weight cache keeps
                    // them for the one and lets them go first after the other (`WeightReuse`).
                    pf_g.weight_reuse = match (layer_major, ci + 1 == seg.end) {
                        (false, _) => infr_core::graph::WeightReuse::Sweep,
                        (true, false) => infr_core::graph::WeightReuse::Again,
                        (true, true) => infr_core::graph::WeightReuse::Done,
                    };
                    let t_build = pf_t0.elapsed();
                    let pf_plan = be.compile(&pf_g).map_err(|e| anyhow!("{e}"))?;
                    let t_compile = pf_t0.elapsed();
                    let step_bufs = upload_step_i32(be, &pf_h)?;
                    let pf_route = match (route.as_deref(), &c.moe) {
                        (Some(tap), Some(mc)) if !pf_h.route.is_empty() => {
                            let layers = pf_h.route.iter().map(|r| r.layer).collect();
                            let bufs = RouteBufs::alloc(be, layers, ch.m, mc, tap)?;
                            bufs.upload(be, tap, cstart)?;
                            Some(bufs)
                        }
                        _ => None,
                    };
                    let mut pf_b = Bindings::new();
                    if let Some(bufs) = &pf_route {
                        bufs.bind(&mut pf_b, &pf_h.route);
                    }
                    if let Some(ids) = pf_h.tok_ids {
                        pf_b.bind(ids, ch.ids.as_deref().unwrap_or(ch.input.as_ref()));
                    }
                    pf_b.bind(
                        pf_h.hidden,
                        ch.resid.as_deref().unwrap_or(ch.input.as_ref()),
                    );
                    pf_b.bind(pf_h.positions, ch.pos.as_ref());
                    if let (Some(pid), Some(ib)) = (pf_h.pl_tok_in, &ch.ipl) {
                        pf_b.bind(pid, ib.as_ref());
                    }
                    if let Some(hr) = pf_h.hc_resid {
                        let wide = ch
                            .wide
                            .as_deref()
                            .expect("a split V4 stack's chunk owns its wide residual");
                        pf_b.bind(hr, wide);
                    }
                    // gemma4's proportional-RoPE divisors + the K/V caches + the weights
                    // (`bind_layer_io`): without the `rope_freqs` bind the batched graph has a live
                    // unbound Input and panics.
                    bind_layer_io(
                        &mut pf_b,
                        &pf_h,
                        c.n_layer,
                        rf_buf,
                        yff_buf,
                        kbufs,
                        vbufs,
                        cbufs,
                        &step_bufs[..],
                        wbufs,
                    );
                    debug_assert_eq!(
                        pf_h.logits.is_some(),
                        head_rows > 0,
                        "a prefill build has logits exactly when the harness asked for them"
                    );
                    // Written directly: a chunk's head rows times the vocabulary is unpriced and can
                    // be large. Bounded device-side staging is in the backlog.
                    let pf_logits = match pf_h.logits {
                        Some(lg) => Some((
                            lg,
                            crate::seam::logits::HostLogits::direct(be, head_rows * c.vocab * 4)?,
                        )),
                        None => None,
                    };
                    if let Some((lg, out)) = &pf_logits {
                        pf_b.bind(*lg, out.target());
                    }
                    *written_end = (*written_end).max(cstart + ch.m);
                    be.execute(pf_plan.as_ref(), &pf_b)
                        .map_err(|e| anyhow!("{e}"))?;
                    if let (Some(bufs), Some(tap)) = (&pf_route, route.as_deref_mut()) {
                        bufs.download(be, tap, cstart)?;
                    }
                    if let (Some(tap), Some((_, out))) = (prefill_logits.as_deref_mut(), &pf_logits)
                    {
                        let at = tap.logits.len();
                        tap.logits.resize(at + head_rows * c.vocab, 0.0);
                        out.read(be, &mut tap.logits[at..])?;
                        tap.positions
                            .extend(cstart + ch.m - head_rows..cstart + ch.m);
                    }
                    // INFR_PROF_STAGES: split the per-dispatch prefill wall time into host graph
                    // build, plan compile, and execute (record + submit + GPU) — where a small-batch
                    // chunk's fixed cost lives decides whether to attack recording or kernels. `l` is
                    // the layer span, the whole model unless this is a layer-major prefill.
                    if ec.prof.stages {
                        tracing::info!(
                            "[pf prof] m={} l={}..{} build={:.1}ms compile={:.1}ms execute={:.1}ms",
                            ch.m,
                            span.start,
                            span.end,
                            t_build.as_secs_f64() * 1e3,
                            (t_compile - t_build).as_secs_f64() * 1e3,
                            (pf_t0.elapsed() - t_compile).as_secs_f64() * 1e3,
                        );
                    }
                    *prompt_t += pf_t0.elapsed();
                    // Last span for this chunk: its uploads and its residual stream are dead.
                    if si + 1 == spans.len() {
                        live[ci] = None;
                    }
                }
            }
        }

        // KV rows are now filled through position plen-2; the last prompt token is handled by
        // the decode loop below (writes its KV, produces the logits the first sample uses).
        pf_end
    } else {
        start // fall through to per-token loop for MoE / E2B / short suffixes
    };
    Ok(decode_start)
}
