//! The DiffusionGemma canvas-denoise forward over the session's prefilled prompt KV.
use super::build::{BuildArgs, BuildCx, build_graph};
use super::{SessionBufs, bind_layer_io, upload_step_inputs, validate_token_ids};
use crate::seam::TokenEmbd;
use crate::seam::routing::{RouteBufs, RouteTap};
use crate::seam::sc::{
    DenoiseCache, DenoisePlan, DenoiseReq, EbBufs, EbReduced, ScLogits, ScSparseEmb,
    SelfCondWeights, build_sc_embt, build_sc_sparse_emb, diffusion_self_cond, ensure_eb_bufs,
};
use crate::{Config, EngineConfig, GenStats};
use anyhow::{Result as AResult, anyhow};
use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage};
use infr_core::precision::Phase;
use infr_gguf::Gguf;

/// What one denoise call reads of the call and the slot, and the slot state it writes: the
/// self-conditioning buffers and weights, the cached plan and the high-water mark.
pub(super) struct DenoiseCtx<'a, 'r, 't> {
    pub(super) be: &'a dyn Backend,
    pub(super) c: &'a Config,
    pub(super) ec: &'a EngineConfig,
    pub(super) g: &'a Gguf,
    pub(super) token_embd: TokenEmbd<'a>,
    pub(super) req: DenoiseReq<'r>,
    /// The routing tap: its positions are this call's canvas rows, from 0, so the selections of
    /// one tap assemble into a [`Routing`](crate::seam::Routing) that forces the same step of
    /// another run. A tap serves one call.
    pub(super) route: Option<&'a mut RouteTap<'t>>,
    pub(super) denoise_p: usize,
    pub(super) max_ctx: usize,
    pub(super) ne: usize,
    pub(super) bufs: SessionBufs<'a>,
    pub(super) written_end: &'a mut usize,
    pub(super) denoise_cache: &'a mut Option<DenoiseCache>,
    /// Compiled denoise graphs on this slot so far, for tests to observe that a prepared session
    /// builds none inside a timed run.
    #[cfg(test)]
    pub(super) denoise_plan_builds: &'a mut usize,
    pub(super) self_cond_w: &'a mut Option<std::sync::Arc<SelfCondWeights>>,
    pub(super) sc_embt: &'a mut Option<std::sync::Arc<dyn Buffer>>,
    pub(super) sc_sparse_emb: &'a mut Option<std::sync::Arc<ScSparseEmb>>,
    pub(super) sc_ping: &'a mut Option<[Box<dyn Buffer>; 2]>,
    pub(super) sc_ping_write: &'a mut usize,
    pub(super) sc_ping_valid: &'a mut bool,
    pub(super) sc_temp_inv_buf: &'a mut Option<Box<dyn Buffer>>,
    pub(super) eb_bufs: &'a mut Option<EbBufs>,
    pub(super) build: &'a BuildCx<'a>,
}

/// Run one canvas-denoise forward; it generates nothing (the result goes out through the request).
pub(super) fn denoise_forward(mut cx: DenoiseCtx<'_, '_, '_>) -> AResult<(Vec<u32>, GenStats)> {
    if !cx.c.diffusion_gemma {
        return Err(anyhow!(
            "canvas denoise forward: diffusion-gemma models only"
        ));
    }
    // Clear the ping-read validity flag before any validation or execution so a failed step (or
    // a non-SC step that later fails) never leaves stale logits marked valid for a subsequent
    // `ScLogits::Kept` call.
    let was_valid = std::mem::replace(cx.sc_ping_valid, false);
    // Per-step timing, gated on INFR_PROF_STAGES=1 (stderr, one line/step). On Vulkan and Metal
    // the SC math runs in the graph, so `sc` reports only the host prep and `exec` includes it.
    let time_diffusion = cx.ec.prof.stages;
    let canvas = cx.req.canvas_tokens;
    // Canvas ids index the embedding table (`tok * n_embd`) in `canvas_inputs` — range-check
    // once so an out-of-vocab id is a clean error, not an OOB slice panic.
    validate_token_ids(canvas, cx.c.vocab)?;
    let cc = canvas.len();
    let p = cx.denoise_p;
    if p + cc > cx.max_ctx {
        let max_ctx = cx.max_ctx;
        return Err(anyhow!(
            "denoise: prompt {p} + canvas {cc} exceeds the session KV capacity {max_ctx}"
        ));
    }
    if let Some(tap) = &cx.route {
        tap.check_canvas(cx.c, cc)?;
    }
    let _phase = DenoisePhase::enter(cx.be);
    let mode = sc_mode(cx.be, cx.req.sc_logits.is_on());
    let (plan_sc, use_ping, dyn_sc) = (mode.plan_sc(), mode.use_ping(), mode.dyn_sc());
    let sparse_sc = cx.ec.kernels.exp_sparse_sc;
    // A call with host draws reduces on the device inside the denoise graph itself, so the
    // plan shape includes the folded `Op::EbSample`; CPU callers pass `u: None`.
    let reducer = cx.req.u.is_some();
    prepare_sc_ping(&mut cx, mode, cc, was_valid)?;

    let t_sc0 = std::time::Instant::now();
    let CanvasInputs {
        token_embd,
        hidden: hidden_host,
    } = canvas_inputs(&mut cx, mode, sparse_sc)?;
    let sc_secs = t_sc0.elapsed().as_secs_f64();
    let dn_positions: Vec<i32> = (p as i32..(p + cc) as i32).collect();

    // Cache the compiled plans + their staging buffers across denoise() calls, keyed by
    // (cc, p, route) — see `DenoiseCache`'s doc; it holds one plan per in-graph SC shape. A hit
    // skips `build_graph`+`compile`+N `alloc`s entirely; a miss (first call, a block boundary, a
    // resized canvas, or that shape's first SC-on/off step) builds that shape once and every
    // later step of the shape replays it.
    let t_build0 = std::time::Instant::now();
    let route_ask = cx.build.route_ask;
    let same_shape = cx.denoise_cache.as_ref().is_some_and(|c| {
        (c.cc, c.p, c.route) == (cc, p, route_ask) && c.reducer == reducer && c.sparse == sparse_sc
    });
    if !same_shape {
        *cx.denoise_cache = Some(DenoiseCache {
            cc,
            p,
            route: route_ask,
            reducer,
            sparse: sparse_sc,
            plans: [None, None],
        });
    }
    let slot = if plan_sc { 1 } else { 0 };
    let built = match cx
        .denoise_cache
        .as_ref()
        .and_then(|c| c.plans[slot].as_ref())
    {
        Some(_) => None,
        None => Some(build_denoise_plan(&cx, mode, cc, reducer, sparse_sc)?),
    };
    if let Some(dp) = built {
        cx.denoise_cache
            .as_mut()
            .expect("just ensured present above")
            .plans[slot] = Some(dp);
        #[cfg(test)]
        {
            *cx.denoise_plan_builds += 1;
        }
    }
    let DenoiseCtx {
        be,
        c,
        req,
        route,
        ne,
        bufs,
        written_end,
        denoise_cache,
        sc_embt,
        sc_sparse_emb,
        sc_ping,
        sc_ping_write,
        sc_ping_valid,
        sc_temp_inv_buf,
        eb_bufs,
        ..
    } = cx;
    let build_secs = t_build0.elapsed().as_secs_f64();

    // Ensure the one-time SC soft-embedding weight (Vulkan & Metal + SC) — built ONCE per
    // session (shared across forked slots — see `SeamKv::sc_embt`) from the already-dequantized
    // `token_embd`, here on first use unless `prepare_denoise` already did. With the experimental
    // sparse SC knob on it builds the row-major gather table (`SeamKv::sc_sparse_emb`) instead.
    if plan_sc && sparse_sc && sc_sparse_emb.is_none() {
        *sc_sparse_emb = Some(build_sc_sparse_emb_logged(be, token_embd, ne, c.vocab)?);
    }
    if plan_sc && !sparse_sc && sc_embt.is_none() {
        *sc_embt = Some(build_sc_embt_logged(be, token_embd, ne, c.vocab)?);
    }

    let dcache = denoise_cache
        .as_ref()
        .and_then(|c| c.plans[slot].as_ref())
        .expect("just ensured present above");

    // Fold the reducer's draws upload and output binds into this step when the plan carries the
    // sampler op. Its buffers are the session's, allocated once for this canvas length.
    let eb = if reducer {
        let handles = dcache
            .dh
            .eb
            .as_ref()
            .expect("plan built with the folded reducer declares it");
        let stats = handles.max.is_some();
        ensure_eb_bufs(be, eb_bufs, cc, stats)?;
        let ebuf = eb_bufs.as_ref().expect("ensured present above");
        let u_host = req.u.expect("reducer only when u is supplied");
        if u_host.len() != cc {
            return Err(anyhow!(
                "denoise: u length {} != {cc} (canvas rows)",
                u_host.len()
            ));
        }
        let mut draws = Vec::with_capacity(cc + 1);
        draws.extend_from_slice(u_host);
        draws.push(req.sample_temp_inv);
        be.upload(ebuf.draws.as_ref(), bytemuck::cast_slice(&draws))
            .map_err(|e| anyhow!("{e}"))?;
        Some(handles)
    } else {
        None
    };

    // A fused self-conditioning softmax (`Op::SoftmaxLinear`, the plan's `sc_max`/`sc_z` inputs)
    // normalises with the `Op::EbSample` row max and Z of the step whose logits the ping read slot
    // holds: that step must have reduced its sampler at this step's self-conditioning temperature
    // (`denoise_block` passes step k-1's `temp_inv` as step k's divisor), and no later step can
    // have overwritten the ping slot without also replacing the statistics
    // (`EbBufs::stats_temp_inv` is cleared by any step that writes no statistics).
    if plan_sc && dcache.dh.sc_max.is_some() {
        if matches!(req.sc_logits, ScLogits::Supplied(_)) {
            return Err(anyhow!(
                "denoise: this session fuses the self-conditioning softmax into its sc_embT \
                 GEMM, which reads the previous step's sampler statistics; supplied logits carry \
                 no statistics, so pass the previous step's own kept logits instead"
            ));
        }
        match eb_bufs.as_ref().and_then(|b| b.stats_temp_inv) {
            Some(t) if t == req.temp_inv => {}
            Some(t) => {
                return Err(anyhow!(
                    "denoise: the self-conditioning softmax needs the previous step's sampler \
                     statistics at temperature {}, but that step wrote them at {t}; call step k \
                     with temp_inv equal to step k-1's sample_temp_inv",
                    req.temp_inv
                ));
            }
            None => {
                return Err(anyhow!(
                    "denoise: the self-conditioning softmax needs the previous step's sampler \
                     statistics at temperature {}, and the step whose logits are kept wrote none \
                     (it did not reduce its sampler, or its logits were seeded)",
                    req.temp_inv
                ));
            }
        }
    }

    be.upload(
        dcache.hidden_buf.as_ref(),
        bytemuck::cast_slice(&hidden_host),
    )
    .map_err(|e| anyhow!("{e}"))?;
    be.upload(dcache.pos_buf.as_ref(), bytemuck::cast_slice(&dn_positions))
        .map_err(|e| anyhow!("{e}"))?;
    let step_bufs = upload_step_inputs(be, &dcache.dh)?;
    let mut db = Bindings::new();
    db.bind(dcache.dh.hidden, dcache.hidden_buf.as_ref());
    db.bind(dcache.dh.positions, dcache.pos_buf.as_ref());
    bind_layer_io(&mut db, &dcache.dh, 0..c.n_layer, &bufs, &step_bufs[..]);
    let route_bufs = match (route.as_deref(), &c.moe) {
        (Some(tap), Some(mc)) if !dcache.dh.route.is_empty() => {
            let layers = dcache.dh.route.iter().map(|r| r.layer).collect();
            let bufs = RouteBufs::alloc(be, layers, cc, mc, tap)?;
            bufs.upload(be, tap, 0)?;
            Some(bufs)
        }
        _ => None,
    };
    if let Some(route_bufs) = &route_bufs {
        route_bufs.bind(&mut db, &dcache.dh.route);
    }
    if plan_sc {
        // GPU perf (Vulkan & Metal): the SC input is the OTHER ping slot (this call's write
        // target is the opposite one — see `sc_ping`'s doc). Production (`ScLogits::Kept`) reads
        // the already GPU-resident slot with no upload; `ScLogits::Supplied` writes the caller's
        // reference logits there so every side conditions on the same distribution.
        debug_assert!(dyn_sc, "every in-graph SC mode uses ping + dynamic scale");
        let ping = sc_ping.as_ref().expect("allocated above");
        let read_idx = 1 - *sc_ping_write;
        if let ScLogits::Supplied(supplied) = req.sc_logits {
            be.upload(ping[read_idx].as_ref(), bytemuck::cast_slice(supplied))
                .map_err(|e| anyhow!("{e}"))?;
        }
        let temp_inv_buf = sc_temp_inv_buf.as_ref().expect("allocated above");
        be.upload(temp_inv_buf.as_ref(), &req.temp_inv.to_le_bytes())
            .map_err(|e| anyhow!("{e}"))?;
        db.bind(
            dcache
                .dh
                .sc_logits
                .expect("plan_sc plan declares sc_logits"),
            ping[read_idx].as_ref(),
        );
        db.bind(
            dcache.dh.temp_inv.expect("dyn_sc plan declares temp_inv"),
            temp_inv_buf.as_ref(),
        );
        db.bind(
            dcache.dh.sc_embt.expect("plan_sc plan declares sc_embt"),
            if sparse_sc {
                sc_sparse_emb
                    .as_ref()
                    .expect("ensured present above")
                    .buf
                    .as_ref()
            } else {
                sc_embt.as_ref().expect("ensured present above").as_ref()
            },
        );
        if sparse_sc {
            db.bind(
                dcache
                    .dh
                    .sc_dropped
                    .expect("a sparse SC plan declares sc_dropped"),
                dcache
                    .dropped_buf
                    .as_ref()
                    .expect("a sparse SC plan owns its dropped buffer")
                    .as_ref(),
            );
        }
        if let (Some(max_id), Some(z_id)) = (dcache.dh.sc_max, dcache.dh.sc_z) {
            let ebuf = eb_bufs
                .as_ref()
                .expect("a fused SC plan runs with the reducer that owns its statistics");
            db.bind(
                max_id,
                ebuf.max
                    .as_ref()
                    .expect("a fused SC plan's backend writes the sampler statistics")
                    .as_ref(),
            );
            db.bind(
                z_id,
                ebuf.z
                    .as_ref()
                    .expect("a fused SC plan's backend writes the sampler statistics")
                    .as_ref(),
            );
        }
    }
    // With the ping pair (Vulkan & Metal): the slot THIS call writes into — the opposite of the
    // one just bound above as SC input (when `plan_sc`), or simply the current write slot on a
    // non-SC step. A plain CPU run keeps the per-plan `logits_buf`.
    let logits_out_buf: &dyn Buffer = if use_ping {
        sc_ping.as_ref().expect("allocated above")[*sc_ping_write].as_ref()
    } else {
        dcache
            .logits_buf
            .as_ref()
            .expect("non-ping path always allocates logits_buf")
            .as_ref()
    };
    db.bind(
        dcache.dh.logits.expect("denoise build has logits"),
        logits_out_buf,
    );
    if let Some(eb) = eb {
        let ebuf = eb_bufs.as_ref().expect("ensured present above");
        db.bind(eb.draws, ebuf.draws.as_ref());
        db.bind(eb.argmax, ebuf.argmax.as_ref());
        db.bind(eb.entropy, ebuf.entropy.as_ref());
        db.bind(eb.sampled, ebuf.sampled.as_ref());
        if let (Some(handle), Some(buf)) = (eb.max, ebuf.max.as_ref()) {
            db.bind(handle, buf.as_ref());
        }
        if let (Some(handle), Some(buf)) = (eb.z, ebuf.z.as_ref()) {
            db.bind(handle, buf.as_ref());
        }
    }
    let t_exec0 = std::time::Instant::now();
    *written_end = (*written_end).max(p + cc);
    be.execute(dcache.plan.as_ref(), &db)?;
    let exec_secs = t_exec0.elapsed().as_secs_f64();
    // The statistics belong to the logits this step just wrote into the ping slot. A step that
    // wrote no statistics (no reducer, or a backend whose sampler has no `max`/`Z` outputs) leaves
    // the slot's logits newer than any statistics, so forget them: the next fused
    // self-conditioning step then refuses rather than normalising these logits with an earlier
    // step's rows.
    if let Some(ebuf) = eb_bufs.as_mut() {
        let wrote_stats = eb.is_some_and(|h| h.max.is_some());
        ebuf.stats_temp_inv = wrote_stats.then_some(req.sample_temp_inv);
    }
    if let (Some(route_bufs), Some(tap)) = (&route_bufs, route) {
        route_bufs.download(be, tap, 0)?;
    }
    // Experimental sparse self-conditioning: read back the step's dropped probability mass (one
    // f32 per canvas row) and report its error bound — dropped mass × the largest embedding-row
    // norm, which bounds `||soft_sparse - soft_dense||` — every step the knob is on.
    if let Some(dropped_buf) = &dcache.dropped_buf {
        let mut dropped = vec![0f32; cc];
        be.download(dropped_buf.as_ref(), bytemuck::cast_slice_mut(&mut dropped))
            .map_err(|e| anyhow!("{e}"))?;
        let dropped_max = dropped.iter().copied().fold(0f32, f32::max);
        let row_norm_max = sc_sparse_emb
            .as_ref()
            .expect("ensured present above")
            .row_norm_max;
        let bound = dropped_max * row_norm_max;
        tracing::info!(
            "[diffusion denoise] exp_sparse_sc k={} dropped_max={dropped_max:.6} \
             bound={bound:.6}",
            infr_core::sparse_sc::sparse_sc_k(c.vocab)
        );
    }

    let t_dl0 = std::time::Instant::now();
    // The folded `Op::EbSample` already reduced THIS step's freshly written logits in the forward
    // submit; only the small `[cc]` outputs leave the device — see `EbReduced`'s doc. `req.u` is
    // `None` for CPU and for GPU callers that opt out.
    let reduced_now = if let Some(_eb) = eb {
        let ebuf = eb_bufs.as_ref().expect("ensured present above");
        let mut argmax = vec![0u32; cc];
        be.download(ebuf.argmax.as_ref(), bytemuck::cast_slice_mut(&mut argmax))
            .map_err(|e| anyhow!("{e}"))?;
        let mut entropy = vec![0f32; cc];
        be.download(
            ebuf.entropy.as_ref(),
            bytemuck::cast_slice_mut(&mut entropy),
        )
        .map_err(|e| anyhow!("{e}"))?;
        let mut sampled = vec![0u32; cc];
        be.download(
            ebuf.sampled.as_ref(),
            bytemuck::cast_slice_mut(&mut sampled),
        )
        .map_err(|e| anyhow!("{e}"))?;
        Some(EbReduced {
            argmax,
            entropy,
            sampled,
        })
    } else {
        None
    };
    if reduced_now.is_none() {
        req.out_logits.resize(cc * c.vocab, 0.0);
        be.download(logits_out_buf, bytemuck::cast_slice_mut(req.out_logits))
            .map_err(|e| anyhow!("{e}"))?;
    }
    *req.reduced = reduced_now;
    let dl_secs = t_dl0.elapsed().as_secs_f64();
    // Vulkan & Metal: flip which ping slot is "write" vs "read" for the NEXT call — this call's
    // output (reduced on GPU via `Op::EbSample` or downloaded above) becomes the next call's
    // self-conditioning input, already GPU-resident (see `sc_ping`'s doc).
    if use_ping {
        *sc_ping_write = 1 - *sc_ping_write;
        *sc_ping_valid = true;
    }
    if time_diffusion {
        tracing::info!(
            "[diffusion denoise] sc={sc_secs:.3}s build={build_secs:.3}s exec={exec_secs:.3}s dl={dl_secs:.3}s total={:.3}s",
            sc_secs + build_secs + exec_secs + dl_secs,
        );
    }
    // `cached`/`start` were left untouched by the caller (the canvas isn't part of the
    // prompt/gen token stream) — the prompt-KV rows 0..P stay exactly as the prior prefill call
    // left them, so the NEXT denoise call (same or different canvas) re-overwrites rows P..P+C
    // again, and a later real prefill still resumes from P.
    Ok((
        Vec::new(),
        GenStats {
            n_prompt: 0,
            prompt_secs: sc_secs + build_secs + exec_secs + dl_secs,
            n_gen: 0,
            decode_secs: 0.0,
            n_cached: 0,
            ctx_full: false,
            natural_stop: false,
            grammar_stuck: false,
            n_chained: 0,
            decode_chain_allowed: None,
        },
    ))
}

/// Files the step's dispatches under [`Phase::Denoise`] while it lives, and leaves the backend in
/// [`Phase::Decode`], where the prefill before a denoise left it, however the step ends.
struct DenoisePhase<'a>(&'a dyn Backend);

impl<'a> DenoisePhase<'a> {
    fn enter(be: &'a dyn Backend) -> Self {
        be.op_phase(Phase::Denoise);
        Self(be)
    }
}

impl Drop for DenoisePhase<'_> {
    fn drop(&mut self) {
        self.0.op_phase(Phase::Decode);
    }
}

/// Where this call's self-conditioning runs and reads its input. `sc` is whether this step
/// self-conditions, which changes the graph only where the SC math runs in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScMode {
    /// On the host (a plain CPU run): the graph never holds it.
    Host,
    /// In the graph, from the session's ping-pong pair (`SeamKv::sc_ping`), which the LM head
    /// writes into (Vulkan, Metal, and an emulated CPU reference of a run that had it in its
    /// graph). The previous call's output is ALREADY resident in one of the pair, so this call's
    /// softmax reads it directly, scaled by a bound `temp_inv`, instead of the host premultiplying
    /// and reuploading the whole `[cc, vocab]` array (docs/models/diffusion-gemma.md, and
    /// `dyn_sc_scale`'s doc on `build_graph`).
    Ping { sc: bool },
}

impl ScMode {
    /// The SC add and the canvas norm run in the graph.
    fn in_graph(self) -> bool {
        !matches!(self, Self::Host)
    }

    /// What `BuildArgs::gpu_sc` takes: `None` on the host, else whether the plan holds the SC
    /// subgraph.
    fn graph_sc(self) -> Option<bool> {
        match self {
            Self::Host => None,
            Self::Ping { sc } => Some(sc),
        }
    }

    /// The plan holds the in-graph SC subgraph.
    fn plan_sc(self) -> bool {
        self.graph_sc() == Some(true)
    }

    /// The LM head writes into the ping pair, which also stands in for the plan's own logits
    /// buffers.
    fn use_ping(self) -> bool {
        matches!(self, Self::Ping { .. })
    }

    /// The graph reads the previous logits out of the ping pair.
    fn dyn_sc(self) -> bool {
        matches!(self, Self::Ping { sc: true })
    }
}

/// Whether a canvas step on `be` runs its norm and self-conditioning in the graph
/// ([`GraphShape::canvas_in_graph`](crate::seam::GraphShape::canvas_in_graph)).
pub(in crate::seam) fn canvas_in_graph(be: &dyn Backend) -> bool {
    sc_mode(be, false).in_graph()
}

fn sc_mode(be: &dyn Backend, sc: bool) -> ScMode {
    sc_mode_for(be.name(), be.asks_canvas_in_graph(), sc)
}

fn sc_mode_for(backend_name: &str, asks_canvas_in_graph: bool, sc: bool) -> ScMode {
    // An emulated reference of a run that built them into its graph builds the GPU ping graph.
    if asks_canvas_in_graph {
        return ScMode::Ping { sc };
    }
    match backend_name {
        // In-graph self-conditioning with GPU-resident ping-pong logits and dynamic `temp_inv`
        // scale buffer (see docs/models/diffusion-gemma.md and the reference's
        // `dg_canvas_embed`). Both Vulkan (`softmax.comp`) and Metal (`softmax_wide_f32`) support
        // `Op::Softmax::scale_buf`.
        "vulkan" | "metal" => ScMode::Ping { sc },
        // CPU keeps the host path (`diffusion_self_cond` + host weightless norm) in
        // `canvas_inputs`.
        _ => ScMode::Host,
    }
}

/// Make the ping pair and the `temp_inv` buffer ready for a `cc`-row canvas, where this call
/// uses them. `was_valid` records whether the read half of `sc_ping` held the immediately
/// preceding step's valid output on entry (before this step cleared `sc_ping_valid`).
fn prepare_sc_ping(
    cx: &mut DenoiseCtx<'_, '_, '_>,
    mode: ScMode,
    cc: usize,
    was_valid: bool,
) -> AResult<()> {
    if !mode.use_ping() {
        return Ok(());
    }
    let DenoiseCtx { be, c, ref req, .. } = *cx;
    let (sc_ping, sc_ping_write) = (&mut *cx.sc_ping, &*cx.sc_ping_write);
    let sc_temp_inv_buf = &mut *cx.sc_temp_inv_buf;
    let ping_bytes = cc * c.vocab * 4;
    // A canvas whose length changed has no previous step to self-condition on: the pair
    // holds the old canvas's logits, in the old canvas's layout. Supplied logits overwrite the
    // read slot after reallocation, so they do not depend on the old pair.
    if matches!(req.sc_logits, ScLogits::Kept(_))
        && sc_ping
            .as_ref()
            .is_some_and(|p| p[0].len_bytes() != ping_bytes)
    {
        return Err(anyhow!(
            "denoise: the canvas length changed to {cc} while self-conditioning reads the \
             previous step's logits"
        ));
    }
    // When `sc_ping` does not hold the previous step's valid output (first call ever, after a
    // failed step, or after a slot reset), `ScLogits::Kept` must carry full-length logits to
    // seed from rather than silently reading zeros or stale logits. `ScLogits::Supplied` always
    // uploads its own reference logits in `denoise_forward` and does not depend on `was_valid`.
    let need_seed = match req.sc_logits {
        ScLogits::Kept(seed) if !was_valid => {
            if seed.len() != cc * c.vocab {
                return Err(anyhow!(
                    "denoise: self-conditioning with kept logits requires a valid previous step \
                     or full-length seed logits (got {} != {cc}*{})",
                    seed.len(),
                    c.vocab
                ));
            }
            Some(seed)
        }
        _ => None,
    };
    let mut seeded = false;
    // The slot takes the pair and the `temp_inv` buffer only once both and the initial seed are
    // made: a slot holding some of them would skip the rest on its next call.
    crate::seam::sc::ensure_sc_ping(be, sc_ping, ping_bytes, |pair| {
        let temp_inv = match sc_temp_inv_buf {
            Some(_) => None,
            None => Some(
                be.alloc(4, BufferUsage::Staging)
                    .map_err(|e| anyhow!("{e}"))?,
            ),
        };
        if let Some(seed) = need_seed {
            let read_idx = 1 - *sc_ping_write;
            be.upload(pair[read_idx].as_ref(), bytemuck::cast_slice(seed))
                .map_err(|e| anyhow!("{e}"))?;
            seeded = true;
        }
        if temp_inv.is_some() {
            *sc_temp_inv_buf = temp_inv;
        }
        Ok(())
    })?;
    if let Some(seed) = need_seed
        && !seeded
    {
        // `sc_ping` already existed (so `ensure_sc_ping` kept it) while `was_valid` was false:
        // seed the read slot explicitly so we never read zeros or stale logits from a failed step.
        let ping = sc_ping.as_ref().expect("ensured present above");
        let read_idx = 1 - *sc_ping_write;
        be.upload(ping[read_idx].as_ref(), bytemuck::cast_slice(seed))
            .map_err(|e| anyhow!("{e}"))?;
        seeded = true;
    }
    if seeded {
        // Seeded logits carry no sampler statistics (the fused self-conditioning softmax reads the
        // previous step's row max and Z): forget any earlier step's, so a fused step refuses them.
        if let Some(b) = cx.eb_bufs.as_mut() {
            b.stats_temp_inv = None;
        }
    }
    Ok(())
}

/// [`build_sc_sparse_emb`], logging its size, the embedding-row norm and its build time.
fn build_sc_sparse_emb_logged(
    be: &dyn Backend,
    token_embd: &[f32],
    ne: usize,
    vocab: usize,
) -> AResult<std::sync::Arc<ScSparseEmb>> {
    let t0 = std::time::Instant::now();
    let emb = build_sc_sparse_emb(be, token_embd, ne, vocab)?;
    tracing::info!(
        "[diffusion denoise] built the sparse SC embedding table ({:.0} MB, max row norm {:.4}) \
         in {:.2}s",
        (ne * vocab * 2) as f64 / 1e6,
        emb.row_norm_max,
        t0.elapsed().as_secs_f64()
    );
    Ok(std::sync::Arc::new(emb))
}

/// [`build_sc_embt`], logging its size and build time.
fn build_sc_embt_logged(
    be: &dyn Backend,
    token_embd: &[f32],
    ne: usize,
    vocab: usize,
) -> AResult<std::sync::Arc<dyn Buffer>> {
    let t0 = std::time::Instant::now();
    let embt = build_sc_embt(be, token_embd, ne, vocab)?;
    tracing::info!(
        "[diffusion denoise] built the SC soft-embedding weight ({:.0} MB) in {:.2}s",
        (ne * vocab * 2) as f64 / 1e6,
        t0.elapsed().as_secs_f64()
    );
    Ok(embt)
}

/// Build, ahead of the first denoise step, the per-session state that step would otherwise build
/// on first use: the model's host f32 `token_embd` table (every backend gathers canvas rows from
/// it), and the self-conditioning weights of `be`'s SC path — the device soft-embedding weight
/// (`SeamKv::sc_embt`, or `SeamKv::sc_sparse_emb` with the experimental sparse knob on) where SC
/// runs in the graph, the host MLP weights (`SeamKv::self_cond_w`) where it runs on the host.
/// What is already built is kept, so calling this twice, or after a denoise step, builds nothing;
/// the step's own lazy builds stay as the fallback for callers that never prepare. Built from the
/// same inputs by the same functions as the lazy path, so the output does not depend on whether
/// it ran.
pub(in crate::seam) fn prepare_denoise(
    be: &dyn Backend,
    c: &Config,
    ec: &EngineConfig,
    g: &Gguf,
    token_embd: TokenEmbd<'_>,
    kv: &mut crate::seam::SeamKv,
) -> AResult<()> {
    if !c.diffusion_gemma {
        return Err(anyhow!("denoise prepare: diffusion-gemma models only"));
    }
    let token_embd = token_embd.get()?;
    let mode = sc_mode(be, true);
    if mode.plan_sc() {
        if ec.kernels.exp_sparse_sc {
            if kv.sc_sparse_emb.is_none() {
                kv.sc_sparse_emb = Some(build_sc_sparse_emb_logged(
                    be, token_embd, c.n_embd, c.vocab,
                )?);
            }
        } else if kv.sc_embt.is_none() {
            kv.sc_embt = Some(build_sc_embt_logged(be, token_embd, c.n_embd, c.vocab)?);
        }
    } else if !mode.in_graph() && kv.self_cond_w.is_none() {
        kv.self_cond_w = Some(std::sync::Arc::new(SelfCondWeights::load(g, token_embd)?));
    }
    Ok(())
}

/// The host side of one step's graph inputs.
struct CanvasInputs<'a> {
    /// The dequantized embedding table the rows were gathered from.
    token_embd: &'a [f32],
    /// `[cc, n_embd]` canvas rows.
    hidden: Vec<f32>,
}

/// Embed the canvas, and prepare or (on the host path) apply the self-conditioning.
fn canvas_inputs<'a>(
    cx: &mut DenoiseCtx<'a, '_, '_>,
    mode: ScMode,
    sparse_sc: bool,
) -> AResult<CanvasInputs<'a>> {
    let (gpu_sc, dyn_sc) = (mode.in_graph(), mode.dyn_sc());
    let DenoiseCtx {
        c,
        g,
        token_embd,
        ref req,
        ne,
        ..
    } = *cx;
    let self_cond_w = &mut *cx.self_cond_w;
    let canvas = req.canvas_tokens;
    let cc = canvas.len();
    // 1. Canvas embedding: e = embed(tok)·√n_embd. diffusion-gemma is always gemma-family, so
    // `embed_scale` is always √n_embd — computed locally (the "── drive ──" section of
    // `decode.rs` defines its own copy for the ordinary decode loop, which a denoise call never
    // reaches). On the gpu_sc path this is ALL of `hidden_host` — the SC add + weightless norm
    // run IN-GRAPH instead (see `build_graph`'s SC subgraph); on CPU
    // it's completed below on the host.
    let embed_scale = c.embed_scale();
    let mut hidden_host: Vec<f32> = Vec::with_capacity(cc * ne);
    let token_embd = token_embd.get()?; // host embed gather → materialize the table
    for &tok in canvas {
        let base = tok as usize * ne;
        hidden_host.extend(token_embd[base..base + ne].iter().map(|&x| x * embed_scale));
    }
    if let Some(sc_logits) = req.sc_logits.slice() {
        // On the GPU `dyn_sc` ping path (Vulkan & Metal) with `ScLogits::Kept` the VALUES here are
        // never read (the previous step's raw logits are already GPU-resident in `sc_ping` — see
        // `ScMode::Ping`), so `sc_logits` may be a placeholder slice when the GPU reducer
        // produced the previous step's outcome. Enforce the exact shape whenever the slice is
        // actually read: on the host path, or on the ping path with `ScLogits::Supplied`.
        let needs_shape = !dyn_sc || matches!(req.sc_logits, ScLogits::Supplied(_));
        if needs_shape && sc_logits.len() != cc * c.vocab {
            return Err(anyhow!(
                "denoise: sc_logits length {} != {cc}*{} (canvas rows * vocab)",
                sc_logits.len(),
                c.vocab
            ));
        }
        if !gpu_sc {
            // The host path (CPU only). Dequantize the self-cond MLP weights ONCE per session,
            // not once per call, unless `prepare_denoise` already did.
            if self_cond_w.is_none() {
                *self_cond_w = Some(std::sync::Arc::new(SelfCondWeights::load(g, token_embd)?));
            }
            let scw = self_cond_w.as_ref().expect("just populated above");
            let sparse_k = sparse_sc.then(|| infr_core::sparse_sc::sparse_sc_k(c.vocab));
            let (sc_sig, dropped_max) =
                diffusion_self_cond(scw, c, sc_logits, req.temp_inv, cc, sparse_k)?;
            if sparse_sc {
                let bound = dropped_max * scw.row_norm_max;
                tracing::info!(
                    "[diffusion denoise] exp_sparse_sc k={} dropped_max={dropped_max:.6} \
                     bound={bound:.6}",
                    infr_core::sparse_sc::sparse_sc_k(c.vocab)
                );
            }
            for (h, s) in hidden_host.iter_mut().zip(sc_sig.iter()) {
                *h += s;
            }
        }
    }
    if !gpu_sc {
        // Host weightless canvas-embed norm (CPU only — the gpu_sc path applies this IN-GRAPH for
        // both the sc-on and no-sc plans, see `build_graph`).
        for row in hidden_host.chunks_mut(ne) {
            let ms: f32 = row.iter().map(|&x| x * x).sum::<f32>() / ne as f32;
            let inv = 1.0 / (ms + c.rms_eps).sqrt();
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
    }
    Ok(CanvasInputs {
        token_embd,
        hidden: hidden_host,
    })
}

/// Build and compile the denoise graph of a `cc`-row canvas at the call's prompt length, and
/// allocate the buffers it keeps.
fn build_denoise_plan(
    cx: &DenoiseCtx<'_, '_, '_>,
    mode: ScMode,
    cc: usize,
    reducer: bool,
    sparse_sc: bool,
) -> AResult<DenoisePlan> {
    let (use_ping, dyn_sc) = (mode.use_ping(), mode.dyn_sc());
    let DenoiseCtx {
        be,
        c,
        denoise_p: p,
        ne,
        build,
        ..
    } = *cx;
    // 2/3/4. Per-layer forward: the decoder-scalar / Canvas-mask denoise variant of
    // `build_graph`; 5. logits over ALL C rows (logits_rows = cc). With `reducer`, the
    // entropy-bound sampler op is folded in after the LM head (same submit). A backend that
    // writes the row max/Z outputs declares the optional stats outputs; one that does not
    // leaves them absent.
    let eb_stats = reducer && be.eb_sample_stats();
    // The fused self-conditioning softmax (one `Op::SoftmaxLinear`, normalised by this plan's
    // `Op::EbSample` row max and Z) needs those two outputs, a dense (not sparse) SC subgraph and
    // a backend that fuses the softmax into the `sc_embT` GEMM for this shape.
    let sc_fused =
        mode.plan_sc() && !sparse_sc && eb_stats && be.sc_softmax_linear(cc, c.vocab, ne);
    let (dg, dh) = build_graph(
        build,
        BuildArgs {
            batch: cc,
            start_pos: p,
            logits_rows: cc,
            denoise: true,
            gpu_sc: mode.graph_sc(),
            dyn_sc_scale: dyn_sc,
            h_rows: 0, // diffusion-gemma denoise never taps hidden states
            h_embed: false,
            gpu_argmax: false, // denoise samples via the EB reducer, not Op::Argmax
            gpu_sample: false, // same
            gpu_penalties: false, // same
            copy_logits_to_host: false, // denoise binds sc_ping or direct Readback directly
            use_ids: false,    // the canvas rows are soft-embeds, not token ids
            replay_only: false,
            mtp_verify: false, // DG denoise is never an MTP-verify batch
            span: None,        // the whole model in one graph
            layer_taps: Vec::new(),
            shared_kv_tap: Vec::new(),
            eb_sample: reducer,
            eb_stats,
            sparse_sc,
            sc_fused,
        },
    );
    let plan = be.compile(&dg).map_err(|e| anyhow!("{e}"))?;
    let hidden_buf = be
        .alloc(cc * ne * 4, BufferUsage::Staging)
        .map_err(|e| anyhow!("{e}"))?;
    let pos_buf = be
        .alloc(cc * 4, BufferUsage::Staging)
        .map_err(|e| anyhow!("{e}"))?;
    // With the ping pair (Vulkan & Metal) the output lives in the session-level `sc_ping` instead
    // (see its doc) — no per-plan logits_buf to allocate. A plain CPU run keeps the per-plan buffer.
    let logits_buf = if use_ping {
        None
    } else {
        Some(
            be.alloc(cc * c.vocab * 4, BufferUsage::Readback)
                .map_err(|e| anyhow!("{e}"))?,
        )
    };
    // The sparse SC plan writes one dropped-mass value per canvas row (read back each step to
    // report the error bound); the dense and no-SC plans have no such output.
    let dropped_buf = if mode.plan_sc() && sparse_sc {
        Some(
            be.alloc(cc * 4, BufferUsage::Readback)
                .map_err(|e| anyhow!("{e}"))?,
        )
    } else {
        None
    };
    Ok(DenoisePlan {
        plan,
        dh,
        hidden_buf,
        pos_buf,
        logits_buf,
        dropped_buf,
    })
}

#[cfg(test)]
mod tests {
    use super::{ScMode, sc_mode, sc_mode_for};

    #[test]
    fn metal_and_vulkan_use_ping_self_conditioning() {
        for backend in ["metal", "vulkan"] {
            assert_eq!(
                sc_mode_for(backend, false, false),
                ScMode::Ping { sc: false }
            );
            assert_eq!(sc_mode_for(backend, false, true), ScMode::Ping { sc: true });
        }
        assert_eq!(sc_mode_for("cpu", false, true), ScMode::Host);
        assert_eq!(sc_mode_for("cpu", true, true), ScMode::Ping { sc: true });
        assert_eq!(sc_mode(&infr_cpu::CpuBackend::new(), true), ScMode::Host);
    }
}
